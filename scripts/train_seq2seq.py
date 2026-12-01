"""Fine-tune an encoder-decoder code model on the patch-grounded Code2Vuln splits.

Same script on CPU (smoke tests) and GPU (V100). All baselines share the budget:
max epochs, early stopping on validation loss (patience 2), lr, batch size, decoding.

Targets (--target):
  summary      : advisory summary only
  cwe_summary  : "CWE-<n>: <summary>"   (CWE-aware multi-task variant)
--negatives      adds patched functions with target "No vulnerability" to train/valid/test.

Writes to --out: predictions_test.jsonl (evaluate.py format), coverage.json, run_config.json.

Example (V100):
  python train_seq2seq.py --model Salesforce/codet5-base --split_dir splits/repo_disjoint \
      --target cwe_summary --seed 1 --out runs/codet5-base_rd_cwe_s1
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments)

NEG = "No vulnerability"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Salesforce/codet5-small")
ap.add_argument("--split_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--target", choices=["summary", "cwe_summary"], default="cwe_summary")
ap.add_argument("--negatives", action="store_true")
ap.add_argument("--max_src_len", type=int, default=512)
ap.add_argument("--max_tgt_len", type=int, default=64)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--grad_accum", type=int, default=1)
ap.add_argument("--beams", type=int, default=4)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="debug: cap examples per split")
ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (codet5p-770m on 16 GB GPUs)")
ap.add_argument("--optim", default="adamw_torch", help="HF optimizer name; adamw_torch_fused = same AdamW, less memory")
a = ap.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)
json.dump(vars(a), open(os.path.join(a.out, "run_config.json"), "w"), indent=2)


def target_text(r):
    s = r["summary"].strip() or r["details"].strip().split("\n")[0][:300]
    if a.target == "cwe_summary":
        cwe = sorted(r["cwe_ids"])[0] if r["cwe_ids"] else "CWE-Other"
        return f"{cwe}: {s}"
    return s


def load(split):
    rows = [json.loads(l) for l in open(os.path.join(a.split_dir, f"{split}.jsonl"))]
    if a.limit:
        rows = rows[: a.limit]
    ex = [{"id": f'{r["advisory_id"]}|{r["file"]}|{r["qualname"]}|vul', "src": r["vulnerable_code"],
           "tgt": target_text(r), "cwe_ids": r["cwe_ids"], "label": 1} for r in rows]
    if a.negatives:
        ex += [{"id": f'{r["advisory_id"]}|{r["file"]}|{r["qualname"]}|fix', "src": r["patched_code"],
                "tgt": NEG, "cwe_ids": [], "label": 0} for r in rows if r.get("patched_code")]
    return ex


tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSeq2SeqLM.from_pretrained(a.model)
data = {s: load(s) for s in ("train", "valid", "test")}

# Input-coverage statistics for the truncation analysis (reviewer request)
lens = [len(tok(e["src"], add_special_tokens=True)["input_ids"]) for e in data["test"] if e["label"] == 1]
cov = {"max_src_len": a.max_src_len, "n": len(lens),
       "pct_fully_covered": round(100 * sum(l <= a.max_src_len for l in lens) / max(len(lens), 1), 1),
       "token_len_percentiles": {p: int(np.percentile(lens, p)) for p in (25, 50, 75, 90, 95, 99)} if lens else {}}
json.dump(cov, open(os.path.join(a.out, "coverage.json"), "w"), indent=2)
print("coverage:", cov, flush=True)


class DS(Dataset):
    def __init__(self, ex):
        self.ex = ex

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        e = self.ex[i]
        enc = tok(e["src"], max_length=a.max_src_len, truncation=True)
        enc["labels"] = tok(text_target=e["tgt"], max_length=a.max_tgt_len, truncation=True)["input_ids"]
        return enc


args = Seq2SeqTrainingArguments(
    output_dir=os.path.join(a.out, "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr,
    per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
    weight_decay=0.01, warmup_ratio=0.05, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    logging_steps=50, seed=a.seed, report_to=[], fp16=False,  # T5 family is unstable in fp16; V100 has no bf16
    dataloader_num_workers=2 if torch.cuda.is_available() else 0, use_cpu=not torch.cuda.is_available(),
    save_only_model=True,  # no optimizer state in checkpoints (never resumed); 770m would otherwise fill the disk
    gradient_checkpointing=a.grad_ckpt, optim=a.optim)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=DS(data["train"]), eval_dataset=DS(data["valid"]),
                         data_collator=DataCollatorForSeq2Seq(tok, model=model), tokenizer=tok,
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
trainer.train()
json.dump(trainer.state.log_history, open(os.path.join(a.out, "log_history.json"), "w"), indent=2)

# Generate on test
model = trainer.model.eval()
dev = model.device
with open(os.path.join(a.out, "predictions_test.jsonl"), "w") as f:
    for i in range(0, len(data["test"]), a.bs):
        batch = data["test"][i:i + a.bs]
        enc = tok([e["src"] for e in batch], max_length=a.max_src_len, truncation=True,
                  padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_tgt_len, num_beams=a.beams)
            neg_lp = [None] * len(batch)
            if a.negatives:  # log P("No vulnerability" | code): a decoding-free score for detection ROC-AUC
                lab = tok([NEG] * len(batch), return_tensors="pt").input_ids.to(dev)
                lp = torch.log_softmax(model(**enc, labels=lab).logits.float(), -1)
                neg_lp = lp.gather(-1, lab.unsqueeze(-1)).squeeze(-1).sum(-1).tolist()
        for e, p, nl in zip(batch, tok.batch_decode(out, skip_special_tokens=True), neg_lp):
            row = {"id": e["id"], "prediction": p, "reference": e["tgt"], "cwe_ids": e["cwe_ids"], "label": e["label"]}
            if nl is not None:
                row["neg_logprob"] = round(nl, 4)
            f.write(json.dumps(row) + "\n")
print("done:", a.out)
