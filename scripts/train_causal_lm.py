"""Decoder-only LLM baselines on the patch-grounded Code2Vuln splits (reviewer comment #1, #10).

Modes (--mode):
  lora      : LoRA fine-tuning on the same train/valid split and the same early-stopping rule as
              train_seq2seq.py (max epochs, patience on validation loss), then greedy decoding.
  zeroshot  : instruction only, no training.
  fewshot   : --k fixed exemplars drawn once (seeded) from train, no training.

The prompt contains ONLY the function code. Package/repo/file names are never shown, because a
package-name lookup alone reproduced the old benchmark's scores (results/leakage_check.txt).
Code is truncated to --max_src_len tokens of the model's own tokenizer.

Contamination: Qwen2.5-Coder was released in 2024-09; the temporal test set starts 2026-09-23,
so temporal-split numbers for zero/few-shot are contamination-free by construction.

Writes to --out: predictions_test.jsonl (evaluate.py format), coverage.json, run_config.json,
log_history.json (lora only).

V100 (32 GB, no bf16): base weights fp16, LoRA adapters fp32, fp16 autocast, gradient checkpointing.
T4 (16 GB): add --load_4bit -> NF4 base weights, double quantisation, fp16 compute (QLoRA, Dettmers et al. 2023).
  python train_causal_lm.py --mode lora --model Qwen/Qwen2.5-Coder-7B-Instruct \
      --split_dir splits/repo_disjoint --seed 1 --out runs/qwen7b-lora_repo_disjoint_cwe_s1
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

NEG = "No vulnerability"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["lora", "zeroshot", "fewshot"], required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
ap.add_argument("--split_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--target", choices=["summary", "cwe_summary"], default="cwe_summary")
ap.add_argument("--negatives", action="store_true")
ap.add_argument("--max_src_len", type=int, default=512)
ap.add_argument("--max_tgt_len", type=int, default=64)
ap.add_argument("--k", type=int, default=3, help="fewshot: number of exemplars")
ap.add_argument("--shot_src_len", type=int, default=256, help="fewshot: code tokens per exemplar")
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--lora_r", type=int, default=16)
ap.add_argument("--lora_alpha", type=int, default=32)
ap.add_argument("--lora_dropout", type=float, default=0.05)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--gen_bs", type=int, default=8)
ap.add_argument("--grad_accum", type=int, default=4)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="debug: cap examples per split")
ap.add_argument("--load_4bit", action="store_true",
                help="NF4 4-bit base weights (QLoRA for --mode lora); needed for 7B on a 16 GB T4. Same for all modes.")
a = ap.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)
json.dump(vars(a), open(os.path.join(a.out, "run_config.json"), "w"), indent=2)
cuda = torch.cuda.is_available()

SYSTEM = "You are a software security analyst reviewing Python code."
if a.target == "cwe_summary":
    TASK = ("Identify the security vulnerability in the following Python function. Answer with exactly one "
            "line in the form `CWE-<number>: <one-sentence summary>`" +
            (f", or `{NEG}` if the function is not vulnerable." if a.negatives else "."))
else:
    TASK = ("Summarise the security vulnerability in the following Python function in exactly one sentence" +
            (f", or answer `{NEG}` if the function is not vulnerable." if a.negatives else "."))


def target_text(r):  # identical to train_seq2seq.py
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
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
data = {s: load(s) for s in ("train", "valid", "test")}


def clip(code, n):
    ids = tok(code, add_special_tokens=False)["input_ids"]
    return code if len(ids) <= n else tok.decode(ids[:n])


def user_msg(code, n):
    return f"{TASK}\n\n```python\n{clip(code, n)}\n```"


shots = []
if a.mode == "fewshot":
    pool = [e for e in data["train"] if e["label"] == 1]
    shots = random.Random(a.seed).sample(pool, a.k)
    if a.negatives:  # make sure the negative answer format is demonstrated too
        negs = [e for e in data["train"] if e["label"] == 0]
        shots[-1] = random.Random(a.seed).choice(negs)
    json.dump([e["id"] for e in shots], open(os.path.join(a.out, "fewshot_ids.json"), "w"), indent=2)


def prompt(code):
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        msgs += [{"role": "user", "content": user_msg(s["src"], a.shot_src_len)},
                 {"role": "assistant", "content": s["tgt"]}]
    msgs.append({"role": "user", "content": user_msg(code, a.max_src_len)})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# Input-coverage statistics (same definition as train_seq2seq.py, but with this model's tokenizer)
lens = [len(tok(e["src"], add_special_tokens=False)["input_ids"]) for e in data["test"] if e["label"] == 1]
cov = {"max_src_len": a.max_src_len, "n": len(lens),
       "pct_fully_covered": round(100 * sum(l <= a.max_src_len for l in lens) / max(len(lens), 1), 1),
       "token_len_percentiles": {p: int(np.percentile(lens, p)) for p in (25, 50, 75, 90, 95, 99)} if lens else {}}
json.dump(cov, open(os.path.join(a.out, "coverage.json"), "w"), indent=2)
print("coverage:", cov, flush=True)

dtype = torch.float16 if cuda else torch.float32
quant = None
if a.load_4bit:
    from transformers import BitsAndBytesConfig  # pip install bitsandbytes
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, quantization_config=quant,
                                             device_map={"": 0} if cuda else None)

if a.mode == "lora":
    from peft import LoraConfig, get_peft_model  # pip install peft==0.12.0

    if a.load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():  # adapters in fp32 so fp16 AMP can unscale their gradients
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    END = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id  # end of chat turn

    class DS(Dataset):
        def __init__(self, ex):
            self.ex = ex

        def __len__(self):
            return len(self.ex)

        def __getitem__(self, i):
            e = self.ex[i]
            p = tok(prompt(e["src"]), add_special_tokens=False)["input_ids"]
            t = tok(e["tgt"], add_special_tokens=False)["input_ids"][: a.max_tgt_len] + [END]
            return {"input_ids": p + t, "labels": [-100] * len(p) + t}  # loss on the answer only

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):  # right padding for training
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    args = TrainingArguments(
        output_dir=os.path.join(a.out, "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
        weight_decay=0.0, warmup_ratio=0.05, lr_scheduler_type="cosine", eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, save_only_model=True, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=20, seed=a.seed, report_to=[], fp16=cuda, remove_unused_columns=False,
        dataloader_num_workers=2 if cuda else 0, use_cpu=not cuda)
    trainer = Trainer(model=model, args=args, train_dataset=DS(data["train"]), eval_dataset=DS(data["valid"]),
                      data_collator=collate, callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
    trainer.train()
    json.dump(trainer.state.log_history, open(os.path.join(a.out, "log_history.json"), "w"), indent=2)
    model = trainer.model
    model.config.use_cache = True

# Greedy decoding on test (left padding for batched generation)
model.eval()
tok.padding_side = "left"
dev = next(model.parameters()).device
with open(os.path.join(a.out, "predictions_test.jsonl"), "w") as f:
    for i in range(0, len(data["test"]), a.gen_bs):
        batch = data["test"][i:i + a.gen_bs]
        enc = tok([prompt(e["src"]) for e in batch], add_special_tokens=False, padding=True,
                  return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out = model.generate(**enc, max_new_tokens=a.max_tgt_len, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for e, p in zip(batch, texts):
            p = next((ln.strip().strip("`").strip() for ln in p.strip().splitlines() if ln.strip()), "")
            f.write(json.dumps({"id": e["id"], "prediction": p, "reference": e["tgt"],
                                "cwe_ids": e["cwe_ids"], "label": e["label"]}) + "\n")
        print(f"generated {min(i + a.gen_bs, len(data['test']))}/{len(data['test'])}", flush=True)
print("done:", a.out)
