"""Evaluate generated vulnerability descriptions against references.

Input: predictions.jsonl with fields {id, prediction, reference, cwe_ids?, pred_cwe?}
  - pred_cwe is optional; if absent, the first "CWE-<n>" in the prediction is used.

Reports (all on a 0-100 scale so tables are directly comparable):
  BLEU-4 (sacreBLEU corpus, signature printed), ROUGE-1/ROUGE-L F1 (rouge-score, stemmed,
  mean over samples), BERTScore F1 (roberta-large, baseline-rescaled; optional --bertscore),
  CWE top-1 accuracy (hit if predicted CWE is in the gold set) and macro-F1 over gold CWEs.
  95% CIs by bootstrap over samples (1,000 resamples) for ROUGE-L and CWE accuracy.

If rows carry label 0 (runs with --negatives), vulnerable-vs-patched detection accuracy/P/R/F1 is
reported (plus ROC-AUC from neg_logprob = log P("No vulnerability" | code) when present) and the text/CWE metrics are computed on the label-1 rows only.

Usage: python evaluate.py predictions.jsonl [--bertscore] [--json out.json]
"""
import argparse
import json
import random
import re
from collections import defaultdict

import sacrebleu
from rouge_score import rouge_scorer

CWE_RE = re.compile(r"CWE-(\d+)", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("preds")
ap.add_argument("--bertscore", action="store_true")
ap.add_argument("--json")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.preds)]

# Runs trained with --negatives also contain patched functions (label 0, target "No vulnerability").
# Score detection on all rows, then text and CWE metrics on the vulnerable functions only,
# so tables with and without negatives stay comparable.
det = None
if any(r.get("label") == 0 for r in rows):
    said_vul = [not r["prediction"].strip().lower().startswith("no vulnerability") for r in rows]
    gold = [r["label"] == 1 for r in rows]
    tp = sum(p and g for p, g in zip(said_vul, gold)); fp = sum(p and not g for p, g in zip(said_vul, gold))
    fn = sum(g and not p for p, g in zip(said_vul, gold)); tn = len(rows) - tp - fp - fn
    prec, rec = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    det = {"n": len(rows), "acc": round(100 * (tp + tn) / len(rows), 2), "precision": round(100 * prec, 2),
           "recall": round(100 * rec, 2), "F1": round(100 * 2 * prec * rec / (prec + rec), 2) if prec + rec else 0.0,
           "confusion_tp_fp_fn_tn": [tp, fp, fn, tn]}
    if all("neg_logprob" in r for r in rows):  # ROC-AUC of -log P(NEG|code), i.e. independent of beam search
        pos = [-r["neg_logprob"] for r in rows if r["label"] == 1]
        neg = [-r["neg_logprob"] for r in rows if r["label"] == 0]
        wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
        det["ROC_AUC"] = round(100 * wins / (len(pos) * len(neg)), 2)
    rows = [r for r in rows if r["label"] == 1]
preds = [r["prediction"] for r in rows]
refs = [r["reference"] for r in rows]

bleu_metric = sacrebleu.BLEU()
bleu = bleu_metric.corpus_score(preds, [refs])

sc = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
r1, rl = [], []
for p, r in zip(preds, refs):
    s = sc.score(r, p)
    r1.append(s["rouge1"].fmeasure)
    rl.append(s["rougeL"].fmeasure)

# CWE metrics (only rows that have gold CWEs)
cwe_hits, per_cwe = [], defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
for r in rows:
    gold = {c.upper() for c in r.get("cwe_ids") or []}
    if not gold:
        continue
    pc = r.get("pred_cwe")
    if pc is None:
        m = CWE_RE.search(r["prediction"])
        pc = f"CWE-{m[1]}" if m else None
    pc = pc.upper() if pc else None
    hit = pc in gold
    cwe_hits.append(hit)
    primary = sorted(gold)[0] if not hit else pc
    if hit:
        per_cwe[pc][0] += 1
    else:
        per_cwe[primary][2] += 1
        if pc:
            per_cwe[pc][1] += 1
f1s = []
for tp, fp, fn in per_cwe.values():
    if tp + fn == 0:
        continue  # only average over classes that occur in gold
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def boot_ci(xs, n=1000):
    if not xs:
        return None
    rnd = random.Random(a.seed)
    ms = sorted(sum(rnd.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return [round(100 * ms[int(0.025 * n)], 2), round(100 * ms[int(0.975 * n)], 2)]


out = {
    "n": len(rows),
    "BLEU": round(bleu.score, 2),
    "ROUGE-1": round(100 * sum(r1) / len(r1), 2),
    "ROUGE-L": round(100 * sum(rl) / len(rl), 2),
    "ROUGE-L_95CI": boot_ci(rl),
    "CWE_n": len(cwe_hits),
    "CWE_acc": round(100 * sum(cwe_hits) / len(cwe_hits), 2) if cwe_hits else None,
    "CWE_acc_95CI": boot_ci([float(h) for h in cwe_hits]),
    "CWE_macroF1": round(100 * sum(f1s) / len(f1s), 2) if f1s else None,
    "bleu_signature": str(bleu_metric.get_signature()),
    "rouge": "rouge-score 0.1.2, F1, use_stemmer=True, mean over samples",
}
if det:
    out["detection"] = det
    out["text_metrics_on"] = "vulnerable functions only (label 1)"
if a.bertscore:
    from bert_score import score as bscore  # pip install bert-score
    _, _, F = bscore(preds, refs, lang="en", rescale_with_baseline=True)
    out["BERTScore-F1"] = round(100 * F.mean().item(), 2)
    out["bertscore"] = "bert-score roberta-large, rescale_with_baseline=True"

print(json.dumps(out, indent=2))
if a.json:
    json.dump(out, open(a.json, "w"), indent=2)
