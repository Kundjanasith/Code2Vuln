"""Text metrics on the summary part only: strips a leading "CWE-<id>:" from predictions and references.

Why: with the cwe_summary target every reference and nearly every prediction starts with "CWE-<n>:", which gives
ROUGE/BERTScore shared tokens regardless of summary quality and makes cwe_summary vs summary-only runs incomparable.
Vulnerable functions only (label 1). Writes <run>/summary_metrics.json: {"n", "ROUGE-L_sum", "BERTScore-F1_sum"}.

Usage: python summary_metrics.py <runs_dir> [--no-bertscore]
"""
import argparse
import glob
import json
import os
import re

from rouge_score import rouge_scorer

PREFIX = re.compile(r"^\s*CWE-\w+\s*:\s*", re.I)
ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("--no-bertscore", action="store_true")
a = ap.parse_args()
sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
for p in sorted(glob.glob(os.path.join(a.runs, "*", "predictions_test.jsonl"))):
    out = os.path.join(os.path.dirname(p), "summary_metrics.json")
    if os.path.exists(out):
        continue
    rows = [json.loads(l) for l in open(p)]
    rows = [r for r in rows if r.get("label", 1) == 1]
    P = [PREFIX.sub("", r["prediction"]) for r in rows]
    R = [PREFIX.sub("", r["reference"]) for r in rows]
    m = {"n": len(rows), "ROUGE-L_sum": round(100 * sum(sc.score(r, q)["rougeL"].fmeasure for q, r in zip(P, R)) / len(rows), 2)}
    if not a.no_bertscore:
        from bert_score import score as bscore
        _, _, F = bscore(P, R, lang="en", rescale_with_baseline=True)
        m["BERTScore-F1_sum"] = round(100 * F.mean().item(), 2)
    json.dump(m, open(out, "w"), indent=2)
    print(os.path.basename(os.path.dirname(p)), m, flush=True)
