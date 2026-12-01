"""Truncation analysis for the input budget (reviewer comment #5: 512 tokens unjustified).

For every function in the final dataset and each tokenizer, reports:
  - token-length percentiles of the vulnerable function;
  - % of functions that fit completely in 256 / 512 / 1024 tokens;
  - % of functions whose FIRST and ALL fix-changed lines (vulnerable vs. patched, difflib) fall inside
    the budget, i.e. whether truncation can cut away the code the fix touches.

Usage: python token_coverage.py data/splits/repo_disjoint results/token_coverage.json \
           [--tokenizers Salesforce/codet5-base,Salesforce/codet5p-220m,Qwen/Qwen2.5-Coder-7B-Instruct]
"""
import argparse
import difflib
import json
import os

import numpy as np
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("split_dir")
ap.add_argument("out")
ap.add_argument("--tokenizers", default="Salesforce/codet5-base,Salesforce/codet5p-220m,Qwen/Qwen2.5-Coder-7B-Instruct")
ap.add_argument("--budgets", default="256,512,1024")
a = ap.parse_args()
budgets = [int(b) for b in a.budgets.split(",")]

rows = [json.loads(l) for s in ("train", "valid", "test") for l in open(os.path.join(a.split_dir, f"{s}.jsonl"))]


def changed_lines(r):
    """0-based indices of lines in the vulnerable function that the fix replaces or deletes.
    Pure insertions are attributed to the line before the insertion point."""
    v, p = r["vulnerable_code"].splitlines(), (r.get("patched_code") or "").splitlines()
    idx = set()
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(a=v, b=p, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            idx.update(range(i1, i2))
        elif tag == "insert":
            idx.add(max(i1 - 1, 0))
    return sorted(idx)


chg = [changed_lines(r) for r in rows]
out = {"n_functions": len(rows), "pct_with_identified_change": round(100 * sum(bool(c) for c in chg) / len(rows), 1),
       "budgets": budgets, "tokenizers": {}}
for name in a.tokenizers.split(","):
    tok = AutoTokenizer.from_pretrained(name)
    total, first_end, last_end = [], [], []
    for r, c in zip(rows, chg):
        lines = r["vulnerable_code"].splitlines(keepends=True)
        # token offset at the end of each line (prefix tokenisation; exact for BPE up to boundary merges)
        ends, acc = [], ""
        n_tot = len(tok(r["vulnerable_code"], add_special_tokens=False)["input_ids"])
        if c:
            want = {c[0], c[-1]}
            for i, ln in enumerate(lines):
                acc += ln
                if i in want:
                    ends.append((i, len(tok(acc, add_special_tokens=False)["input_ids"])))
            d = dict(ends)
            first_end.append(d.get(c[0], n_tot)); last_end.append(d.get(c[-1], n_tot))
        total.append(n_tot)
    total = np.array(total); fe, le = np.array(first_end), np.array(last_end)
    out["tokenizers"][name] = {
        "token_len_percentiles": {p: int(np.percentile(total, p)) for p in (25, 50, 75, 90, 95, 99)},
        "pct_fully_covered": {b: round(100 * float((total <= b).mean()), 1) for b in budgets},
        "pct_first_change_covered": {b: round(100 * float((fe <= b).mean()), 1) for b in budgets},
        "pct_all_changes_covered": {b: round(100 * float((le <= b).mean()), 1) for b in budgets},
    }
    print(name, json.dumps(out["tokenizers"][name]), flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "tokenizers"}))
