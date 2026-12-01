"""Create leakage-controlled splits from functions.jsonl.

  repo_disjoint : 80/10/10 over GitHub repositories (no repo shared across splits)
  temporal      : by advisory publication date (80th / 90th percentile cut-offs)
  random        : naive function-level 80/10/10 (RQ5 leakage comparison only)

Both splits: label tiers {strict, standard} only, exact-duplicate functions removed
(whitespace-normalised), and any val/test function whose code also occurs in train dropped.

Usage: python make_splits.py functions.jsonl out_dir [--tiers strict,standard]
"""
import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("functions")
ap.add_argument("out_dir")
ap.add_argument("--tiers", default="strict,standard")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()


def norm_hash(code):
    return hashlib.sha1(re.sub(r"\s+", " ", code).strip().encode()).hexdigest()


rows = [json.loads(l) for l in open(a.functions)]
tiers = set(a.tiers.split(","))
n0 = len(rows)
rows = [r for r in rows if r["label_tier"] in tiers]
seen, uniq = set(), []
for r in rows:
    h = norm_hash(r["vulnerable_code"])
    if h not in seen:
        seen.add(h)
        r["code_hash"] = h
        uniq.append(r)
print(f"rows: {n0:,} -> tier filter {len(rows):,} -> dedup {len(uniq):,}")


def write(name, parts):
    d = os.path.join(a.out_dir, name)
    os.makedirs(d, exist_ok=True)
    train_hashes = {r["code_hash"] for r in parts["train"]}
    train_repos = {r["repo"] for r in parts["train"]}
    train_tgts = {r["summary"] for r in parts["train"]}
    stats = {}
    for split, rs in parts.items():
        dropped = 0
        if split != "train":
            keep = [r for r in rs if r["code_hash"] not in train_hashes]
            dropped, rs = len(rs) - len(keep), keep
        with open(os.path.join(d, f"{split}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        stats[split] = {
            "functions": len(rs), "advisories": len({r["advisory_id"] for r in rs}),
            "repos": len({r["repo"] for r in rs}), "dropped_code_overlap_with_train": dropped,
            "pct_repo_seen_in_train": round(100 * sum(r["repo"] in train_repos for r in rs) / max(len(rs), 1), 1) if split != "train" else None,
            "pct_summary_seen_in_train": round(100 * sum(r["summary"] in train_tgts for r in rs) / max(len(rs), 1), 1) if split != "train" else None,
            "with_cwe": sum(bool(r["cwe_ids"]) for r in rs),
            "date_range": [min(r["published"] for r in rs)[:10], max(r["published"] for r in rs)[:10]] if rs else None,
        }
    json.dump(stats, open(os.path.join(d, "stats.json"), "w"), indent=2)
    print(f"\n== {name}")
    for s, v in stats.items():
        print(f"  {s:5s} {v}")


# repo-disjoint
repos = sorted({r["repo"] for r in uniq})
random.Random(a.seed).shuffle(repos)
n = len(repos)
assign = {rp: ("train" if i < 0.8 * n else "valid" if i < 0.9 * n else "test") for i, rp in enumerate(repos)}
parts = {s: [r for r in uniq if assign[r["repo"]] == s] for s in ("train", "valid", "test")}
write("repo_disjoint", parts)

# temporal (cut-offs at advisory level so one advisory never straddles splits)
adv_dates = sorted({(r["published"], r["advisory_id"]) for r in uniq})
c1, c2 = adv_dates[int(0.8 * len(adv_dates))][0], adv_dates[int(0.9 * len(adv_dates))][0]
parts = {"train": [r for r in uniq if r["published"] < c1],
         "valid": [r for r in uniq if c1 <= r["published"] < c2],
         "test": [r for r in uniq if r["published"] >= c2]}
print(f"\ntemporal cut-offs: valid from {c1[:10]}, test from {c2[:10]}")
write("temporal", parts)

# random (RQ5 only): naive function-level 80/10/10, the protocol used by the old benchmark.
# Functions of one advisory can land in train and test, so the target summary leaks.
# Built last with its own RNG so the two splits above stay byte-identical.
funcs = list(uniq)
random.Random(a.seed + 1).shuffle(funcs)
n = len(funcs)
write("random", {"train": funcs[: int(0.8 * n)], "valid": funcs[int(0.8 * n): int(0.9 * n)],
                 "test": funcs[int(0.9 * n):]})

print("\ntop CWEs (deduplicated):", Counter(c for r in uniq for c in r["cwe_ids"]).most_common(10))
