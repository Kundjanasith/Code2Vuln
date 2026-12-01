"""Aggregate V100 runs into paper tables: mean +- sd over seeds, and paired significance tests.

Reads runs/<name>/metrics.json and runs/<name>/predictions_test.jsonl as written by run_v100.sh.
A run name ending in _s<k> is seed k of configuration <name without _s<k>>; names without a seed
(zero-shot) are a single deterministic run.

Outputs (in --out, default results/rq2):
  summary.csv / summary.md   one row per configuration: mean +- sd over seeds of every metric
  pairwise.csv / pairwise.md within each split, every pair of configurations compared on the same
                             test functions (vulnerable rows only, matched by id):
                             per-item ROUGE-L and CWE hit averaged over seeds, Wilcoxon signed-rank
                             (two-sided, zero differences dropped), Holm correction per split and metric,
                             and paired Vargha-Delaney A12 (share of items where A beats B, ties count half; > 0.5 favours A).
  summary.json               everything above

Usage: python aggregate.py [--runs runs] [--out results/rq2]
       python aggregate.py --selftest
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict
from itertools import combinations

SPLITS = ("repo_disjoint", "temporal", "random")
METRICS = ("BLEU", "ROUGE-1", "ROUGE-L", "BERTScore-F1", "CWE_acc", "CWE_macroF1", "detection_F1")
CWE_RE = re.compile(r"CWE-(\d+)", re.I)
SEED_RE = re.compile(r"^(.*)_s(\d+)$")


def split_of(cfg):
    for s in SPLITS:
        if f"_{s}" in cfg or cfg.startswith(s):
            return s
    return "unknown"


def load_runs(runs_dir):
    """-> {config: {seed: {"metrics": {...}, "preds": path}}}"""
    out = defaultdict(dict)
    for mp in sorted(glob.glob(os.path.join(runs_dir, "*", "metrics.json"))):
        d = os.path.dirname(mp)
        name = os.path.basename(d)
        m = SEED_RE.match(name)
        cfg, seed = (m[1], int(m[2])) if m else (name, 0)
        met = json.load(open(mp))
        if "detection" in met:
            met["detection_F1"] = met["detection"]["F1"]
        out[cfg][seed] = {"metrics": met, "preds": os.path.join(d, "predictions_test.jsonl")}
    return out


def fmt(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return ""
    return f"{st.mean(xs):.2f}" if len(xs) == 1 else f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f}"


def per_item(path, scorer):
    """Per-item ROUGE-L F1 (0-100) and CWE hit (0/1) for vulnerable rows, keyed by id."""
    rl, hit = {}, {}
    for line in open(path):
        r = json.loads(line)
        if r.get("label", 1) != 1:
            continue
        rl[r["id"]] = 100 * scorer.score(r["reference"], r["prediction"])["rougeL"].fmeasure
        gold = {c.upper() for c in r.get("cwe_ids") or []}
        if gold:
            pc = r.get("pred_cwe")
            if pc is None:
                m = CWE_RE.search(r["prediction"])
                pc = f"CWE-{m[1]}" if m else None
            hit[r["id"]] = float((pc or "").upper() in gold)
    return {"ROUGE-L": rl, "CWE_hit": hit}


def seed_mean(dicts):
    keys = set.intersection(*(set(d) for d in dicts))
    return {k: sum(d[k] for d in dicts) / len(dicts) for k in keys}


def a12(xs, ys):
    """Paired Vargha-Delaney A (probability of superiority on matched items): P(x_i > y_i) + 0.5 P(x_i = y_i).
    The unpaired version can contradict the means on tied, discrete per-item scores such as seed-averaged CWE hits."""
    gt = sum(x > y for x, y in zip(xs, ys))
    eq = sum(x == y for x, y in zip(xs, ys))
    return (gt + 0.5 * eq) / len(xs)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def wilcoxon_p(xs, ys):
    from scipy.stats import wilcoxon
    d = [x - y for x, y in zip(xs, ys)]
    if all(v == 0 for v in d):
        return 1.0
    return float(wilcoxon(xs, ys, zero_method="wilcox", alternative="two-sided").pvalue)


def write_table(rows, cols, csv_path, md_path):
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(md_path, "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n")


def main(runs_dir, out_dir):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    runs = load_runs(runs_dir)
    if not runs:
        sys.exit(f"no */metrics.json under {runs_dir}")
    os.makedirs(out_dir, exist_ok=True)

    summary = []
    for cfg in sorted(runs, key=lambda c: (split_of(c), c)):
        seeds = runs[cfg]
        row = {"config": cfg, "split": split_of(cfg), "n_seeds": len(seeds), "seeds": ",".join(map(str, sorted(seeds)))}
        for m in METRICS:
            row[m] = fmt([s["metrics"].get(m) for s in seeds.values()])
        row["n_test"] = next(iter(seeds.values()))["metrics"].get("n")
        summary.append(row)
    write_table(summary, ["config", "split", "n_seeds", "seeds", "n_test", *METRICS],
                os.path.join(out_dir, "summary.csv"), os.path.join(out_dir, "summary.md"))

    items = {}
    for cfg, seeds in runs.items():
        per = [per_item(s["preds"], scorer) for s in seeds.values() if os.path.exists(s["preds"])]
        if per:
            items[cfg] = {k: seed_mean([p[k] for p in per]) for k in ("ROUGE-L", "CWE_hit")}

    pairs = []
    by_split = defaultdict(list)
    for cfg in items:
        by_split[split_of(cfg)].append(cfg)
    for split, cfgs in sorted(by_split.items()):
        for metric in ("ROUGE-L", "CWE_hit"):
            block = []
            for a, b in combinations(sorted(cfgs), 2):
                ids = sorted(set(items[a][metric]) & set(items[b][metric]))
                if len(ids) < 10:
                    continue
                xs, ys = [items[a][metric][i] for i in ids], [items[b][metric][i] for i in ids]
                block.append({"split": split, "metric": metric, "A": a, "B": b, "n_items": len(ids),
                              "mean_A": round(st.mean(xs), 2 if metric == "ROUGE-L" else 4),
                              "mean_B": round(st.mean(ys), 2 if metric == "ROUGE-L" else 4),
                              "p": wilcoxon_p(xs, ys), "A12": round(a12(xs, ys), 3)})
            for r, pa in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = pa
                r["sig_0.05"] = "yes" if pa < 0.05 else "no"
                r["p"], r["p_holm"] = f"{r['p']:.2e}", f"{pa:.2e}"
            pairs += block
    write_table(pairs, ["split", "metric", "A", "B", "n_items", "mean_A", "mean_B", "p", "p_holm", "sig_0.05", "A12"],
                os.path.join(out_dir, "pairwise.csv"), os.path.join(out_dir, "pairwise.md"))
    json.dump({"summary": summary, "pairwise": pairs,
               "notes": "CWE_hit means in pairwise are fractions (0-1); summary metrics are 0-100. "
                        "Per-item scores averaged over seeds before testing; Holm per (split, metric)."},
              open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(open(os.path.join(out_dir, "summary.md")).read())
    print(f"{len(pairs)} pairwise comparisons -> {out_dir}/pairwise.md")


def selftest():
    """Synthetic runs: model 'good' copies the reference, 'bad' outputs noise. Checks parsing and test direction."""
    import random
    import tempfile
    rnd = random.Random(0)
    tmp = tempfile.mkdtemp()
    refs = [(f"GHSA-{i}|f.py|fn{i}|vul", f"CWE-{79 + i % 5}: path traversal in handler number {i} allows reads",
             [f"CWE-{79 + i % 5}"]) for i in range(60)]
    for model, good in (("good", True), ("bad", False)):
        for seed in (1, 2, 3):
            d = os.path.join(tmp, f"{model}_repo_disjoint_cwe_s{seed}")
            os.makedirs(d)
            with open(os.path.join(d, "predictions_test.jsonl"), "w") as f:
                for i, ref, cwe in refs:
                    pred = ref if good and rnd.random() < 0.9 else f"CWE-1 unrelated text {rnd.random()}"
                    f.write(json.dumps({"id": i, "prediction": pred, "reference": ref, "cwe_ids": cwe}) + "\n")
            json.dump({"n": 60, "ROUGE-L": 90.0 + seed if good else 5.0 + seed, "CWE_acc": 90.0 if good else 0.0},
                      open(os.path.join(d, "metrics.json"), "w"))
    out = os.path.join(tmp, "out")
    main(tmp, out)
    s = {r["config"]: r for r in json.load(open(os.path.join(out, "summary.json")))["summary"]}
    assert s["good_repo_disjoint_cwe"]["n_seeds"] == 3 and s["good_repo_disjoint_cwe"]["ROUGE-L"] == "92.00 ± 1.00", s
    p = json.load(open(os.path.join(out, "summary.json")))["pairwise"]
    assert len(p) == 2 and all(r["A"] == "bad_repo_disjoint_cwe" and r["A12"] < 0.2 and r["sig_0.05"] == "yes" for r in p), p
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/rq2")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a.runs, a.out)
