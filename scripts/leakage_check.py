"""Leakage diagnostic for the Code2Vuln release-level benchmark.

Uses only the target side (package, version) -> grouped advisory summary.
Baselines below never look at source code. If they score close to the
fine-tuned model, the reported scores are explained by package identity
leaking across a random example-level split, not by code understanding.
"""
import random
import sys
from collections import Counter, OrderedDict, defaultdict

import sacrebleu
from rouge_score import rouge_scorer

SEED = 42
path = sys.argv[1]

# --- 1. Parse (the CSV was written without quoting, so split on the first two commas)
groups = OrderedDict()
with open(path, encoding="utf-8", errors="replace") as f:
    next(f)
    for line in f:
        parts = line.rstrip("\n").split(",", 2)
        if len(parts) < 3:
            continue
        pkg, ver, summ = parts
        groups.setdefault((pkg, ver), []).append(summ.strip())

# Mirror the paper: concatenate all summaries of a release with ';'
data = [(pkg, ver, "; ".join(s)) for (pkg, ver), s in groups.items()]
print(f"raw groups (package,version): {len(data):,}")
print(f"distinct packages: {len({d[0] for d in data}):,}")
print(f"distinct target strings: {len({d[2] for d in data}):,}")


def split_random(items, seed=SEED):
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    a, b = int(0.8 * n), int(0.9 * n)
    return [items[i] for i in idx[:a]], [items[i] for i in idx[b:]]


def split_by_package(items, seed=SEED):
    pkgs = sorted({d[0] for d in items})
    random.Random(seed).shuffle(pkgs)
    n = len(pkgs)
    tr = set(pkgs[: int(0.8 * n)])
    te = set(pkgs[int(0.9 * n):])
    return [d for d in items if d[0] in tr], [d for d in items if d[0] in te]


scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)


def score(preds, refs):
    metric = sacrebleu.BLEU()
    bleu = metric.corpus_score(preds, [refs])
    r1 = rl = 0.0
    for p, r in zip(preds, refs):
        s = scorer.score(r, p)
        r1 += s["rouge1"].fmeasure
        rl += s["rougeL"].fmeasure
    n = len(refs)
    exact = sum(p == r for p, r in zip(preds, refs)) / n
    return bleu.score, r1 / n, rl / n, exact, str(metric.get_signature())


def evaluate(name, train, test):
    by_pkg = defaultdict(Counter)
    for p, _, t in train:
        by_pkg[p][t] += 1
    majority = Counter(t for _, _, t in train).most_common(1)[0][0]
    train_targets = {t for _, _, t in train}

    refs = [t for _, _, t in test]
    seen_pkg = sum(p in by_pkg for p, _, _ in test) / len(test)
    seen_tgt = sum(t in train_targets for t in refs) / len(test)

    lookup = [by_pkg[p].most_common(1)[0][0] if p in by_pkg else majority for p, _, _ in test]
    maj = [majority] * len(test)

    print(f"\n=== {name}  (train={len(train):,}  test={len(test):,})")
    print(f"test rows whose PACKAGE appears in train : {seen_pkg:6.1%}")
    print(f"test rows whose exact TARGET is in train : {seen_tgt:6.1%}")
    print(f"{'baseline (no code input)':28s} {'BLEU':>7s} {'ROUGE-1':>8s} {'ROUGE-L':>8s} {'exact':>7s}")
    for label, preds in [("package-name lookup", lookup), ("global majority", maj)]:
        b, r1, rl, ex, sig = score(preds, refs)
        print(f"{label:28s} {b:7.2f} {r1:8.4f} {rl:8.4f} {ex:7.1%}")
    return sig


sig = evaluate("RANDOM example-level 80/10/10 (paper's protocol)", *split_random(data))
evaluate("PACKAGE-DISJOINT 80/10/10", *split_by_package(data))
print(f"\nsacreBLEU signature: {sig}; ROUGE = rouge-score F1 with stemming, mean over samples (0-1)")
