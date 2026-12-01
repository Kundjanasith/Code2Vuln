"""Non-learning baselines on the three splits (no training, CPU only).

  majority  : every test function gets the most frequent training target ("CWE-<id>: <summary>").
  majcwe    : the most frequent training CWE, with the most frequent training summary of that CWE.
  bm25      : retrieval (NNGen-style): the training function whose code is most similar (BM25 over identifier
              and keyword tokens) donates its target. Reads the code, never the package/repo/file name.

Targets are built exactly as in train_seq2seq.py (cwe_summary). Output: <out>/<baseline>_<split>/predictions_test.jsonl
in the same format as model runs, so evaluate.py and summary_metrics.py apply unchanged.

Usage: python scripts/baselines.py --splits data/splits --out results/baselines
"""
import argparse
import json
import math
import os
import re
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="data/splits")
ap.add_argument("--out", default="results/baselines")
a = ap.parse_args()

TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def target(r):  # identical to train_seq2seq.target_text with --target cwe_summary
    s = r["summary"].strip() or r["details"].strip().split("\n")[0][:300]
    cwe = sorted(r["cwe_ids"])[0] if r["cwe_ids"] else "CWE-Other"
    return f"{cwe}: {s}"


def tokens(code):
    out = []
    for t in TOK.findall(code):
        out.append(t.lower())
        parts = re.findall(r"[a-z]+|[A-Z][a-z]*|[0-9]+", t)  # split snake_case / camelCase
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / len(docs)
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.post = {}
        for i, d in enumerate(self.tf):
            for t in d:
                self.post.setdefault(t, []).append(i)

    def best(self, q):
        sc = Counter()
        for t in set(q):
            if t not in self.idf:
                continue
            for i in self.post[t]:
                f = self.tf[i][t]
                sc[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sc.most_common(1)[0][0] if sc else 0


def load(p):
    return [json.loads(l) for l in open(p)]


for split in ["repo_disjoint", "temporal", "random"]:
    tr = load(os.path.join(a.splits, split, "train.jsonl"))
    te = load(os.path.join(a.splits, split, "test.jsonl"))
    tgt = [target(r) for r in tr]
    maj = Counter(tgt).most_common(1)[0][0]
    cwe_major = Counter(t.split(":")[0] for t in tgt).most_common(1)[0][0]
    majcwe = Counter(t for t in tgt if t.split(":")[0] == cwe_major).most_common(1)[0][0]
    index = BM25([tokens(r["vulnerable_code"]) for r in tr])
    preds = {"majority": lambda r: maj, "majcwe": lambda r: majcwe,
             "bm25": lambda r: tgt[index.best(tokens(r["vulnerable_code"]))]}
    for name, f in preds.items():
        d = os.path.join(a.out, f"{name}_{split}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "predictions_test.jsonl"), "w") as fh:
            for r in te:
                row = {"id": f'{r["advisory_id"]}|{r["file"]}|{r["qualname"]}|vul', "prediction": f(r),
                       "reference": target(r), "cwe_ids": r["cwe_ids"], "label": 1}
                fh.write(json.dumps(row) + "\n")
        print(name, split, len(te), flush=True)
