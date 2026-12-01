"""Additional analyses of existing predictions (no training). Writes results/extra/extra.json, paper tables and figures.

  baselines   : majority / BM25-retrieval vs. CodeT5+ 770M, paired Wilcoxon + A12 per split (Holm over all tests)
  tier        : CodeT5+ 770M by label tier (strict / standard), per split, mean +- sd over seeds
  length      : CodeT5+ 770M and BM25 by function-length quartile (repo-disjoint, temporal)
  per_cwe     : recall per gold CWE vs. its training frequency (CodeT5+ 770M, repo-disjoint, seeds pooled)
  hierarchy   : CWE accuracy counting a direct parent/child in MITRE's Research View (CWE-1000) as correct
  diversity   : distinct CWEs/outputs and share of outputs copied verbatim from training targets

Usage: venv/bin/python scripts/extra_analyses.py
"""
import glob
import json
import os
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from rouge_score import rouge_scorer  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUNS = os.path.join(ROOT, "predictions")
BASE = os.path.join(ROOT, "results/baselines")
SPL = os.path.join(ROOT, "data/splits")
OUT = os.path.join(ROOT, "results/extra")
TAB = os.path.join(ROOT, "paper/tables")
FIG = os.path.join(ROOT, "paper/figures")
os.makedirs(OUT, exist_ok=True)

SPLITS = ["repo_disjoint", "temporal", "random"]
MODELS = [("codet5-small", "CodeT5-small"), ("codet5-base", "CodeT5-base"), ("codet5p-220m", "CodeT5+ 220M"),
          ("codet5p-770m", "CodeT5+ 770M")]
SPLIT_NAME = {"repo_disjoint": "Repo-disjoint", "temporal": "Temporal", "random": "Random"}
PREFIX = re.compile(r"^\s*CWE-\w+\s*:\s*", re.I)
CWE_RE = re.compile(r"CWE-(\d+)", re.I)
SC = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def load(p):
    return [json.loads(l) for l in open(p)]


def target(r):
    s = r["summary"].strip() or r["details"].strip().split("\n")[0][:300]
    cwe = sorted(r["cwe_ids"])[0] if r["cwe_ids"] else "CWE-Other"
    return f"{cwe}: {s}"


def rid(r):
    return f'{r["advisory_id"]}|{r["file"]}|{r["qualname"]}|vul'


def pred_cwe(p):
    m = CWE_RE.search(p)
    return f"CWE-{m[1]}" if m else None


def score(path):
    """id -> {rl, rl_sum, hit, pc, pred}; vulnerable rows with gold CWEs keep hit, others hit=None."""
    out = {}
    for r in load(path):
        if r.get("label", 1) != 1:
            continue
        gold = {c.upper() for c in r.get("cwe_ids") or []}
        pc = pred_cwe(r["prediction"])
        out[r["id"]] = {
            "rl": 100 * SC.score(r["reference"], r["prediction"])["rougeL"].fmeasure,
            "rl_sum": 100 * SC.score(PREFIX.sub("", r["reference"]), PREFIX.sub("", r["prediction"]))["rougeL"].fmeasure,
            "hit": (float((pc or "") in gold) if gold else None), "pc": pc, "gold": gold, "pred": r["prediction"]}
    return out


def runs(model, split):
    return [score(p) for p in sorted(glob.glob(os.path.join(RUNS, f"{model}_{split}_cwe_s[0-9]", "predictions_test.jsonl")))]


def mean_sd(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def avg(rows, key, ids=None):
    v = [r[key] for i, r in rows.items() if (ids is None or i in ids) and r[key] is not None]
    return 100 * st.mean(v) if key == "hit" else st.mean(v)


def a12(xs, ys):
    return (sum(x > y for x, y in zip(xs, ys)) + 0.5 * sum(x == y for x, y in zip(xs, ys))) / len(xs)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


res = {}
test = {s: {rid(r): r for r in load(os.path.join(SPL, s, "test.jsonl"))} for s in SPLITS}
train = {s: load(os.path.join(SPL, s, "train.jsonl")) for s in SPLITS}
big = {s: runs("codet5p-770m", s) for s in SPLITS}
bm25 = {s: score(os.path.join(BASE, f"bm25_{s}", "predictions_test.jsonl")) for s in SPLITS}
maj = {s: score(os.path.join(BASE, f"majority_{s}", "predictions_test.jsonl")) for s in SPLITS}

# ---------------------------------------------------------------- baselines vs. best model (paired)
tests = []
for s in SPLITS:
    for key, name in [("rl_sum", "ROUGE-L$_\\text{sum}$"), ("hit", "CWE hit")]:
        ids = sorted(set.intersection(*(set(i for i, r in run.items() if r[key] is not None) for run in big[s]))
                     & set(i for i, r in bm25[s].items() if r[key] is not None))
        m = [st.mean(run[i][key] for run in big[s]) for i in ids]
        b = [bm25[s][i][key] for i in ids]
        p = 1.0 if all(x == y for x, y in zip(m, b)) else float(wilcoxon(m, b).pvalue)
        tests.append({"split": s, "metric": name, "n": len(ids), "model": st.mean(m) * (100 if key == "hit" else 1),
                      "bm25": st.mean(b) * (100 if key == "hit" else 1), "p": p, "A12": a12(m, b)})
for t, ph in zip(tests, holm([t["p"] for t in tests])):
    t["p_holm"] = ph
res["baseline_tests"] = tests

base_metrics = {}
for name in ["majority", "bm25"]:
    for s in SPLITS:
        d = os.path.join(BASE, f"{name}_{s}")
        m = json.load(open(os.path.join(d, "metrics.json")))
        m.update(json.load(open(os.path.join(d, "summary_metrics.json"))))
        base_metrics[f"{name}_{s}"] = m
res["baseline_metrics"] = base_metrics

# ---------------------------------------------------------------- tier
tier = {}
for s in SPLITS:
    ids = {t: {i for i, r in test[s].items() if r["label_tier"] == t} for t in ("strict", "standard")}
    tier[s] = {t: {"n": len(ids[t]),
                   "cwe_acc": mean_sd([avg(run, "hit", ids[t]) for run in big[s]]),
                   "rl_sum": mean_sd([avg(run, "rl_sum", ids[t]) for run in big[s]]),
                   "bm25_cwe_acc": avg(bm25[s], "hit", ids[t]), "bm25_rl_sum": avg(bm25[s], "rl_sum", ids[t])}
               for t in ids}
res["tier"] = tier

# ---------------------------------------------------------------- length quartiles (whole dataset)
allfun = load(os.path.join(ROOT, "data/functions.jsonl"))
qs = st.quantiles([r["n_lines"] for r in allfun], n=4)
BINS = [(0, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], 1e9)]
BIN_LAB = [f"$\\le${int(qs[0])}", f"{int(qs[0]) + 1}--{int(qs[1])}", f"{int(qs[1]) + 1}--{int(qs[2])}", f"$>${int(qs[2])}"]
length = {}
for s in ["repo_disjoint", "temporal"]:
    length[s] = []
    for lo, hi in BINS:
        ids = {i for i, r in test[s].items() if lo < r["n_lines"] <= hi}
        length[s].append({"n": len(ids), "cwe_acc": mean_sd([avg(run, "hit", ids) for run in big[s]]),
                          "rl_sum": mean_sd([avg(run, "rl_sum", ids) for run in big[s]]),
                          "bm25_cwe_acc": avg(bm25[s], "hit", ids), "bm25_rl_sum": avg(bm25[s], "rl_sum", ids)})
res["length"] = {"quartiles": qs, "bins": BIN_LAB, "by_split": length}

# ---------------------------------------------------------------- per-CWE recall vs. training frequency
per_cwe = {}
for s in ["repo_disjoint", "temporal"]:
    trfreq = Counter(target(r).split(":")[0] for r in train[s])
    rec = defaultdict(list)
    rec_b = defaultdict(list)
    for i, r in test[s].items():
        if not r["cwe_ids"]:
            continue
        c = sorted(r["cwe_ids"])[0]
        for run in big[s]:
            if i in run:
                rec[c].append(run[i]["hit"])
        if i in bm25[s]:
            rec_b[c].append(bm25[s][i]["hit"])
    rows = [{"cwe": c, "train": trfreq.get(c, 0), "test": len(rec_b[c]), "recall": 100 * st.mean(v),
             "bm25_recall": 100 * st.mean(rec_b[c]) if rec_b[c] else None} for c, v in rec.items()]
    rows.sort(key=lambda x: -x["test"])
    ok = [x for x in rows if x["test"] >= 3]
    rho, p = spearmanr([x["train"] for x in ok], [x["recall"] for x in ok])
    unseen = [x for x in rows if x["train"] == 0]
    predicted = Counter(run[i]["pc"] for run in big[s] for i in run)
    per_cwe[s] = {"rows": rows, "spearman_rho": rho, "spearman_p": p, "n_classes_test": len(rows),
                  "n_classes_ge3": len(ok), "n_classes_zero_recall": sum(x["recall"] == 0 for x in rows),
                  "unseen_classes": len(unseen), "unseen_functions": sum(x["test"] for x in unseen),
                  "pct_test_in_top5_train": 100 * sum(x["test"] for x in rows if x["cwe"] in
                                                      [c for c, _ in trfreq.most_common(5)]) / sum(x["test"] for x in rows),
                  "distinct_predicted_cwes": len(predicted)}
res["per_cwe"] = per_cwe

# ---------------------------------------------------------------- CWE hierarchy (Research View 1000)
ns = {"c": "http://cwe.mitre.org/cwe-8"}
xmlp = sorted(glob.glob(os.path.join(ROOT, "data/cwe/cwec_v*.xml")))[-1]
parents = defaultdict(set)
for w in ET.parse(xmlp).getroot().iterfind(".//c:Weakness", ns):
    for rw in w.iterfind(".//c:Related_Weakness", ns):
        if rw.get("Nature") == "ChildOf" and rw.get("View_ID") == "1000":
            parents[f"CWE-{w.get('ID')}"].add(f"CWE-{rw.get('CWE_ID')}")
children = defaultdict(set)
for c, ps in parents.items():
    for p in ps:
        children[p].add(c)


def near(pc, gold):
    if not pc:
        return False
    return pc in gold or any(pc in parents[g] or pc in children[g] or (parents[pc] & parents[g]) for g in gold)


def near_strict(pc, gold):  # parent or child only (no siblings)
    return bool(pc) and (pc in gold or any(pc in parents[g] or pc in children[g] for g in gold))


hier = {}
for s in SPLITS:
    for model, label in MODELS + [("bm25", "BM25 retrieval")]:
        rs = [bm25[s]] if model == "bm25" else runs(model, s)
        if not rs:
            continue
        exact, pc_, sib = [], [], []
        for run in rs:
            v = [r for r in run.values() if r["gold"]]
            exact.append(100 * st.mean(r["hit"] for r in v))
            pc_.append(100 * st.mean(near_strict(r["pc"], r["gold"]) for r in v))
            sib.append(100 * st.mean(near(r["pc"], r["gold"]) for r in v))
        hier[f"{model}_{s}"] = {"label": label, "split": s, "exact": mean_sd(exact), "parent_child": mean_sd(pc_),
                                "with_siblings": mean_sd(sib)}
res["hierarchy"] = {"cwe_xml": os.path.basename(xmlp), "rows": hier}

# ---------------------------------------------------------------- diversity / copying
div = {}
for s in SPLITS:
    tr_t = {target(r) for r in train[s]}
    tr_s = {PREFIX.sub("", t) for t in tr_t}
    for model, label in MODELS + [("bm25", "BM25 retrieval")]:
        rs = [bm25[s]] if model == "bm25" else runs(model, s)
        if not rs:
            continue
        d = {"distinct_cwe": [], "distinct_out_pct": [], "copy_target_pct": [], "copy_summary_pct": []}
        for run in rs:
            preds = [r["pred"] for r in run.values()]
            d["distinct_cwe"].append(len({r["pc"] for r in run.values() if r["pc"]}))
            d["distinct_out_pct"].append(100 * len(set(preds)) / len(preds))
            d["copy_target_pct"].append(100 * st.mean(p in tr_t for p in preds))
            d["copy_summary_pct"].append(100 * st.mean(PREFIX.sub("", p) in tr_s for p in preds))
        div[f"{model}_{s}"] = {"label": label, "split": s, **{k: mean_sd(v) for k, v in d.items()}}
res["diversity"] = div

json.dump(res, open(os.path.join(OUT, "extra.json"), "w"), indent=1, default=float)


# ================================================================ LaTeX tables
def pm(x, nd=1):
    m, s = x
    return f"{m:.{nd}f} {{\\scriptsize$\\pm${s:.{nd}f}}}"


def f1(x):
    return f"{x:.1f}"


# Table: baselines
L = ["\\begin{table}[t]", "\\centering", "\\small\\setlength{\\tabcolsep}{3.5pt}",
     "\\caption{Non-learning baselines compared with the best fine-tuned model}\\label{tab:baselines}",
     "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{" + "\\begin{tabular}{llrrrrrr}", "\\toprule",
     "Split & Method & ROUGE-L$_\\text{full}$ & ROUGE-L$_\\text{sum}$ & BERTSc.$_\\text{sum}$ & BLEU-4 & CWE Acc. & CWE F1$_\\text{macro}$ \\\\",
     "\\midrule"]
summ = {r["config"]: r for r in csv_rows} if (csv_rows := None) else None
rq2 = {}
for p in glob.glob(os.path.join(RUNS, "codet5p-770m_*_cwe_s[0-9]")):
    name = os.path.basename(p)
    s = next(x for x in SPLITS if f"_{x}_" in name)
    m = json.load(open(os.path.join(p, "metrics.json")))
    m.update(json.load(open(os.path.join(p, "summary_metrics.json"))))
    rq2.setdefault(s, []).append(m)
for k, s in enumerate(SPLITS):
    rows = [("Majority", base_metrics[f"majority_{s}"]), ("BM25 retrieval", base_metrics[f"bm25_{s}"])]
    for j, (lab, m) in enumerate(rows):
        L.append(("\\multirow{3}{*}{" + SPLIT_NAME[s] + "}" if j == 0 else "") +
                 f" & {lab} & {f1(m['ROUGE-L'])} & {f1(m['ROUGE-L_sum'])} & {f1(m['BERTScore-F1_sum'])} & "
                 f"{f1(m['BLEU'])} & {f1(m['CWE_acc'])} & {f1(m['CWE_macroF1'])} \\\\")
    ms = rq2[s]
    g = lambda key: mean_sd([m[key] for m in ms])  # noqa: E731
    L.append(f" & CodeT5+ 770M & {pm(g('ROUGE-L'))} & {pm(g('ROUGE-L_sum'))} & {pm(g('BERTScore-F1_sum'))} & "
             f"{pm(g('BLEU'))} & {pm(g('CWE_acc'))} & {pm(g('CWE_macroF1'))} \\\\")
    if k < 2:
        L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(TAB, "tab_baselines.tex"), "w").write("\n".join(L) + "\n")

# Table: tier + length
L = ["\\begin{table}[t]", "\\centering", "\\small\\setlength{\\tabcolsep}{3.5pt}",
     "\\caption{Results by label tier and by function length}\\label{tab:breakdown}",
     "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{" + "\\begin{tabular}{llrrrrr}", "\\toprule",
     " & & & \\multicolumn{2}{c}{CWE Acc.} & \\multicolumn{2}{c}{ROUGE-L$_\\text{sum}$} \\\\",
     "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "Split & Subset & $n$ & 770M & BM25 & 770M & BM25 \\\\", "\\midrule"]
for k, s in enumerate(["repo_disjoint", "temporal"]):
    rows = [(f"{t} tier", tier[s][t]) for t in ("strict", "standard")] + \
           [(f"{lab} lines", r) for lab, r in zip(BIN_LAB, length[s])]
    for j, (lab, r) in enumerate(rows):
        L.append(("\\multirow{6}{*}{" + SPLIT_NAME[s] + "}" if j == 0 else "") +
                 f" & {lab} & {r['n']} & {pm(r['cwe_acc'])} & {f1(r['bm25_cwe_acc'])} & {pm(r['rl_sum'])} & {f1(r['bm25_rl_sum'])} \\\\")
        if j == 1:
            L.append("\\cmidrule(lr){2-7}")
    if k == 0:
        L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(TAB, "tab_breakdown.tex"), "w").write("\n".join(L) + "\n")

# Table: hierarchy + diversity
L = ["\\begin{table}[t]", "\\centering", "\\small\\setlength{\\tabcolsep}{3pt}",
     "\\caption{Hierarchy-aware CWE accuracy and output diversity}\\label{tab:hierarchy}",
     "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{" + "\\begin{tabular}{llrrrrrr}", "\\toprule",
     " & & \\multicolumn{3}{c}{CWE Acc.} & \\multicolumn{3}{c}{Outputs} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     "Split & Model & Exact & +Parent/child & +Siblings & Distinct CWEs & Distinct (\\%) & Copied (\\%) \\\\", "\\midrule"]
for k, s in enumerate(SPLITS):
    first = True
    for model, label in MODELS + [("bm25", "BM25 retrieval")]:
        key = f"{model}_{s}"
        if key not in hier:
            continue
        h, d = hier[key], div[key]
        L.append(("\\multirow{" + str(sum(f'{m}_{s}' in hier for m, _ in MODELS + [('bm25', '')])) + "}{*}{" + SPLIT_NAME[s] + "}" if first else "") +
                 f" & {label} & {h['exact'][0]:.1f} & {h['parent_child'][0]:.1f} & {h['with_siblings'][0]:.1f} & "
                 f"{d['distinct_cwe'][0]:.0f} & {d['distinct_out_pct'][0]:.1f} & {d['copy_target_pct'][0]:.1f} \\\\")
        first = False
    if k < 2:
        L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(TAB, "tab_hierarchy.tex"), "w").write("\n".join(L) + "\n")

# ================================================================ figures
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
for ax, s in zip(axes, ["repo_disjoint", "temporal"]):
    rows = [r for r in per_cwe[s]["rows"] if r["test"] >= 3]
    x = [r["train"] + 1 for r in rows]
    ax.scatter(x, [r["recall"] for r in rows], s=[8 + 3 * r["test"] for r in rows], color=C[0], alpha=0.75,
               edgecolor="white", linewidth=0.5, label="CodeT5+ 770M")
    ax.scatter(x, [r["bm25_recall"] for r in rows], s=10, marker="x", color=C[1], linewidth=0.8, label="BM25 retrieval")
    for r in sorted(rows, key=lambda r: -r["test"])[:6]:
        ax.annotate(r["cwe"].replace("CWE-", ""), (r["train"] + 1, r["recall"]), xytext=(3, 3),
                    textcoords="offset points", fontsize=6.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("training functions with this CWE (+1, log)")
    ax.set_title(f"({'ab'[SPLITS.index(s)]}) {SPLIT_NAME[s]}: Spearman $\\rho$={per_cwe[s]['spearman_rho']:.2f}",
                 fontsize=8, color=INK, loc="left")
axes[0].set_ylabel("per-CWE recall (%)")
axes[0].legend(loc="upper left", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_cwe_freq.pdf"))

# confusion of the best model: gold (primary) CWE vs. predicted CWE, repo-disjoint, seeds pooled
s = "repo_disjoint"
pairs = [(sorted(test[s][i]["cwe_ids"])[0], run[i]["pc"] or "none") for run in big[s] for i in run
         if i in test[s] and test[s][i]["cwe_ids"]]
gold_top = [c for c, _ in Counter(g for g, _ in pairs).most_common(10)]
pred_top = [c for c, _ in Counter(p for _, p in pairs).most_common(8)]
M = [[sum(1 for g, p in pairs if g == gc and p == pc) for pc in pred_top] +
     [sum(1 for g, p in pairs if g == gc and p not in pred_top)] for gc in gold_top]
rows_tot = [sum(r) for r in M]
Mp = [[100 * v / t for v in r] for r, t in zip(M, rows_tot)]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.grid(False)
im = ax.imshow(Mp, cmap="Blues", vmin=0, vmax=100, aspect="auto")
cols = [c.replace("CWE-", "") for c in pred_top] + ["other"]
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=0)
ax.set_yticks(range(len(gold_top)))
ax.set_yticklabels([f"{c.replace('CWE-', '')} (n={t // len(big[s])})" for c, t in zip(gold_top, rows_tot)])
for i, r in enumerate(Mp):
    for j, v in enumerate(r):
        if v >= 5:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > 55 else INK)
ax.set_xlabel("predicted CWE (CodeT5+ 770M, 3 seeds pooled)")
ax.set_ylabel("gold CWE (test functions)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_confusion.pdf"))
res["confusion"] = {"gold": gold_top, "pred": pred_top, "counts": M}

# tier x split: the leakage mechanism
fig, ax = plt.subplots(figsize=(3.4, 2.1))
xs = range(len(SPLITS))
for k, (t, col) in enumerate([("strict", C[0]), ("standard", C[1])]):
    m = [tier[s][t]["cwe_acc"][0] for s in SPLITS]
    e = [tier[s][t]["cwe_acc"][1] for s in SPLITS]
    ax.bar([x + (k - 0.5) * 0.38 for x in xs], m, 0.36, yerr=e, color=col, label=f"{t} tier",
           error_kw={"lw": 0.7, "ecolor": MUTED})
ax.set_xticks(list(xs))
ax.set_xticklabels([SPLIT_NAME[s] for s in SPLITS])
ax.set_ylabel("CWE accuracy (%)")
ax.legend(loc="upper left", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_tier_split.pdf"))

# dataset funnel table (from RQ1 landscape output)
land = json.load(open(os.path.join(ROOT, "results/rq1/landscape.json")))
open(os.path.join(OUT, "landscape_keys.txt"), "w").write(json.dumps(list(land.keys())))
json.dump(res, open(os.path.join(OUT, "extra.json"), "w"), indent=1, default=float)

print(json.dumps({k: res[k] for k in ["baseline_tests", "tier"]}, indent=1, default=float))
print("length", json.dumps(res["length"], default=float))
for s in per_cwe:
    print(s, {k: v for k, v in per_cwe[s].items() if k != "rows"}, per_cwe[s]["rows"][:8])
for k, v in hier.items():
    print("hier", k, v["exact"][0], v["parent_child"][0], v["with_siblings"][0])
for k, v in div.items():
    print("div", k, v["distinct_cwe"][0], round(v["distinct_out_pct"][0], 1), round(v["copy_target_pct"][0], 1), round(v["copy_summary_pct"][0], 1))
