"""Generate the paper's LaTeX tables directly from result files (no hand-copied numbers).

Usage: python make_tables.py --runs predictions --out paper/tables
Writes: tab_splits.tex, tab_rq2.tex, tab_rq3.tex, tab_rq5.tex, tab_pairwise.tex, numbers.tex (\\newcommand macros
for numbers quoted in the text, so prose and tables cannot drift apart).
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

MODELS = [("codet5-small", "CodeT5-small", "60M"), ("codet5-base", "CodeT5-base", "220M"),
          ("codet5p-220m", "CodeT5+ 220M", "220M"), ("codet5p-770m", "CodeT5+ 770M", "770M")]
# *_sum = summary part only, "CWE-<n>:" prefix removed (summary_metrics.py); full-string scores share the prefix tokens
COLS = [("ROUGE-L", "ROUGE-L$_\\text{full}$"), ("ROUGE-L_sum", "ROUGE-L$_\\text{sum}$"),
        ("BERTScore-F1_sum", "BERTSc.$_\\text{sum}$"), ("BLEU", "BLEU-4"), ("CWE_acc", "CWE Acc."),
        ("CWE_macroF1", "CWE F1$_\\text{macro}$")]


def load(runs):
    out = defaultdict(dict)
    for mp in glob.glob(os.path.join(runs, "*", "metrics.json")):
        name = os.path.basename(os.path.dirname(mp))
        m = re.match(r"^(.*)_s(\d+)$", name)
        cfg, seed = (m[1], int(m[2])) if m else (name, 0)
        m = json.load(open(mp))
        sm = os.path.join(os.path.dirname(mp), "summary_metrics.json")
        if os.path.exists(sm):
            m.update({k: v for k, v in json.load(open(sm)).items() if k != "n"})
        out[cfg][seed] = m
    return out


def ms(vals, bold=False):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    s = f"{st.mean(vals):.1f}" + (f" {{\\scriptsize$\\pm${st.stdev(vals):.1f}}}" if len(vals) > 1 else "")
    return f"\\textbf{{{s}}}" if bold else s


def mean(runs, cfg, key):
    v = [m.get(key) for m in runs.get(cfg, {}).values() if m.get(key) is not None]
    return st.mean(v) if v else None


def table(path, caption, label, header, rows, colspec):
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\\setlength{\\tabcolsep}{3.5pt}\n\\caption{" + caption + "}\\label{" + label + "}\n")
        f.write("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{\\begin{tabular}{" + colspec + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write("\\midrule\n" if r == "MID" else " & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def main(a):
    os.makedirs(a.out, exist_ok=True)
    R = load(a.runs)
    macros = {}

    # RQ2: main grid
    rows = []
    for split, sname in (("repo_disjoint", "Repo-disjoint"), ("temporal", "Temporal")):
        best = {k: max((mean(R, f"{m}_{split}_cwe", k) or -1) for m, _, _ in MODELS) for k, _ in COLS}
        for i, (m, disp, size) in enumerate(MODELS):
            cfg = f"{m}_{split}_cwe"
            cells = [ms([r.get(k) for r in R[cfg].values()], bold=abs((mean(R, cfg, k) or -2) - best[k]) < 1e-9)
                     for k, _ in COLS]
            rows.append([f"\\multirow{{4}}{{*}}{{{sname}}}" if i == 0 else "", disp, size] + cells)
        rows.append("MID")
    rows = rows[:-1]
    table(os.path.join(a.out, "tab_rq2.tex"),
          "RQ2: fine-tuned models on the leakage-controlled splits", "tab:rq2",
          ["Split", "Model", "Params"] + [c for _, c in COLS], rows, "llr" + "r" * len(COLS))

    # RQ5: protocol comparison for the best model
    rows = []
    for split, sname in (("random", "Random (naive)"), ("repo_disjoint", "Repo-disjoint"), ("temporal", "Temporal")):
        cfg = f"codet5p-770m_{split}_cwe"
        rows.append([sname] + [ms([r.get(k) for r in R[cfg].values()]) for k, _ in COLS])
    table(os.path.join(a.out, "tab_rq5.tex"),
          "RQ5: CodeT5+ 770M under three evaluation protocols",
          "tab:rq5", ["Protocol"] + [c for _, c in COLS], rows, "l" + "r" * len(COLS))
    for split, key in (("random", "Rand"), ("repo_disjoint", "Repo"), ("temporal", "Temp")):
        for k, mk in (("ROUGE-L", "RougeL"), ("CWE_acc", "CweAcc"), ("CWE_macroF1", "CweFone"), ("BERTScore-F1", "Bert"),
                      ("ROUGE-L_sum", "SumRougeL"), ("BERTScore-F1_sum", "SumBert")):
            v = mean(R, f'codet5p-770m_{split}_cwe', k)
            macros[f"best{key}{mk}"] = "??" if v is None else f"{v:.1f}"

    # RQ3: ablations (whatever seeds exist)
    abl = [("codet5p-770m_repo_disjoint_cwe", "Default: CWE + summary, 512 tokens"),
           ("codet5p-770m_repo_disjoint_cwe_len256", "Input budget 256 tokens"),
           ("codet5p-770m_repo_disjoint_cwe_len1024", "Input budget 1024 tokens"),
           ("codet5p-770m_repo_disjoint_summaryonly", "Target: summary only (no CWE)"),
           ("codet5p-770m_repo_disjoint_cwe_neg", "+ patched functions as negatives")]
    rows = []
    for cfg, disp in abl:
        if cfg not in R:
            continue
        seeds = sorted(R[cfg])
        det = [r["detection"] for r in R[cfg].values() if "detection" in r]
        note = ""
        if det:
            note = f"Det.\\ F1 {st.mean(d['F1'] for d in det):.1f}"
            aucs = [d["ROC_AUC"] for d in det if "ROC_AUC" in d]
            if aucs:
                note += f", AUC {st.mean(aucs):.1f}"
        rows.append([disp, str(len(seeds))] + [ms([r.get(k) for r in R[cfg].values()])
                                               for k in ("ROUGE-L", "ROUGE-L_sum", "BERTScore-F1_sum", "CWE_acc")] + [note])
    table(os.path.join(a.out, "tab_rq3.tex"),
          "RQ3: ablations of CodeT5+ 770M on the repository-disjoint split", "tab:rq3",
          ["Variant", "$n$", "ROUGE-L$_\\text{full}$", "ROUGE-L$_\\text{sum}$", "BERTSc.$_\\text{sum}$", "CWE Acc.",
           "Detection"], rows, "lrrrrrl")

    # Pairwise tests (from aggregate.py)
    pj = os.path.join(a.agg, "summary.json")
    if os.path.exists(pj):
        disp = {m: d for m, d, _ in MODELS}
        rows = []
        kept = []
        for r in json.load(open(pj))["pairwise"]:
            if r["split"] not in ("repo_disjoint", "temporal"):
                continue
            main_cfgs = {f"{m}_{r['split']}_cwe" for m, _, _ in MODELS}  # main grid only, no ablation variants
            if r["A"] not in main_cfgs or r["B"] not in main_cfgs:
                continue
            kept.append(r)
        # Holm over the main-grid comparisons only (aggregate.py corrects over every config in the split)
        fam = defaultdict(list)
        for r in kept:
            fam[(r["split"], r["metric"])].append(r)
        for rs in fam.values():
            order = sorted(rs, key=lambda r: float(r["p"]))
            run = 0.0
            for i, r in enumerate(order):
                run = max(run, min(1.0, (len(rs) - i) * float(r["p"])))
                r["p_holm_main"] = run
        for r in kept:
            ma, mb = r["A"].split("_")[0], r["B"].split("_")[0]
            p = r["p_holm_main"]
            rows.append(["Repo-disj." if r["split"] == "repo_disjoint" else "Temporal",
                         "ROUGE-L" if r["metric"] == "ROUGE-L" else "CWE hit", f"{disp[ma]} vs {disp[mb]}",
                         "$<$0.001" if p < 0.001 else f"{p:.3f}", f"{r['A12']:.2f}"])
        table(os.path.join(a.out, "tab_pairwise.tex"),
              "Pairwise comparison of the models (paired Wilcoxon tests, Holm-corrected)",
              "tab:pairwise", ["Split", "Metric", "Comparison", "$p_\\text{Holm}$", "$\\hat{A}_{12}$"], rows, "lllrr")

    # Splits
    sp = open(a.splits).read()
    rows = []
    for split, sname in (("repo_disjoint", "Repo-disjoint"), ("temporal", "Temporal"), ("random", "Random (RQ5 only)")):
        block = sp.split(f"== {split}")[1]
        for part in ("train", "valid", "test"):
            d = eval(re.search(rf"\s{part}\s+(\{{.*\}})", block)[1].replace("None", "None"))
            rows.append([sname if part == "train" else "", part, f"{d['functions']:,}", f"{d['advisories']:,}",
                         f"{d['repos']:,}", "--" if d["pct_repo_seen_in_train"] is None else f"{d['pct_repo_seen_in_train']:.1f}",
                         "--" if d["pct_summary_seen_in_train"] is None else f"{d['pct_summary_seen_in_train']:.1f}"])
        rows.append("MID")
    table(os.path.join(a.out, "tab_splits.tex"),
          "Dataset splits and their overlap with the training set", "tab:splits",
          ["Split", "Part", "Functions", "Advisories", "Repos", "Repo seen (\\%)", "Summary seen (\\%)"],
          rows[:-1], "llrrrrr")

    with open(os.path.join(a.out, "numbers.tex"), "w") as f:
        for k, v in sorted(macros.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("tables ->", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="predictions")
    ap.add_argument("--agg", default="results/rq2")
    ap.add_argument("--splits", default="results/splits_summary.txt")
    ap.add_argument("--out", default="paper/tables")
    main(ap.parse_args())
