"""Paper figures (PDF) for RQ1 and RQ2.

Usage: python scripts/make_figures.py --data data --runs predictions --out paper/figures
  fig_per_year.pdf      advisories per year, with / without a GitHub fix commit (RQ1)
  fig_cwe_period.pdf    share of advisories per CWE and period (RQ1; same periods as rq1_landscape.py)
  fig_learning.pdf      validation loss per epoch (RQ2 training dynamics; mean over seeds)
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (dataviz reference, light mode); low-contrast slots get direct labels.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})
CWE_NAME = {
    "CWE-20": "Input validation", "CWE-79": "XSS", "CWE-119": "Buffer bounds", "CWE-125": "Out-of-bounds read",
    "CWE-601": "Open redirect", "CWE-200": "Info. exposure", "CWE-22": "Path traversal",
    "CWE-502": "Deserialisation", "CWE-94": "Code injection", "CWE-770": "Alloc. w/o limits",
    "CWE-400": "Resource consumption", "CWE-918": "SSRF",
}
PERIODS = [("≤2020", lambda y: y <= "2020"), ("2021–23", lambda y: "2021" <= y <= "2023"),
           ("2024–25", lambda y: "2024" <= y <= "2025"), ("2026*", lambda y: y == "2026")]


def per_year(adv, out):
    years = [str(y) for y in range(2017, 2027)]
    fix, nofix = Counter(), Counter()
    for a in adv:
        y = (a["published"] or "")[:4]
        y = max(y, "2017") if y else None  # fold the few pre-2017 advisories into 2017 ("≤2017")
        if y:
            (fix if a["fix_commits"] else nofix)[y] += 1
    f = [fix[y] for y in years]
    n = [nofix[y] for y in years]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    x = range(len(years))
    ax.bar(x, f, width=0.72, color=C[0], label="with GitHub fix commit")
    ax.bar(x, n, width=0.72, bottom=f, color="#b7d3f6", edgecolor="white", linewidth=1, label="without")
    for i in x:
        if f[i] + n[i] > 150:
            ax.text(i, f[i] + n[i] + 25, f"{100 * f[i] / (f[i] + n[i]):.0f}%", ha="center", fontsize=6.5,
                    color=MUTED)
    ax.set_xticks(list(x), ["≤2017"] + years[1:-1] + ["2026*"], rotation=45, ha="right")
    ax.set_ylabel("Advisories")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(a + b for a, b in zip(f, n)) * 1.12)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_per_year.pdf"))
    plt.close(fig)


def cwe_period(adv, out):
    fix = [a for a in adv if a["fix_commits"] and a["published"]]
    shares, top = {}, []
    for name, f in PERIODS:
        rs = [a for a in fix if f(a["published"][:4])]
        cnt = Counter(c for a in rs for c in a["cwe_ids"])
        shares[name] = {c: 100 * v / len(rs) for c, v in cnt.items()}
        top += [c for c, _ in cnt.most_common(5) if c not in top]
    rows = top
    m = [[shares[p].get(c, 0.0) for p, _ in PERIODS] for c in rows]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=12, aspect="auto")
    for i, r in enumerate(m):
        for j, v in enumerate(r):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="white" if v > 7 else INK)
    ax.set_xticks(range(len(PERIODS)), [p for p, _ in PERIODS])
    ax.set_yticks(range(len(rows)), [f"{c} {CWE_NAME.get(c, '')}" for c in rows])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_title("% of advisories with a fix in each period", fontsize=7, color=MUTED, pad=16)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_cwe_period.pdf"))
    plt.close(fig)


def learning(runs, out):
    def curves(pattern):
        per_epoch = defaultdict(list)
        for d in sorted(glob.glob(os.path.join(runs, pattern))):
            for e in json.load(open(os.path.join(d, "log_history.json"))):
                if "eval_loss" in e:
                    per_epoch[round(e["epoch"])].append(e["eval_loss"])
        ep = sorted(per_epoch)
        return ep, [sum(per_epoch[k]) / len(per_epoch[k]) for k in ep]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=False)
    panels = [
        ("(a) Repository-disjoint, by model", [
            ("CodeT5-small", "codet5-small_repo_disjoint_cwe_s?"), ("CodeT5-base", "codet5-base_repo_disjoint_cwe_s?"),
            ("CodeT5+ 220M", "codet5p-220m_repo_disjoint_cwe_s?"), ("CodeT5+ 770M", "codet5p-770m_repo_disjoint_cwe_s?")]),
        ("(b) CodeT5+ 770M, by split", [
            ("Repository-disjoint", "codet5p-770m_repo_disjoint_cwe_s?"), ("Temporal", "codet5p-770m_temporal_cwe_s?"),
            ("Random", "codet5p-770m_random_cwe_s?")]),
    ]
    for ax, (title, series) in zip(axes, panels):
        for k, (lab, pat) in enumerate(series):
            ep, ys = curves(pat)
            if not ep:
                continue
            ax.plot(ep, ys, color=C[k], lw=2, marker="o", ms=4, label=lab)
            b = min(range(len(ys)), key=ys.__getitem__)
            ax.plot(ep[b], ys[b], marker="o", ms=8, mfc="none", mec=INK, mew=1)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0.5, None)
        ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    axes[0].set_ylabel("Validation loss (mean of 3 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_learning.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", default="predictions")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    adv = [json.loads(l) for l in open(os.path.join(a.data, "advisories.jsonl"))]
    per_year(adv, a.out)
    cwe_period(adv, a.out)
    learning(a.runs, a.out)
    print("wrote", sorted(os.listdir(a.out)))
