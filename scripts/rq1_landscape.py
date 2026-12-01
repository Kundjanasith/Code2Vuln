"""RQ1 landscape: how vulnerabilities and fixes are distributed across PyPI (packages, CWEs, time),
and the construction funnel of the patch-grounded dataset. Standard library only.

Usage: python rq1_landscape.py data/ results/rq1/
  reads  data/advisories.jsonl, data/commit_log.jsonl, data/functions.jsonl, data/splits/repo_disjoint/*.jsonl
  writes results/rq1/landscape.txt, landscape.json, per_year.csv, top_cwes.csv
"""
import csv
import json
import os
import sys
from collections import Counter

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(os.path.join(src, p))]
adv = rd("advisories.jsonl")
commits = rd("commit_log.jsonl")
funcs = rd("functions.jsonl")
final = [r for s in ("train", "valid", "test") for r in rd(f"splits/repo_disjoint/{s}.jsonl")]
with_fix = [a for a in adv if a["fix_commits"]]
year = lambda r: r["published"][:4]


def pct(k, n):
    return round(100 * k / n, 1) if n else None


def gini(xs):
    xs = sorted(xs)
    n, s = len(xs), sum(xs)
    return round(sum((2 * i - n + 1) * x for i, x in enumerate(xs)) / (n * s), 3) if n and s else None


def ptile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


out = {}
# 1. Funnel
cstat = Counter(c["status"].split(":")[0] for c in commits)  # group fetch_failed:<git message>
out["funnel"] = {
    "advisories_deduplicated": len(adv),
    "with_github_fix_commit": len(with_fix),
    "fix_commits_processed": len(commits),
    "fix_commit_status": dict(cstat.most_common()),
    "function_rows": len(funcs),
    "function_rows_by_tier": dict(Counter(f["label_tier"] for f in funcs).most_common()),
    "advisories_with_function_rows": len({f["advisory_id"] for f in funcs}),
    "final_functions_strict_standard_dedup": len(final),
    "final_advisories": len({r["advisory_id"] for r in final}),
    "final_repos": len({r["repo"] for r in final}),
}

# 2. Time
years = sorted({year(a) for a in adv})
fin_adv = {r["advisory_id"]: r for r in final}
ya, yf, yd = Counter(map(year, adv)), Counter(map(year, with_fix)), Counter(map(year, fin_adv.values()))
out["per_year"] = {y: {"advisories": ya[y], "with_fix": yf[y], "pct_with_fix": pct(yf[y], ya[y]),
                       "in_final_dataset": yd[y]} for y in years}
with open(os.path.join(dst, "per_year.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["year", "advisories", "with_fix", "pct_with_fix", "in_final_dataset"])
    for y in years:
        d = out["per_year"][y]
        w.writerow([y, d["advisories"], d["with_fix"], d["pct_with_fix"], d["in_final_dataset"]])

# 3. Severity
sev = lambda rs: {k or "none": pct(v, len(rs)) for k, v in Counter(r["severity"] for r in rs).most_common()}
out["severity_pct"] = {"all_advisories": sev(adv), "with_fix": sev(with_fix), "final_dataset_advisories": sev(list(fin_adv.values()))}

# 4. CWE
cwe_all = Counter(c for a in with_fix for c in a["cwe_ids"])
cwe_fin = Counter(c for r in final for c in r["cwe_ids"])
n_cwe_adv = sum(bool(a["cwe_ids"]) for a in with_fix)
top10 = [c for c, _ in cwe_all.most_common(10)]
out["cwe"] = {
    "distinct_cwes_with_fix": len(cwe_all), "distinct_cwes_final": len(cwe_fin),
    "pct_with_fix_having_cwe": pct(n_cwe_adv, len(with_fix)),
    "pct_with_fix_covered_by_top10": pct(sum(any(c in top10 for c in a["cwe_ids"]) for a in with_fix), len(with_fix)),
    "pct_final_functions_multi_cwe": pct(sum(len(r["cwe_ids"]) > 1 for r in final), len(final)),
    "singleton_cwes_final": sum(v == 1 for v in cwe_fin.values()),
}
periods = {"<=2020": lambda y: y <= "2020", "2021-2023": lambda y: "2021" <= y <= "2023",
           "2024-2025": lambda y: "2024" <= y <= "2025", "2026": lambda y: y == "2026"}
out["top5_cwe_by_period"] = {}
for name, f in periods.items():
    rs = [a for a in with_fix if f(year(a))]
    out["top5_cwe_by_period"][name] = [(c, pct(v, len(rs))) for c, v in
                                       Counter(c for a in rs for c in a["cwe_ids"]).most_common(5)]
with open(os.path.join(dst, "top_cwes.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cwe", "advisories_with_fix", "pct_advisories_with_fix", "final_functions", "pct_final_functions"])
    for c, v in cwe_all.most_common(25):
        w.writerow([c, v, pct(v, len(with_fix)), cwe_fin[c], pct(cwe_fin[c], len(final))])

# 5. Concentration. Counted per source repository (one count per advisory), because one advisory often
#    lists several PyPI distributions of the same code (tensorflow, tensorflow-cpu, tensorflow-gpu).
pk = Counter(p for a in with_fix for p in a["packages"])
rp = Counter(f'{fc["owner"]}/{fc["repo"]}'.lower() for a in with_fix
             for fc in {(c["owner"], c["repo"]): c for c in a["fix_commits"]}.values())
n_rp = sum(rp.values())
out["concentration"] = {
    "distinct_packages_with_fix": len(pk),
    "distinct_repos_with_fix": len(rp),
    "top10_repos": rp.most_common(10),
    "pct_advisories_in_top10_repos": pct(sum(v for _, v in rp.most_common(10)), n_rp),
    "pct_advisories_in_top1pct_repos": pct(sum(v for _, v in rp.most_common(max(1, len(rp) // 100))), n_rp),
    "pct_repos_with_one_advisory": pct(sum(v == 1 for v in rp.values()), len(rp)),
    "gini_advisories_per_repo": gini(list(rp.values())),
    "pct_advisories_listing_multiple_packages": pct(sum(len(a["packages"]) > 1 for a in with_fix), len(with_fix)),
}

# 6. Granularity of the final dataset
fpa = Counter(r["advisory_id"] for r in final)
lines = [r["n_lines"] for r in final]
out["granularity_final"] = {
    "functions_per_advisory_p50_p90_max": [ptile(list(fpa.values()), 50), ptile(list(fpa.values()), 90), max(fpa.values())],
    "pct_advisories_single_function": pct(sum(v == 1 for v in fpa.values()), len(fpa)),
    "function_lines_p25_p50_p75_p90_p99": [ptile(lines, p) for p in (25, 50, 75, 90, 99)],
    "tier": dict(Counter(r["label_tier"] for r in final)),
}

json.dump(out, open(os.path.join(dst, "landscape.json"), "w"), indent=2)
with open(os.path.join(dst, "landscape.txt"), "w") as f:
    for sec, v in out.items():
        f.write(f"== {sec}\n")
        for k, x in (v.items() if isinstance(v, dict) else [("", v)]):
            f.write(f"  {k:40s} {x}\n")
print(open(os.path.join(dst, "landscape.txt")).read())
