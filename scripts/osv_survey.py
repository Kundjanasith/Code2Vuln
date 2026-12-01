"""Survey OSV PyPI advisories: how many can be grounded to a GitHub fix commit?

Writes advisories.jsonl: one row per deduplicated advisory with its fix commits,
CWE ids, dates, summary and details. This is the input of build_dataset.py.
"""
import glob
import json
import re
import sys
from collections import Counter

src_dir, out_path = sys.argv[1], sys.argv[2]
COMMIT_RE = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+)/commit/([0-9a-f]{7,40})", re.I)

recs = {}
for fp in glob.glob(f"{src_dir}/*.json"):
    with open(fp, encoding="utf-8") as f:
        r = json.load(f)
    if r["id"].startswith("MAL-") or r.get("withdrawn"):
        continue
    recs[r["id"]] = r

# Deduplicate aliases: prefer the GHSA record (has CWE + curated summary), merge commits.
seen, rows = set(), []
for rid in sorted(recs, key=lambda x: (not x.startswith("GHSA"), x)):
    if rid in seen:
        continue
    r = recs[rid]
    cluster = {rid} | {a for a in r.get("aliases", []) if a in recs}
    seen |= cluster
    commits, pkgs, cwes = set(), set(), set()
    for cid in cluster:
        c = recs[cid]
        cwes |= set(c.get("database_specific", {}).get("cwe_ids", []))
        for ref in c.get("references", []):
            m = COMMIT_RE.match(ref.get("url", ""))
            if m:
                commits.add((m[1].lower(), m[2].lower().removesuffix(".git"), m[3].lower()))
        for aff in c.get("affected", []):
            pkgs.add(aff.get("package", {}).get("name", ""))
            for rng in aff.get("ranges", []):
                if rng.get("type") != "GIT":
                    continue
                m = re.match(r"https?://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", rng.get("repo", ""))
                if m:
                    for ev in rng.get("events", []):
                        if "fixed" in ev and re.fullmatch(r"[0-9a-f]{40}", ev["fixed"]):
                            commits.add((m[1].lower(), m[2].lower(), ev["fixed"]))
    rows.append({
        "id": rid,
        "aliases": sorted(cluster - {rid}),
        "packages": sorted(p for p in pkgs if p),
        "published": r.get("published"),
        "summary": r.get("summary", ""),
        "details": r.get("details", ""),
        "cwe_ids": sorted(cwes),
        "severity": r.get("database_specific", {}).get("severity"),
        "fix_commits": [{"owner": o, "repo": n, "sha": s} for o, n, s in sorted(commits)],
    })

with open(out_path, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

n = len(rows)
fix = [r for r in rows if r["fix_commits"]]
print(f"non-malicious, non-withdrawn records : {len(recs):,}")
print(f"deduplicated advisories              : {n:,}")
print(f"  with >=1 GitHub fix commit         : {len(fix):,} ({len(fix)/n:.1%})")
print(f"  with fix commit AND CWE            : {sum(bool(r['cwe_ids']) for r in fix):,}")
print(f"  with fix commit AND summary        : {sum(bool(r['summary']) for r in fix):,}")
print(f"  distinct packages (with fix)       : {len({p for r in fix for p in r['packages']}):,}")
print(f"  distinct repos (with fix)          : {len({(c['owner'], c['repo']) for r in fix for c in r['fix_commits']}):,}")
years = Counter((r["published"] or "")[:4] for r in fix)
print("  published per year (with fix)      :", dict(sorted(years.items())))
print("  top CWEs (with fix):", Counter(c for r in fix for c in r["cwe_ids"]).most_common(15))
