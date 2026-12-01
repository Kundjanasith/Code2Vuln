"""Build a patch-grounded, function-level Python vulnerability dataset from OSV.

For every advisory with a GitHub fix commit:
  1. shallow-fetch the fix commit and its parent (depth 2, no full clone);
  2. take every non-test .py file the fix modifies;
  3. parse pre-fix and post-fix files with `ast`, and keep each function whose
     pre-fix span overlaps a changed (or insertion-point) line;
  4. emit (vulnerable_code = pre-fix function, patched_code = post-fix function).

Usage:
  python build_dataset.py advisories.jsonl out_dir [--limit N] [--workers 8]
Output: out_dir/functions.jsonl, out_dir/commit_log.jsonl, out_dir/cache/<sha>.json
"""
import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
GIT_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}


def git(cwd, *args, timeout=300):
    return subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, capture_output=True,
                          text=True, errors="replace", timeout=timeout)


def functions(src):
    """qualname -> (start, end, source) for every (async) function, methods qualified by class."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    lines, out = src.splitlines(), {}

    def visit(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}{ch.name}"
                if not isinstance(ch, ast.ClassDef):
                    start = min([d.lineno for d in ch.decorator_list] + [ch.lineno])
                    out[q] = (start, ch.end_lineno, "\n".join(lines[start - 1:ch.end_lineno]))
                visit(ch, q + ".")
    visit(tree, "")
    return out


def changed_old_lines(diff_text):
    """Lines of the OLD file that were modified/deleted, plus insertion points for pure additions."""
    touched = set()
    for line in diff_text.splitlines():
        m = HUNK_RE.match(line)
        if m:
            start, count = int(m[1]), int(m[2] if m[2] is not None else 1)
            touched |= set(range(start, start + count)) if count else {start, start + 1}
    return touched


def process_commit(owner, repo, sha, cache_dir):
    cache = os.path.join(cache_dir, f"{owner}__{repo}__{sha}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    res = {"owner": owner, "repo": repo, "sha": sha, "status": "ok", "functions": []}
    tmp = tempfile.mkdtemp(prefix="c2v_")
    try:
        git(tmp, "init", "-q")
        git(tmp, "remote", "add", "origin", f"https://github.com/{owner}/{repo}.git")
        r = git(tmp, "fetch", "-q", "--depth", "2", "--no-tags", "origin", sha)
        if r.returncode != 0:
            res["status"] = "fetch_failed:" + r.stderr.strip()[-200:]
            return res
        full = git(tmp, "rev-parse", "FETCH_HEAD").stdout.strip()
        if git(tmp, "rev-parse", "-q", "--verify", f"{full}^1").returncode != 0:
            res["status"] = "no_parent"
            return res
        names = git(tmp, "diff", "--name-only", "--diff-filter=M", f"{full}^1", full).stdout.split()
        py = [p for p in names if p.endswith(".py") and not TEST_RE.search(p)]
        res["n_files_changed"], res["n_py_nontest"] = len(names), len(py)
        if not py:
            res["status"] = "no_python_change"
            return res
        for path in py:
            pre = git(tmp, "show", f"{full}^1:{path}").stdout
            post = git(tmp, "show", f"{full}:{path}").stdout
            f_pre, f_post = functions(pre), functions(post)
            if f_pre is None or f_post is None:
                continue
            touched = changed_old_lines(git(tmp, "diff", "-U0", f"{full}^1", full, "--", path).stdout)
            for q, (s, e, code) in f_pre.items():
                if not touched & set(range(s, e + 1)):
                    continue
                # skip outer functions when a nested function carries the change
                if any(o != q and o.startswith(q + ".") and touched & set(range(os_, oe + 1))
                       for o, (os_, oe, _) in f_pre.items()):
                    continue
                patched = f_post.get(q, (None, None, None))[2]
                if patched is not None and patched == code:
                    continue
                res["functions"].append({"file": path, "qualname": q, "vulnerable_code": code,
                                         "patched_code": patched, "n_lines": e - s + 1})
        if not res["functions"]:
            res["status"] = "no_function_level_change"
        return res
    except subprocess.TimeoutExpired:
        res["status"] = "timeout"
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if res["status"] == "ok" or not res["status"].startswith(("timeout",)):
            with open(cache, "w") as f:
                json.dump(res, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("advisories")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "cache"), exist_ok=True)

    with open(a.advisories) as f:
        advs = [json.loads(l) for l in f]
    advs = [x for x in advs if x["fix_commits"]]
    if a.limit:
        advs = advs[: a.limit]
    jobs = {(c["owner"], c["repo"], c["sha"]) for x in advs for c in x["fix_commits"]}
    print(f"advisories: {len(advs):,}  unique fix commits: {len(jobs):,}", flush=True)

    results = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process_commit, *j, os.path.join(a.out_dir, "cache")): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            results[futs[fu]] = fu.result()
            if i % 50 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} commits", flush=True)

    n_rows = 0
    with open(os.path.join(a.out_dir, "functions.jsonl"), "w") as fo, \
         open(os.path.join(a.out_dir, "commit_log.jsonl"), "w") as fl:
        for r in results.values():
            fl.write(json.dumps({k: v for k, v in r.items() if k != "functions"}) + "\n")
        for x in advs:
            # PrimeVul-style label quality: how many functions does this advisory's fix touch?
            n_adv = sum(len(results[(c["owner"], c["repo"], c["sha"])]["functions"]) for c in x["fix_commits"])
            tier = "strict" if n_adv == 1 else "standard" if n_adv <= 5 else "noisy"
            for c in x["fix_commits"]:
                r = results[(c["owner"], c["repo"], c["sha"])]
                for fn in r["functions"]:
                    fn = {**fn, "n_funcs_in_advisory": n_adv, "label_tier": tier}
                    fo.write(json.dumps({
                        "advisory_id": x["id"], "aliases": x["aliases"], "packages": x["packages"],
                        "published": x["published"], "cwe_ids": x["cwe_ids"], "severity": x["severity"],
                        "summary": x["summary"], "details": x["details"],
                        "repo": f'{c["owner"]}/{c["repo"]}', "fix_commit": c["sha"], **fn}) + "\n")
                    n_rows += 1
    from collections import Counter
    st = Counter(r["status"].split(":")[0] for r in results.values())
    adv_ok = sum(any(results[(c["owner"], c["repo"], c["sha"])]["functions"] for c in x["fix_commits"]) for x in advs)
    print(f"commit status: {dict(st)}")
    print(f"advisories with >=1 function pair: {adv_ok:,}/{len(advs):,}   function rows: {n_rows:,}")


if __name__ == "__main__":
    main()
