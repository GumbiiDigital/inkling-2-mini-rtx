#!/usr/bin/env python3
"""Compare two or more SWE-bench Pro V2 Harbor job directories side-by-side (pass rate, per-repo, paired diff, wall time)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_job(job_dir: Path) -> dict[str, dict]:
    out = {}
    for trial_dir in sorted(job_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        res_f = trial_dir / "result.json"
        if not res_f.exists():
            continue
        try:
            j = json.loads(res_f.read_text())
        except Exception:
            continue
        tid = j.get("task_name") or trial_dir.name.rsplit("__", 1)[0]
        verifier = j.get("verifier_result") or {}
        rewards = verifier.get("rewards") or {}
        reward = float(rewards.get("reward", 0.0)) if isinstance(rewards, dict) else 0.0
        agent_res = {}
        ar_f = trial_dir / "agent" / "result.json"
        if ar_f.exists():
            try:
                agent_res = json.loads(ar_f.read_text())
            except Exception:
                pass
        patch_f = trial_dir / "agent" / "model.patch"
        patch_bytes = patch_f.stat().st_size if patch_f.exists() else 0
        exc = j.get("exception_info")
        out[tid] = {
            "passed": reward >= 1.0,
            "reward": reward,
            "exception": bool(exc),
            "n_calls": agent_res.get("n_calls"),
            "exit_status": agent_res.get("exit_status"),
            "patch_bytes": patch_bytes,
        }
    return out


def repo_of(tid: str) -> str:
    return tid.removeprefix("instance_").split("-")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", action="append", required=True, help="label=path/to/jobs/<job_name>")
    args = ap.parse_args()

    runs = {}
    for spec in args.job:
        label, path = spec.split("=", 1)
        runs[label] = load_job(Path(path))

    labels = list(runs.keys())
    all_tids = sorted({t for r in runs.values() for t in r})
    common_tids = sorted(set.intersection(*(set(r.keys()) for r in runs.values()))) if runs else []

    print(f"Tasks union={len(all_tids)}, paired_common={len(common_tids)}\n")
    hdr = f"{'Metric':26}" + "".join(f"{l:>20}" for l in labels)
    print(hdr)
    print("-" * len(hdr))
    for metric, fn in [
        ("Resolved (all)", lambda r: f"{sum(v['passed'] for v in r.values())}/{len(r)} ({100*sum(v['passed'] for v in r.values())/max(1,len(r)):.1f}%)"),
        ("Resolved (paired)", lambda r: f"{sum(r[t]['passed'] for t in common_tids)}/{len(common_tids)} ({100*sum(r[t]['passed'] for t in common_tids)/max(1,len(common_tids)):.1f}%)"),
        ("Exceptions", lambda r: str(sum(v["exception"] for v in r.values()))),
        ("Non-empty patches", lambda r: f"{sum(v['patch_bytes']>0 for v in r.values())}/{len(r)}"),
        ("Avg agent turns", lambda r: f"{sum((v['n_calls'] or 0) for v in r.values())/max(1,len(r)):.1f}"),
    ]:
        print(f"{metric:26}" + "".join(f"{fn(runs[l]):>20}" for l in labels))

    print("\n=== Per-Repo Breakdown (paired) ===")
    by_repo = defaultdict(list)
    for t in common_tids:
        by_repo[repo_of(t)].append(t)
    print(f"{'Repo':30}" + "".join(f"{l:>20}" for l in labels))
    print("-" * (30 + 20 * len(labels)))
    for repo in sorted(by_repo):
        tids = by_repo[repo]
        print(f"{repo:30}" + "".join(f"{sum(runs[l][t]['passed'] for t in tids):>16}/{len(tids):<3}" for l in labels))

    if len(labels) == 2 and common_tids:
        a, b = labels
        a_only = [t for t in common_tids if runs[a][t]["passed"] and not runs[b][t]["passed"]]
        b_only = [t for t in common_tids if runs[b][t]["passed"] and not runs[a][t]["passed"]]
        print(f"\n=== Paired Diff ({a} vs {b}) ===")
        print(f"  {a} only ({len(a_only)}): {a_only}")
        print(f"  {b} only ({len(b_only)}): {b_only}")


if __name__ == "__main__":
    main()
