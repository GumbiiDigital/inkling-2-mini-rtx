#!/usr/bin/env python3
"""Verify a complete SWE-bench Pro patch replay against its source job."""

import argparse
import json
from pathlib import Path


def record(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def trials(job, expected):
    found = {}
    # A preemption can leave an abandoned trial directory beside its retry.
    # Only a recorded result counts; the manifest detects any unfinished task.
    for path in sorted(job.glob("*/result.json")):
        folder = path.parent
        result = record(path)
        task_name = result.get("task_name")
        if not isinstance(task_name, str) or not task_name:
            raise ValueError(f"{folder}: missing task name")
        task = task_name.rsplit("/", 1)[-1]
        if task in found:
            raise ValueError(f"{job}: duplicate trial for {task}")
        if result.get("exception_info") is not None:
            raise ValueError(f"{folder}: trial recorded an exception")
        verifier = result.get("verifier_result")
        rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
        reward = rewards.get("reward") if isinstance(rewards, dict) else None
        if type(reward) not in (float, int) or reward not in (0, 1):
            raise ValueError(f"{folder}: expected a binary verifier reward")
        found[task] = folder, result, int(reward)
    missing, extra = expected - found.keys(), found.keys() - expected
    if missing or extra:
        raise ValueError(f"{job}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    return found


def verify(ids, source_job, replay_job):
    task_ids = ids.read_text().split()
    expected = set(task_ids)
    if not expected or len(expected) != len(task_ids):
        raise ValueError(f"{ids}: expected distinct task IDs")
    source = trials(source_job, expected)
    replay = trials(replay_job, expected)
    for task in task_ids:
        src_dir, src, _ = source[task]
        dst_dir, dst, grade = replay[task]
        if not src.get("task_checksum") or src["task_checksum"] != dst.get("task_checksum"):
            raise ValueError(f"{task}: source and replay need matching task checksums")
        agent = dst.get("agent_info")
        if not isinstance(agent, dict) or agent.get("name") != "patch-replay-agent":
            raise ValueError(f"{dst_dir}: expected PatchReplayAgent")
        patch = src_dir / "agent" / "model.patch"
        evidence = record(dst_dir / "agent" / "replay.json")
        if evidence.get("task") != task or "patch" not in evidence:
            raise ValueError(f"{dst_dir}: missing or mismatched replay evidence")
        if patch.stat().st_size == 0:
            if evidence["patch"] is not None or grade != 0:
                raise ValueError(f"{dst_dir}: inconsistent empty patch replay")
            continue
        # Match the source trial even when a saved job has moved to another machine.
        recorded = evidence["patch"]
        if not isinstance(recorded, str) or Path(recorded).parts[-3:] != patch.parts[-3:]:
            raise ValueError(f"{dst_dir}: replay refers to a different source patch")
        if type(evidence.get("apply_rc")) is not int or evidence["apply_rc"] != 0:
            raise ValueError(f"{dst_dir}: patch application did not succeed")
    return sum(row[2] for row in source.values()), sum(row[2] for row in replay.values()), len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, default=Path(__file__).with_name("pilot10_ids.txt"))
    parser.add_argument("source_job", type=Path)
    parser.add_argument("replay_job", type=Path)
    args = parser.parse_args()
    try:
        direct, regraded, count = verify(args.ids, args.source_job, args.replay_job)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Could not verify regrade: {exc}\n")
    print(f"{count} paired tasks. First pass {direct}/{count}. Fresh replay {regraded}/{count}.")


if __name__ == "__main__":
    main()
