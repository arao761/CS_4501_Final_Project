"""Collect labelled traces: run a task, capture it, save the scrubbed trace.

    python -m agentfp.collect --condition direct --runs 20
    python -m agentfp.collect --condition tor --runs 8 --workers 2

Runs are scheduled round-robin over tasks in a shuffled order, so every task is
spread across the whole collection window instead of being recorded in one
block. That keeps slow changes in the network (time of day, a congested hour)
from lining up with the labels.
"""

from __future__ import annotations

import argparse
import random
import signal
import time
from datetime import datetime, timezone
from multiprocessing import Process
from pathlib import Path

from .agent import ScriptedPolicy, run_task
from .capture import PacketCapture
from .relay import PortRange, RelayThread
from .tasks import BY_NAME, TASKS, Task
from .tor import TorProcess
from .trace import append_manifest, init_manifest, read_manifest

BASE_SOCKS_PORT = 11080
BASE_SOURCE_PORT = 40000
PORTS_PER_WORKER = 1500  # six workers stay below the OS ephemeral range (49152+)
CONDITIONS = ("direct", "tor")


def build_schedule(tasks: list[Task], runs: int, seed: int) -> list[tuple[Task, int]]:
    """`runs` passes over the task list, each pass in a fresh random order."""
    rng = random.Random(seed)
    schedule = []
    for run in range(runs):
        order = list(tasks)
        rng.shuffle(order)
        schedule.extend((task, run) for task in order)
    return schedule


def make_policy(policy_name: str, task: Task, rng: random.Random):
    param, goal, steps = task.instantiate(rng)
    if policy_name == "scripted":
        return param, ScriptedPolicy(steps)
    from .llm_policy import LLMPolicy  # imported late: needs an API key
    return param, LLMPolicy(goal, task.start_url)


def capture_run(task: Task, policy_name: str, proxy: str, ports: PortRange, rng: random.Random):
    """One captured run. Returns (param, result, trace)."""
    param, policy = make_policy(policy_name, task, rng)
    with PacketCapture(ports) as cap:
        result = run_task(task, policy, proxy)
    return param, result, cap.trace


def worker(index: int, condition: str, policy_name: str, schedule: list[tuple[str, int]],
           out: Path, seed: int) -> None:
    low = BASE_SOURCE_PORT + index * PORTS_PER_WORKER
    ports = PortRange(low, low + PORTS_PER_WORKER - 1)
    rng = random.Random(f"{seed}-{condition}-{index}-{time.time()}")
    tag = f"[{condition} w{index}]"

    with RelayThread(BASE_SOCKS_PORT + index, ports) as relay:
        tor = TorProcess(index, upstream_socks_port=relay.relay.listen_port) if condition == "tor" else None
        if tor:
            tor.start()
        try:
            for n, (task_name, run) in enumerate(schedule, 1):
                task = BY_NAME[task_name]
                if tor:
                    tor.new_circuit()
                proxy = tor.url if tor else relay.url
                started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                param, result, trace = capture_run(task, policy_name, proxy, ports, rng)

                status = "ok" if result.ok else f"FAILED ({result.error})"
                print(f"{tag} {n}/{len(schedule)} {task.name}: {status}, "
                      f"{len(trace)} packets, {result.duration_s:.1f}s", flush=True)
                if not result.ok:
                    continue  # a failed run is not a sample of the task

                trace_id = f"{condition}-{task.name}-{run:03d}-w{index}-{int(time.time())}"
                rel_path = Path("traces") / condition / task.name / f"{trace_id}.npz"
                trace.save(out / rel_path)
                append_manifest(out, {
                    "trace_id": trace_id, "condition": condition, "category": task.category,
                    "site": task.site, "task": task.name, "policy": policy_name, "param": param,
                    "steps": result.steps, "duration_s": f"{result.duration_s:.2f}",
                    "packets": len(trace), "started_at": started_at, "path": str(rel_path),
                })
        finally:
            if tor:
                tor.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--condition", choices=CONDITIONS, default="direct")
    parser.add_argument("--policy", choices=("scripted", "llm"), default="scripted")
    parser.add_argument("--runs", type=int, default=20, help="target traces per task")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--first-worker", type=int, default=0,
                        help="index of the first worker; set it when two collections run "
                             "at once so their port ranges do not overlap")
    parser.add_argument("--tasks", nargs="*", help="task names (default: all)")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=4501)
    args = parser.parse_args()

    tasks = [BY_NAME[name] for name in args.tasks] if args.tasks else list(TASKS)
    init_manifest(args.out)

    # Top up to the target instead of starting over, so an interrupted
    # collection can simply be run again.
    have: dict[str, int] = {}
    for row in read_manifest(args.out):
        if row["condition"] == args.condition and row["policy"] == args.policy:
            have[row["task"]] = have.get(row["task"], 0) + 1
    schedule = [(task.name, run) for task, run in build_schedule(tasks, args.runs, args.seed)
                if run >= have.get(task.name, 0)]
    if not schedule:
        print("nothing to do: every task already has enough traces")
        return
    print(f"{len(schedule)} runs to go, {args.workers} worker(s), condition={args.condition}")

    # Each worker has its own relay and port range, so their captures do not mix.
    procs = [
        Process(target=worker, args=(args.first_worker + i, args.condition, args.policy,
                                     schedule[i::args.workers], args.out, args.seed))
        for i in range(args.workers)
    ]
    def stop_workers(signum, frame):
        # Workers are separate processes and would otherwise outlive a killed
        # parent, still holding their relay ports.
        for p in procs:
            p.terminate()
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop_workers)
    signal.signal(signal.SIGINT, stop_workers)
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
