"""Experiment 3: can the observer tell an agent session from a human one?

    python -m experiments.run_agent_vs_human

Needs human recordings (python -m agentfp.record_human). To keep the site from
giving the answer away, agent traces are restricted to the tasks that have
human recordings, and both groups are balanced per task.
"""

import random
from collections import defaultdict

import numpy as np

from agentfp.attacks import evaluate, random_forest, stratified_splits
from agentfp.trace import load_dataset

from .common import DATA, save_json

MIN_PER_GROUP = 20


def main() -> None:
    by_task = defaultdict(lambda: {"human": [], "scripted": []})
    for policy in ("human", "scripted"):
        for trace in load_dataset(DATA, "direct", policy=policy):
            by_task[trace.meta["task"]][policy].append(trace)

    rng = random.Random(0)
    traces, y = [], []
    for groups in by_task.values():
        n = min(len(groups["human"]), len(groups["scripted"]))
        for policy in ("human", "scripted"):
            traces += rng.sample(groups[policy], n)
            y += [policy] * n

    humans = y.count("human")
    if humans < MIN_PER_GROUP:
        raise SystemExit(f"only {humans} human traces; record at least {MIN_PER_GROUP} "
                         "with `python -m agentfp.record_human --task <name>` first")

    y = np.array(y)
    result = evaluate(random_forest(), traces, y, stratified_splits(y))
    print(f"agent vs human, {humans} traces each: {result.accuracy:.3f} ± {result.accuracy_std:.3f}")
    save_json("agent_vs_human.json", result.summary())


if __name__ == "__main__":
    main()
