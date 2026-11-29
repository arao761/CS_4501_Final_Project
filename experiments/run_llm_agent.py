"""Experiment 5: does an LLM-driven agent leak as much as a scripted one?

    python -m experiments.run_llm_agent

Compares three versions of the same tasks:

* scripted   the scripted agent, collected at the same time as the LLM runs
             (policy `scripted_control`), so both sets share network
             conditions and site content
* llm        the local-LLM agent (llama3 through Ollama): real model
             "thinking" pauses and its own choice of steps
* llm+api    the LLM traces with the API traffic a cloud-hosted model would
             add (simulated from the logged model calls, see agentfp.cloud_sim)

Tasks are kept when both agents have at least MIN_PER_TASK successful runs,
and both sets are cut to the same number of traces per task.

Questions:

1. Fingerprinting: how well does the observer identify site and task for each
   agent, when it trains on that agent's traffic?
2. Transfer: does a classifier trained on the scripted agent (the main
   dataset, collected a day earlier) recognise the LLM agent's tasks?
3. Detection: can the observer tell an LLM agent from a scripted one, on tasks
   it has seen and on tasks it has not?
4. Variation: how much do runs of the same task differ?
5. Feature families: what identifies the task for each agent?
6. Defenses: do the defenses from the main study fare differently?
"""

import argparse
import random
from collections import defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold

from agentfp import cloud_sim, defenses
from agentfp.attacks import evaluate, labels, random_forest, stratified_splits
from agentfp.features import feature_matrix, steps
from agentfp.trace import Trace, load_dataset, read_runs

from .common import DATA, save_json
from .run_depth import ablation

MIN_PER_TASK = 8
QUESTIONS = ("site", "task")
DEFENSE_SETTINGS = (("packet padding", defenses.pad_packets, {"bucket": 1500}),
                    ("batching", defenses.batch, {"window": 5.0}),
                    ("tamaraw-style", defenses.tamaraw, {"pad_multiple": 500}),
                    ("constant rate", defenses.constant_rate, {"interval": 0.02}))


def forest(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)


def balanced(groups: dict[str, dict[str, list[Trace]]], seed: int = 0) -> dict[str, list[Trace]]:
    """Same tasks and the same number of traces per task in every set."""
    rng = random.Random(seed)
    out = defaultdict(list)
    for task in sorted(groups):
        sets = groups[task]
        n = min(len(v) for v in sets.values())
        if n < MIN_PER_TASK:
            continue
        for name, traces in sets.items():
            out[name] += rng.sample(traces, n)
    return dict(out)


def with_api(traces: list[Trace]) -> list[Trace]:
    return [cloud_sim.with_api_traffic(t, cloud_sim.load_calls(DATA / t.meta["path"])) for t in traces]


def success_rates() -> dict:
    """Share of LLM runs that reached the goal, from the collector's run log."""
    rows = [r for r in read_runs(DATA) if r["policy"] == "local_llm"]
    if not rows:
        return {}
    out = {"overall": {"runs": len(rows), "ok": sum(r["ok"] == "1" for r in rows)}, "per_task": {}}
    for r in rows:
        entry = out["per_task"].setdefault(r["task"], {"runs": 0, "ok": 0})
        entry["runs"] += 1
        entry["ok"] += r["ok"] == "1"
    return out


def fingerprint(sets: dict[str, list[Trace]], folds: int) -> dict:
    out = {}
    for name, traces in sets.items():
        out[name] = {}
        for q in QUESTIONS:
            y = labels(traces, q)
            r = evaluate(random_forest(), traces, y, stratified_splits(y, folds))
            out[name][q] = {"accuracy": r.accuracy, "std": r.accuracy_std, "chance": r.chance,
                            "per_class": r.per_class()}
        print(f"{name:10s} " + "   ".join(
            f"{q} {out[name][q]['accuracy']:.3f} ± {out[name][q]['std']:.3f}" for q in QUESTIONS))
    return out


def transfer(train: list[Trace], tests: dict[str, list[Trace]]) -> dict:
    X_train, _ = feature_matrix(train)
    out = {}
    for q in QUESTIONS:
        model = forest().fit(X_train, labels(train, q))
        for name, traces in tests.items():
            X, _ = feature_matrix(traces)
            acc = float(accuracy_score(labels(traces, q), model.predict(X)))
            out.setdefault(name, {})[q] = acc
    for name, accs in out.items():
        print(f"train scripted (main set) -> test {name:10s} "
              + "   ".join(f"{q} {accs[q]:.3f}" for q in QUESTIONS))
    return out


def detection(a: list[Trace], b: list[Trace], folds: int) -> dict:
    """Binary: which agent produced the trace. Random folds, then folds that hold out whole tasks."""
    traces = a + b
    y = np.array([0] * len(a) + [1] * len(b))
    X, names = feature_matrix(traces)
    tasks = labels(traces, "task")
    out = {}
    for split_name, splits in (("seen tasks", stratified_splits(y, folds)),
                               ("unseen tasks", list(GroupKFold(folds).split(X, y, tasks)))):
        scores = [accuracy_score(y[test], forest(i).fit(X[train], y[train]).predict(X[test]))
                  for i, (train, test) in enumerate(splits)]
        out[split_name] = {"accuracy": float(np.mean(scores)), "std": float(np.std(scores))}
    imp = forest().fit(X, y).feature_importances_
    out["importance"] = [{"feature": names[i], "importance": float(imp[i])} for i in np.argsort(-imp)[:8]]
    return out


def variation(traces: list[Trace], calls_for) -> dict:
    """Per-task spread of a session's shape, averaged over tasks."""
    by_task = defaultdict(list)
    for t in traces:
        by_task[t.meta["task"]].append(t)

    def cv(values):
        values = np.asarray(values, dtype=float)
        return float(values.std() / values.mean()) if values.mean() else 0.0

    rows = defaultdict(list)
    for task, group in by_task.items():
        durations = [t.duration for t in group]
        packets = [len(t) for t in group]
        n_steps = [float(t.meta["steps"]) for t in group]
        quiet = [len(steps(t.t.astype(float))) for t in group]
        rows["duration_s"].append(np.mean(durations))
        rows["duration_cv"].append(cv(durations))
        rows["packets"].append(np.mean(packets))
        rows["packets_cv"].append(cv(packets))
        rows["actions"].append(np.mean(n_steps))
        rows["actions_std"].append(float(np.std(n_steps)))
        rows["activity_periods"].append(np.mean(quiet))
        rows["activity_periods_std"].append(float(np.std(quiet)))
        calls = [calls_for(t) for t in group]
        if any(calls):
            rows["model_calls"].append(np.mean([len(c) for c in calls]))
            rows["think_s"].append(np.mean([c["end"] - c["start"] for cs in calls for c in cs]))
            rows["think_share"].append(np.mean([sum(c["end"] - c["start"] for c in cs) / max(t.duration, 1e-9)
                                                for t, cs in zip(group, calls)]))
            rows["prompt_bytes"].append(np.mean([c["prompt_bytes"] for cs in calls for c in cs]))
    return {k: float(np.mean(v)) for k, v in rows.items()}


def defended_accuracy(sets: dict[str, list[Trace]], folds: int) -> dict:
    out = {}
    for name, traces in sets.items():
        y = labels(traces, "site")
        splits = stratified_splits(y, folds)
        out[name] = {"none": {"site": evaluate(random_forest(), traces, y, splits).accuracy,
                              "overhead": 0.0, "delay_s": 0.0}}
        for label, defense, params in DEFENSE_SETTINGS:
            defended, overhead, delay = defenses.apply(defense, traces, **params)
            acc = evaluate(random_forest(), defended, y, splits).accuracy
            out[name][label] = {"site": acc, "overhead": overhead, "delay_s": delay, "params": params}
        print(f"{name:10s} " + "   ".join(f"{k} {v['site']:.3f}" for k, v in out[name].items()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    llm = load_dataset(DATA, "direct", policy="local_llm")
    control = load_dataset(DATA, "direct", policy="scripted_control")
    main_set = load_dataset(DATA, "direct", policy="scripted")
    if not llm or not control:
        raise SystemExit("needs local_llm and scripted_control traces; see README, 'LLM agent'")

    groups: dict[str, dict[str, list[Trace]]] = defaultdict(lambda: {"scripted": [], "llm": []})
    for t in control:
        groups[t.meta["task"]]["scripted"].append(t)
    for t in llm:
        groups[t.meta["task"]]["llm"].append(t)
    sets = balanced(groups)
    if not sets:
        raise SystemExit(f"no task has {MIN_PER_TASK} traces from both agents yet")
    tasks = sorted({t.meta["task"] for t in sets["llm"]})
    dropped = sorted(set(groups) - set(tasks))
    sets["llm+api"] = with_api(sets["llm"])
    per_task = len(sets["llm"]) // len(tasks)
    print(f"{len(tasks)} tasks, {per_task} traces per task per agent "
          f"(dropped for too few LLM successes: {', '.join(dropped) or 'none'})")

    def calls_for(t):
        return cloud_sim.load_calls(DATA / t.meta["path"])

    results = {"tasks": tasks, "dropped_tasks": dropped, "traces_per_task": per_task,
               "sites": sorted({t.meta["site"] for t in sets["llm"]})}

    results["success_rate"] = success_rates()
    if results["success_rate"]:
        overall = results["success_rate"]["overall"]
        print(f"LLM agent success rate: {overall['ok']}/{overall['runs']} runs")

    print("\n-- 1. fingerprinting each agent (trained on that agent) --")
    results["fingerprint"] = fingerprint(sets, args.folds)

    print("\n-- 2. transfer from the scripted main set --")
    main_tasks = [t for t in main_set if t.meta["task"] in tasks]
    results["transfer"] = transfer(main_tasks, sets)

    print("\n-- 3. detection: LLM agent or scripted agent? --")
    results["detection"] = {}
    for other in ("llm", "llm+api"):
        r = detection(sets["scripted"], sets[other], args.folds)
        results["detection"][other] = r
        print(f"scripted vs {other:8s} seen tasks {r['seen tasks']['accuracy']:.3f} ± {r['seen tasks']['std']:.3f}"
              f"   unseen tasks {r['unseen tasks']['accuracy']:.3f} ± {r['unseen tasks']['std']:.3f}"
              f"   top feature {r['importance'][0]['feature']}")

    print("\n-- 4. run-to-run variation (mean over tasks) --")
    results["variation"] = {name: variation(sets[name], calls_for) for name in ("scripted", "llm")}
    for name, v in results["variation"].items():
        print(f"{name:10s} " + "  ".join(f"{k} {val:.2f}" for k, val in v.items()))

    print("\n-- 5. feature families, trained on each agent --")
    results["ablation"] = {}
    for name in ("scripted", "llm"):
        print(f"[{name}]")
        X, names = feature_matrix(sets[name])
        targets = {q: labels(sets[name], q) for q in QUESTIONS}
        splits = {q: stratified_splits(targets[q], args.folds) for q in QUESTIONS}
        results["ablation"][name] = ablation(X, names, targets, splits)

    print("\n-- 6. defenses (site, attacker retrained on defended traces) --")
    results["defenses"] = defended_accuracy({k: sets[k] for k in ("scripted", "llm", "llm+api")}, args.folds)

    save_json("llm_agent.json", results)


if __name__ == "__main__":
    main()
