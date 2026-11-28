"""Follow-up questions about the direct-path attack: why does it work, and how little does it need?

    python -m experiments.run_depth

1. Ablation: accuracy with only one feature family, and with one family removed.
2. Learning curve: accuracy against the number of training traces per task.
3. Early guess: accuracy when the observer only sees the first N packets.
"""

import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from agentfp.attacks import labels, stratified_splits
from agentfp.features import feature_group, feature_matrix
from agentfp.trace import Trace, load_dataset

from .common import DATA, save_json

QUESTIONS = ("site", "task")
TRAIN_SIZES = (1, 2, 5, 10, 20, 30)
PREFIXES = (10, 30, 100, 300, 1000, 3000)


def forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)


def cross_validated(X: np.ndarray, y: np.ndarray, splits) -> tuple[float, float]:
    scores = [accuracy_score(y[test], forest(i).fit(X[train], y[train]).predict(X[test]))
              for i, (train, test) in enumerate(splits)]
    return float(np.mean(scores)), float(np.std(scores))


def ablation(X, names, targets, splits) -> dict:
    groups = sorted({feature_group(name) for name in names})
    member = np.array([feature_group(name) for name in names])
    out = {}
    for group in groups:
        out[group] = {"features": int((member == group).sum())}
        for question in QUESTIONS:
            only, _ = cross_validated(X[:, member == group], targets[question], splits[question])
            without, _ = cross_validated(X[:, member != group], targets[question], splits[question])
            out[group][question] = {"only": only, "without": without}
        print(f"{group:17s} " + "   ".join(
            f"{q}: only {out[group][q]['only']:.3f}, without {out[group][q]['without']:.3f}" for q in QUESTIONS))
    return out


def learning_curve(X, task, targets, repeats: int = 5) -> dict:
    """Train on k traces per task, test on everything else."""
    out = {q: [] for q in QUESTIONS}
    smallest = min(np.unique(task, return_counts=True)[1])
    for k in (k for k in TRAIN_SIZES if k < smallest):  # leave at least one trace per task to test on
        scores = {q: [] for q in QUESTIONS}
        for repeat in range(repeats):
            rng = np.random.default_rng(repeat)
            train = np.concatenate([rng.choice(np.flatnonzero(task == name), k, replace=False)
                                    for name in np.unique(task)])
            test = np.setdiff1d(np.arange(len(task)), train)
            for q in QUESTIONS:
                model = forest(repeat).fit(X[train], targets[q][train])
                scores[q].append(accuracy_score(targets[q][test], model.predict(X[test])))
        for q in QUESTIONS:
            out[q].append({"per_task": k, "accuracy": float(np.mean(scores[q])), "std": float(np.std(scores[q]))})
        print(f"{k:3d} traces per task   " + "   ".join(f"{q}: {out[q][-1]['accuracy']:.3f}" for q in QUESTIONS))
    return out


def early_guess(traces, targets, splits) -> dict:
    out = {q: [] for q in QUESTIONS}
    for n in PREFIXES:
        prefix = [Trace(t.t[:n], t.size[:n], t.meta) for t in traces]
        X, _ = feature_matrix(prefix)
        seconds = float(np.median([p.duration for p in prefix]))
        for q in QUESTIONS:
            accuracy, std = cross_validated(X, targets[q], splits[q])
            out[q].append({"packets": n, "median_seconds": seconds, "accuracy": accuracy, "std": std})
        print(f"first {n:5d} packets (~{seconds:4.1f}s)   "
              + "   ".join(f"{q}: {out[q][-1]['accuracy']:.3f}" for q in QUESTIONS))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    traces = load_dataset(DATA, "direct")
    X, names = feature_matrix(traces)
    targets = {q: labels(traces, q) for q in QUESTIONS}
    splits = {q: stratified_splits(targets[q], args.folds) for q in QUESTIONS}
    print(f"{len(traces)} direct traces, {X.shape[1]} features\n")

    print("-- feature families --")
    results = {"traces": len(traces), "ablation": ablation(X, names, targets, splits)}
    print("\n-- training set size --")
    results["learning_curve"] = learning_curve(X, targets["task"], targets)
    print("\n-- how early can the observer tell --")
    results["early_guess"] = early_guess(traces, targets, splits)
    save_json("depth.json", results)


if __name__ == "__main__":
    main()
