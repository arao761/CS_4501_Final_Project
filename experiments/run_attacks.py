"""Experiments 1, 2 and 4: what can the observer infer, and how much does Tor hide?

    python -m experiments.run_attacks

For each network condition this scores three questions with three attacks:

* site      which of the 15 sites was visited
* task      which of the 30 tasks was run
* category  which kind of task it was (shopping, account, travel, health, news)

The category question is scored twice: on a random split, and on a split where
the test sites never appear in training. Only the second says whether a task
category has a signature of its own.
"""

import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from agentfp.attacks import (evaluate, held_out_site_splits, knn, labels,
                             random_forest, stratified_splits)
from agentfp.cnn import CNNAttack
from agentfp.features import feature_group, feature_matrix
from agentfp.trace import load_dataset

from .common import DATA, save_json

QUESTIONS = ("site", "task", "category")


def feature_importance(traces, key: str) -> dict:
    X, names = feature_matrix(traces)
    forest = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0).fit(X, labels(traces, key))
    importance = forest.feature_importances_
    groups: dict[str, float] = {}
    for name, value in zip(names, importance):
        groups[feature_group(name)] = groups.get(feature_group(name), 0.0) + float(value)
    top = sorted(zip(names, importance), key=lambda pair: -pair[1])[:15]
    return {"groups": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
            "top": [{"feature": name, "importance": float(value)} for name, value in top]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-cnn", action="store_true", help="skip the CNN (it is the slow part)")
    args = parser.parse_args()

    attacks = [random_forest(), knn()] + ([] if args.no_cnn else [CNNAttack()])
    results: dict = {}

    for condition in ("direct", "tor"):
        traces = load_dataset(DATA, condition)
        if not traces:
            continue
        # A task with fewer traces than folds cannot be stratified. Over Tor a
        # few sites block exit relays, so those tasks drop out here.
        names, counts = np.unique(labels(traces, "task"), return_counts=True)
        dropped = sorted(names[counts < args.folds])
        traces = [t for t in traces if t.meta["task"] not in dropped]
        if dropped:
            print(f"\n{condition}: leaving out tasks with fewer than {args.folds} traces: {', '.join(dropped)}")
        print(f"\n== {condition}: {len(traces)} traces ==")
        block = {"traces": len(traces), "dropped_tasks": dropped, "questions": {}}

        for question in QUESTIONS:
            y = labels(traces, question)
            splits = stratified_splits(y, args.folds)
            block["questions"][question] = []
            for attack in attacks:
                result = evaluate(attack, traces, y, splits)
                block["questions"][question].append(result.summary())
                print(f"{question:9s} {attack.name:14s} {result.accuracy:.3f} ± {result.accuracy_std:.3f}"
                      f"   (majority guess {result.chance:.3f})")

        block["category_unseen_sites"] = []
        y = labels(traces, "category")
        for attack in attacks:
            result = evaluate(attack, traces, y, held_out_site_splits(traces))
            block["category_unseen_sites"].append(result.summary())
            print(f"category on unseen sites  {attack.name:14s} {result.accuracy:.3f} ± {result.accuracy_std:.3f}")

        block["importance"] = {q: feature_importance(traces, q) for q in ("site", "category")}
        results[condition] = block

    # Does a model trained on direct traffic transfer to Tor traffic?
    if "direct" in results and "tor" in results:
        direct = load_dataset(DATA, "direct")
        tor = [t for t in load_dataset(DATA, "tor") if t.meta["task"] not in results["tor"]["dropped_tasks"]]
        attack = random_forest()
        model = attack.new_model(0).fit(attack.transform(direct), labels(direct, "site"))
        transfer = float(np.mean(model.predict(attack.transform(tor)) == labels(tor, "site")))
        results["direct_to_tor_site_accuracy"] = transfer
        print(f"\ntrained on direct, tested on tor (site): {transfer:.3f}")

    save_json("attacks.json", results)


if __name__ == "__main__":
    main()
