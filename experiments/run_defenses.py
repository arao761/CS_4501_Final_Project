"""Defense experiment: attacker accuracy against overhead, per defense.

    python -m experiments.run_defenses

Every setting is scored with a random forest that is retrained on defended
traces. An attacker who knows the defense is in use would do the same, and
testing an undefended model on defended traces makes any defense look good.
"""

import argparse

from agentfp import defenses
from agentfp.attacks import evaluate, labels, random_forest, stratified_splits
from agentfp.trace import load_dataset

from .common import DATA, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--condition", default="direct")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    traces = load_dataset(DATA, args.condition)
    attack = random_forest()
    targets = {key: labels(traces, key) for key in ("site", "category")}
    splits = {key: stratified_splits(y, args.folds) for key, y in targets.items()}

    def score(defended) -> dict:
        return {key: evaluate(attack, defended, targets[key], splits[key]).accuracy for key in targets}

    baseline = score(traces)
    print(f"{len(traces)} traces, no defense: site {baseline['site']:.3f}, category {baseline['category']:.3f}")
    results = {"condition": args.condition, "traces": len(traces), "baseline": baseline, "defenses": {}}

    for name, (defense, parameter, values) in defenses.SWEEPS.items():
        rows = []
        for value in values:
            defended, overhead, delay = defenses.apply(defense, traces, **{parameter: value})
            accuracy = score(defended)
            rows.append({"parameter": parameter, "value": value, "bandwidth_overhead": overhead,
                         "delay_s": delay, **{f"{k}_accuracy": v for k, v in accuracy.items()}})
            print(f"{name:15s} {parameter}={value:<8g} site {accuracy['site']:.3f}  "
                  f"category {accuracy['category']:.3f}  +{overhead:7.1%} bytes  {delay * 1000:8.1f} ms delay")
        results["defenses"][name] = rows

    save_json("defenses.json", results)


if __name__ == "__main__":
    main()
