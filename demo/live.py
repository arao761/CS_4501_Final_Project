"""Live demo: the agent does a task, the observer guesses what it was.

    python -m demo.live                      # run a random task for real and guess it
    python -m demo.live --task blaze_purchase
    python -m demo.live --replay             # no network needed: use a held-out saved trace
    python -m demo.live --replay --defense tamaraw-style

The observer model is a random forest trained on the collected dataset. It is
given only the capture from this run: packet times, sizes and directions.
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np

from agentfp import defenses
from agentfp.attacks import labels, random_forest
from agentfp.capture import PacketCapture
from agentfp.collect import make_policy
from agentfp.agent import run_task
from agentfp.relay import PortRange, RelayThread
from agentfp.tasks import BY_NAME, TASKS
from agentfp.trace import Trace, load_dataset
from experiments.common import DATA

DEMO_SOCKS_PORT = 11090
DEMO_PORTS = PortRange(47600, 48999)
QUESTIONS = (("site", "Site"), ("category", "Kind of task"), ("task", "Exact task"))
BAR = " ▁▂▃▄▅▆▇█"


def say(text: str = "", pause: float = 0.0) -> None:
    print(text, flush=True)
    time.sleep(pause)


def timeline(trace: Trace, width: int = 64) -> str:
    """Download volume over time as a one-line bar chart."""
    if len(trace) == 0:
        return ""
    edges = np.linspace(0, max(trace.duration, 1e-3), width + 1)
    volume, _ = np.histogram(trace.t, bins=edges, weights=np.abs(trace.size))
    levels = np.ceil(np.sqrt(volume / max(volume.max(), 1)) * (len(BAR) - 1)).astype(int)
    return "".join(BAR[level] for level in levels)


def describe(trace: Trace) -> None:
    say(f"  packets   {len(trace):,}  ({(trace.size > 0).sum():,} out, {(trace.size < 0).sum():,} in)")
    say(f"  bytes     {trace.bytes_out / 1e3:,.0f} kB out, {trace.bytes_in / 1e3:,.0f} kB in")
    say(f"  duration  {trace.duration:.1f} s")
    say(f"  activity  |{timeline(trace)}|")


def train(traces: list[Trace], defend=None) -> dict:
    """One forest per question, trained on (optionally defended) traces."""
    if defend:
        traces = [defend(trace) for trace in traces]
    attack = random_forest()
    X = attack.transform(traces)
    return {key: attack.new_model(0).fit(X, labels(traces, key)) for key, _ in QUESTIONS}


def guess(models: dict, trace: Trace, truth: dict) -> None:
    x = random_forest().transform([trace])
    for key, title in QUESTIONS:
        model = models[key]
        probabilities = model.predict_proba(x)[0]
        say(f"\n  {title}:")
        for index in np.argsort(probabilities)[::-1][:3]:
            name, p = model.classes_[index], probabilities[index]
            mark = "  <- correct" if name == truth[key] else ""
            say(f"    {p:6.1%}  {'█' * int(round(p * 30)):30s} {name}{mark}", pause=0.15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", choices=sorted(BY_NAME), help="task to run (default: random)")
    parser.add_argument("--replay", action="store_true", help="use a saved trace instead of a live run")
    parser.add_argument("--condition", default="direct", choices=("direct", "tor"),
                        help="which dataset the observer trains on (and replays from)")
    parser.add_argument("--defense", choices=sorted(defenses.SWEEPS), help="shape the traffic before the observer sees it")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    if args.condition == "tor" and not args.replay:
        # a live run goes out directly; scoring it with a Tor-trained model would be meaningless
        parser.error("--condition tor only works with --replay")

    dataset = load_dataset(DATA, args.condition)
    if not dataset:
        raise SystemExit(f"no {args.condition} traces under {DATA}; run agentfp.collect first")

    held_out = None
    if args.replay:
        # keep the replayed trace out of training, along with a fifth of the data
        rng.shuffle(dataset)
        cut = len(dataset) // 5
        candidates = [t for t in dataset[:cut] if args.task in (None, t.meta["task"])]
        if not candidates:
            raise SystemExit(f"no held-out trace for task {args.task}")
        held_out, dataset = rng.choice(candidates), dataset[cut:]

    defend = None
    if args.defense:
        function, parameter, values = defenses.SWEEPS[args.defense]
        setting = {parameter: values[len(values) // 2]}
        noise = np.random.default_rng(0)
        defend = lambda trace: function(trace, noise, **setting).trace  # noqa: E731

    say(f"Observer: training on {len(dataset)} labelled {args.condition} traces"
        + (f", shaped with {args.defense}" if args.defense else "") + " ...")
    models = train(dataset, defend)

    if held_out is not None:
        task = BY_NAME[held_out.meta["task"]]
        trace, param = held_out, held_out.meta["param"]
        say("Replaying a saved trace the observer was not trained on.\n", pause=0.5)
    else:
        task = BY_NAME[args.task] if args.task else rng.choice(TASKS)
        say("\nUser -> agent: (hidden from the observer until the end)", pause=0.5)
        say("Agent: browsing ...")
        with RelayThread(DEMO_SOCKS_PORT, DEMO_PORTS) as relay:
            param, policy = make_policy("scripted", task, rng)
            with PacketCapture(DEMO_PORTS) as capture:
                result = run_task(task, policy, relay.url)
        trace = capture.trace
        say(f"Agent: {'done' if result.ok else 'task did not finish: ' + result.error} "
            f"({result.steps} steps, {result.duration_s:.1f} s)\n")

    say("What the network observer captured (no payloads, no addresses):")
    describe(trace)

    if defend:
        original, trace = trace, defend(trace)
        say(f"\nAfter {args.defense} shaping, the observer sees instead:")
        describe(trace)
        extra = (trace.bytes_in + trace.bytes_out) / max(original.bytes_in + original.bytes_out, 1)
        say(f"  cost      {extra:.1f}x the original bytes")

    say("\nObserver's guesses:", pause=0.8)
    truth = {"site": task.site, "category": task.category, "task": task.name}
    guess(models, trace, truth)

    say("\nWhat the user actually asked for:", pause=0.8)
    say(f"  [{task.category}] {task.site}: {task.goal.format(param=param)}")


if __name__ == "__main__":
    main()
