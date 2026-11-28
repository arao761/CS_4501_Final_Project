import numpy as np

from agentfp.attacks import evaluate, held_out_site_splits, labels, random_forest, stratified_splits
from agentfp.tasks import TASKS
from agentfp.trace import Trace


def _fake_dataset(per_task: int = 4) -> list[Trace]:
    """Synthetic traces where the download size depends only on the site."""
    rng = np.random.default_rng(0)
    sites = sorted({task.site for task in TASKS})
    traces = []
    for task in TASKS:
        packets = 100 + 300 * sites.index(task.site)
        for _ in range(per_task):
            n = packets + int(rng.integers(-5, 5))
            t = np.sort(rng.uniform(0, 3, n))
            meta = {"site": task.site, "category": task.category, "task": task.name}
            traces.append(Trace(t - t[0], np.where(rng.random(n) < 0.2, 400, -1500), meta))
    return traces


def test_held_out_site_folds_never_share_a_site():
    traces = _fake_dataset()
    site = labels(traces, "site")
    splits = held_out_site_splits(traces)
    assert len(splits) == 3
    for train, test in splits:
        assert not set(site[train]) & set(site[test])
        assert len(set(labels(traces, "category")[test])) == 5
    tested = np.concatenate([test for _, test in splits])
    assert sorted(tested) == list(range(len(traces)))  # every trace is tested exactly once


def test_a_site_only_signal_does_not_survive_the_held_out_site_split():
    traces = _fake_dataset()
    y = labels(traces, "category")
    seen = evaluate(random_forest(), traces, y, stratified_splits(y, 4))
    unseen = evaluate(random_forest(), traces, y, held_out_site_splits(traces))
    assert seen.accuracy > 0.9
    assert unseen.accuracy < 0.5
