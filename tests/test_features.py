import numpy as np

from agentfp.features import bursts, extract, feature_matrix, steps
from agentfp.trace import Trace


def test_bursts_group_consecutive_same_direction_packets():
    lengths, volumes = bursts(np.array([100, 200, -1500, -1500, -300, 80]))
    assert lengths.tolist() == [2, 3, 1]
    assert volumes.tolist() == [300, -3300, 80]


def test_steps_split_on_silence():
    t = np.array([0.0, 0.1, 0.2, 2.0, 2.1, 5.0])
    parts = steps(t, gap=0.75)
    assert [(s.start, s.stop) for s in parts] == [(0, 3), (3, 5), (5, 6)]


def test_extract_counts_volume_by_direction():
    trace = Trace([0.0, 0.1, 0.2, 0.3], [500, -1500, -1500, 60])
    f = extract(trace)
    assert f["packets_out"] == 2 and f["packets_in"] == 2
    assert f["bytes_out"] == 560 and f["bytes_in"] == 3000
    assert f["head0"] == 500 and f["head1"] == -1500


def test_feature_vector_has_fixed_length_for_any_trace():
    short = Trace([0.0], [100])
    long = Trace(np.linspace(0, 10, 5000), np.tile([400, -1500], 2500))
    X, names = feature_matrix([short, long])
    assert X.shape == (2, len(names))
    assert np.isfinite(X).all()
