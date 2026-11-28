import numpy as np
import pytest

from agentfp import defenses
from agentfp.trace import Trace


@pytest.fixture
def trace():
    rng = np.random.default_rng(1)
    # three bursts of download separated by pauses, like a three-step task
    t = np.sort(np.concatenate([rng.uniform(a, a + 0.4, 200) for a in (0.0, 2.0, 5.0)]))
    size = np.where(rng.random(600) < 0.2, rng.integers(60, 600, 600), -rng.integers(60, 1500, 600))
    return Trace(t - t[0], size)


def rng():
    return np.random.default_rng(0)


def test_padding_only_grows_packets_and_keeps_direction(trace):
    out = defenses.pad_packets(trace, rng(), bucket=500).trace
    assert (np.abs(out.size) >= np.abs(trace.size)).all()
    assert (np.sign(out.size) == np.sign(trace.size)).all()
    assert set(np.abs(out.size)) <= {500, 1000, 1500}


def test_full_padding_leaves_one_packet_size(trace):
    out = defenses.pad_packets(trace, rng(), bucket=1500).trace
    assert set(np.abs(out.size)) == {1500}


def test_jitter_keeps_every_packet_and_reports_its_delay(trace):
    result = defenses.jitter(trace, rng(), max_delay=0.2)
    assert sorted(result.trace.size) == sorted(trace.size)
    assert 0 < result.delay_s < 0.2
    assert (np.diff(result.trace.t) >= 0).all()


def test_batching_carries_all_bytes_and_releases_on_window_edges(trace):
    result = defenses.batch(trace, rng(), window=0.5)
    out = result.trace
    assert out.bytes_in >= trace.bytes_in and out.bytes_out >= trace.bytes_out
    edges = out.t / 0.5
    assert np.allclose(edges, np.round(edges), atol=1e-4)
    assert 0 < result.delay_s <= 0.5


def test_gap_filling_adds_cover_without_delaying_real_traffic(trace):
    result = defenses.fill_gaps(trace, rng(), cover_bytes=100_000)
    assert result.delay_s == 0
    assert result.trace.bytes_in > trace.bytes_in
    assert result.bandwidth_overhead(trace) > 0


def test_constant_rate_output_does_not_depend_on_content(trace):
    quiet = Trace(trace.t, np.sign(trace.size) * 60)
    a = defenses.constant_rate(trace, rng(), interval=0.004, pad_to=10).trace
    b = defenses.constant_rate(quiet, rng(), interval=0.004, pad_to=10).trace
    assert np.array_equal(a.size, b.size) and np.allclose(a.t, b.t)


def test_constant_rate_carries_all_bytes(trace):
    result = defenses.constant_rate(trace, rng(), interval=0.02, pad_to=10)
    assert result.trace.bytes_in >= trace.bytes_in
    assert result.trace.bytes_out >= trace.bytes_out
    assert result.delay_s > 0


def test_tamaraw_pads_each_direction_to_a_multiple(trace):
    result = defenses.tamaraw(trace, rng(), pad_multiple=100)
    out = result.trace
    assert set(np.abs(out.size)) == {1500}
    assert (out.size > 0).sum() % 100 == 0 and (out.size < 0).sum() % 100 == 0
    assert out.bytes_in >= trace.bytes_in and out.bytes_out >= trace.bytes_out
