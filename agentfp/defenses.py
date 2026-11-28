"""Traffic-shaping defenses, simulated on recorded traces.

Each defense takes a trace and returns what the observer would have seen had
the defense been running, together with what it cost. These are trace-level
simulations: they rewrite sizes and times after the fact, and do not model how
a real server or TCP stack would react to the added delay. That makes the
latency numbers a lower bound.

Costs are reported the same way for every defense:

* bandwidth overhead: extra bytes on the wire, as a fraction of the original
* delay: mean time a real byte is held back, in seconds
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trace import Trace

MTU = 1500


@dataclass
class Defended:
    trace: Trace
    delay_s: float  # mean hold-back per real byte

    def bandwidth_overhead(self, original: Trace) -> float:
        before = original.bytes_in + original.bytes_out
        after = self.trace.bytes_in + self.trace.bytes_out
        return (after - before) / max(before, 1)


def _rebuild(t: np.ndarray, size: np.ndarray, meta: dict) -> Trace:
    order = np.argsort(t, kind="stable")
    t = t[order]
    return Trace(t - t[0] if len(t) else t, size[order], meta)


def no_defense(trace: Trace, rng: np.random.Generator) -> Defended:
    return Defended(trace, 0.0)


def pad_packets(trace: Trace, rng: np.random.Generator, bucket: int = MTU) -> Defended:
    """Round every packet up to a multiple of `bucket` bytes (at most one MTU).

    With bucket=MTU every packet looks the same size, so only counts, order
    and timing are left.
    """
    magnitude = np.minimum(np.ceil(np.abs(trace.size) / bucket) * bucket, MTU).astype(np.int32)
    return Defended(Trace(trace.t, np.sign(trace.size) * magnitude, trace.meta), 0.0)


def jitter(trace: Trace, rng: np.random.Generator, max_delay: float = 0.1) -> Defended:
    """Hold each packet back by a random time up to `max_delay` seconds."""
    delay = rng.uniform(0, max_delay, len(trace))
    weights = np.abs(trace.size)
    mean_delay = float(np.average(delay, weights=weights)) if len(trace) else 0.0
    return Defended(_rebuild(trace.t + delay, trace.size, trace.meta), mean_delay)


def batch(trace: Trace, rng: np.random.Generator, window: float = 0.5) -> Defended:
    """Release traffic only at window boundaries, as full-size packets.

    Everything that arrives during a window is held until the window closes
    and then sent as MTU-sized packets. The observer loses packet sizes and
    all timing finer than the window, but still sees which windows were busy.
    """
    if len(trace) == 0:
        return Defended(trace, 0.0)
    slot = np.floor(trace.t / window).astype(np.int64)
    release = (slot + 1) * window
    weights = np.abs(trace.size)
    mean_delay = float(np.average(release - trace.t, weights=weights))

    times, sizes = [], []
    for sign in (1, -1):
        mask = np.sign(trace.size) == sign
        volume = np.bincount(slot[mask], weights=weights[mask])
        for index in np.flatnonzero(volume):
            cells = int(np.ceil(volume[index] / MTU))
            times.extend([(index + 1) * window] * cells)
            sizes.extend([sign * MTU] * cells)
    return Defended(_rebuild(np.array(times), np.array(sizes), trace.meta), mean_delay)


def fill_gaps(trace: Trace, rng: np.random.Generator, gap: float = 0.75,
              cover_bytes: int = 200_000) -> Defended:
    """Send dummy page loads while the agent is idle.

    In every silence longer than `gap` seconds, and once after the session,
    inject a fake burst of roughly `cover_bytes` (a request and a download).
    The aim is to blur how many steps a task has and how big each one is.
    Nothing real is delayed.
    """
    if len(trace) < 2:
        return Defended(trace, 0.0)
    quiet = np.flatnonzero(np.diff(trace.t) > gap)
    starts = [trace.t[i] + rng.uniform(0.05, gap * 0.5) for i in quiet]
    starts.append(trace.t[-1] + rng.uniform(0.2, 1.0))

    times, sizes = [trace.t], [trace.size]
    for start in starts:
        volume = cover_bytes * rng.uniform(0.3, 1.7)
        packets = max(int(volume / MTU), 1)
        # a small request, then the "response" trickling in over ~half a second
        arrival = start + 0.05 + np.sort(rng.exponential(0.1, packets))
        times.append(np.concatenate([[start], arrival]))
        sizes.append(np.concatenate([[rng.integers(300, 700)], np.full(packets, -MTU)]))
    return Defended(_rebuild(np.concatenate(times), np.concatenate(sizes), trace.meta), 0.0)


def constant_rate(trace: Trace, rng: np.random.Generator, interval: float = 0.004,
                  pad_to: float = 10.0) -> Defended:
    """BuFLO-style shaping: one full-size packet each way every `interval` seconds.

    Real data waits in a queue for its turn and empty turns carry dummies. The
    stream keeps going until the queue is empty and the session length reaches
    the next multiple of `pad_to` seconds, so the observer learns only a
    coarse duration.
    """
    if len(trace) == 0:
        return Defended(trace, 0.0)
    held_byte_seconds = 0.0
    last_tick = 0
    for sign in (1, -1):
        mask = np.sign(trace.size) == sign
        arrive_t, arrive_bytes = trace.t[mask], np.abs(trace.size[mask]).astype(np.float64)
        total = arrive_bytes.sum()
        cumulative = np.concatenate([[0.0], np.cumsum(arrive_bytes)])
        sent, tick = 0.0, 0
        while sent < total:
            tick += 1
            # bytes that have arrived by this tick; at most one MTU of them leaves
            available = cumulative[np.searchsorted(arrive_t, tick * interval, side="right")]
            sent = min(available, sent + MTU)
            held_byte_seconds += (available - sent) * interval
        last_tick = max(last_tick, tick)

    end = np.ceil(max(last_tick * interval, trace.duration) / pad_to) * pad_to
    ticks = np.arange(1, int(round(end / interval)) + 1) * interval
    t = np.concatenate([ticks, ticks])
    size = np.concatenate([np.full(len(ticks), MTU), np.full(len(ticks), -MTU)])
    real_bytes = trace.bytes_in + trace.bytes_out
    return Defended(_rebuild(t, size, trace.meta), held_byte_seconds / max(real_bytes, 1))


def _shape_direction(arrive_t: np.ndarray, arrive_bytes: np.ndarray, interval: float,
                     pad_multiple: int) -> tuple[list[float], float]:
    """Send one MTU every `interval` while there is data, then pad the count.

    Returns the send times and the byte-seconds real data spent queued.
    """
    times: list[float] = []
    held = 0.0
    queue, now, i, n = 0.0, 0.0, 0, len(arrive_t)
    while i < n or queue > 0 or len(times) % pad_multiple:
        if queue == 0 and len(times) % pad_multiple == 0:
            now = max(now, float(arrive_t[i]))  # idle until the next real packet
        now += interval
        while i < n and arrive_t[i] <= now:
            queue += arrive_bytes[i]
            i += 1
        queue = max(queue - MTU, 0.0)
        held += queue * interval
        times.append(now)
    return times, held


def tamaraw(trace: Trace, rng: np.random.Generator, pad_multiple: int = 500,
            interval_in: float = 0.002, interval_out: float = 0.01) -> Defended:
    """Tamaraw-style shaping: fixed rates while active, counts padded to a multiple.

    Unlike `constant_rate` the link goes quiet when the agent is idle, which
    is far cheaper, and each burst of activity is padded with dummies until
    its packet count is a multiple of `pad_multiple`. The observer sees
    full-size packets at a fixed rate and a coarsened volume per burst.
    """
    times, sizes, held = [], [], 0.0
    for sign, interval in ((1, interval_out), (-1, interval_in)):
        mask = np.sign(trace.size) == sign
        sent, queued = _shape_direction(trace.t[mask], np.abs(trace.size[mask]).astype(np.float64),
                                        interval, pad_multiple)
        times.extend(sent)
        sizes.extend([sign * MTU] * len(sent))
        held += queued
    real_bytes = trace.bytes_in + trace.bytes_out
    return Defended(_rebuild(np.array(times), np.array(sizes), trace.meta), held / max(real_bytes, 1))


# name -> (function, parameter name, values to sweep from cheapest to most costly)
SWEEPS = {
    "packet padding": (pad_packets, "bucket", (250, 500, 1000, 1500)),
    "timing jitter": (jitter, "max_delay", (0.02, 0.1, 0.5, 2.0)),
    "batching": (batch, "window", (0.1, 0.5, 2.0, 5.0)),
    "gap filling": (fill_gaps, "cover_bytes", (50_000, 200_000, 1_000_000)),
    "tamaraw-style": (tamaraw, "pad_multiple", (50, 500, 2000, 8000)),
    "constant rate": (constant_rate, "interval", (0.02, 0.008, 0.004)),
}


def apply(defense, traces: list[Trace], seed: int = 0, **params) -> tuple[list[Trace], float, float]:
    """Defend every trace. Returns (defended traces, mean bandwidth overhead, mean delay)."""
    rng = np.random.default_rng(seed)
    results = [defense(trace, rng, **params) for trace in traces]
    overhead = float(np.mean([r.bandwidth_overhead(trace) for r, trace in zip(results, traces)]))
    delay = float(np.mean([r.delay_s for r in results]))
    return [r.trace for r in results], overhead, delay
