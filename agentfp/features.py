"""Hand-built features for the classical attacks.

Everything here is computed from packet times, sizes and directions only. The
feature groups follow the website-fingerprinting literature (k-FP, CUMUL) with
one addition aimed at agents: the session is cut into "steps" at quiet gaps,
because an agent that acts, waits for the page, then acts again leaves a
staircase of bursts whose count and sizes describe the task.
"""

from __future__ import annotations

import numpy as np

from .trace import Trace

HEAD_PACKETS = 30       # sizes of the first packets, kept verbatim
CUMUL_POINTS = 40       # samples of the cumulative byte curve
MAX_STEPS = 8           # per-step volumes kept for the first few steps
STEP_GAP_S = 0.75       # a silence this long separates two steps
PERCENTILES = (10, 25, 50, 75, 90)


def _stats(prefix: str, values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {f"{prefix}_{k}": 0.0 for k in ("mean", "std", "max", *[f"p{p}" for p in PERCENTILES])}
    out = {f"{prefix}_mean": float(values.mean()),
           f"{prefix}_std": float(values.std()),
           f"{prefix}_max": float(values.max())}
    for p, v in zip(PERCENTILES, np.percentile(values, PERCENTILES)):
        out[f"{prefix}_p{p}"] = float(v)
    return out


def bursts(size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Runs of consecutive same-direction packets: (packets per run, signed bytes per run)."""
    if len(size) == 0:
        return np.array([]), np.array([])
    direction = np.sign(size)
    starts = np.flatnonzero(np.diff(direction, prepend=0) != 0)
    lengths = np.diff(np.append(starts, len(size)))
    volumes = np.add.reduceat(size, starts)
    return lengths, volumes


def steps(t: np.ndarray, gap: float = STEP_GAP_S) -> list[slice]:
    """Split a session into activity periods separated by silences longer than `gap`."""
    if len(t) == 0:
        return []
    cuts = np.flatnonzero(np.diff(t) > gap) + 1
    edges = [0, *cuts.tolist(), len(t)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def extract(trace: Trace) -> dict[str, float]:
    t, size = trace.t.astype(np.float64), trace.size.astype(np.float64)
    out_mask, in_mask = size > 0, size < 0
    n = len(size)
    f: dict[str, float] = {}

    # volume
    f["packets"] = n
    f["packets_out"] = int(out_mask.sum())
    f["packets_in"] = int(in_mask.sum())
    f["frac_packets_out"] = f["packets_out"] / max(n, 1)
    f["bytes_out"] = float(size[out_mask].sum())
    f["bytes_in"] = float(-size[in_mask].sum())
    f["frac_bytes_out"] = f["bytes_out"] / max(f["bytes_out"] + f["bytes_in"], 1.0)
    f["duration"] = float(t[-1]) if n else 0.0
    f["bytes_per_s"] = (f["bytes_out"] + f["bytes_in"]) / max(f["duration"], 1e-3)

    # packet sizes
    f.update(_stats("size_out", size[out_mask]))
    f.update(_stats("size_in", -size[in_mask]))
    f["frac_full_in"] = float((size[in_mask] <= -1400).mean()) if in_mask.any() else 0.0

    # timing
    f.update(_stats("gap_out", np.diff(t[out_mask])))
    f.update(_stats("gap_in", np.diff(t[in_mask])))
    for q in (25, 50, 75):
        # when a quarter / half / three quarters of the packets had been seen
        f[f"time_q{q}"] = float(t[min(n - 1, n * q // 100)]) if n else 0.0

    # bursts
    lengths, volumes = bursts(size)
    f["bursts"] = len(lengths)
    f.update(_stats("burst_len", lengths))
    f.update(_stats("burst_bytes_in", -volumes[volumes < 0]))
    f.update(_stats("burst_bytes_out", volumes[volumes > 0]))

    # steps: the act / wait / act staircase
    parts = steps(t)
    f["steps"] = len(parts)
    step_bytes = np.array([np.abs(size[s]).sum() for s in parts])
    step_time = np.array([t[s][-1] - t[s][0] for s in parts])
    f.update(_stats("step_bytes", step_bytes))
    f.update(_stats("step_time", step_time))
    f.update(_stats("idle_gap", np.diff(t)[np.diff(t) > STEP_GAP_S] if n > 1 else np.array([])))
    for i in range(MAX_STEPS):
        f[f"step{i}_bytes"] = float(step_bytes[i]) if i < len(step_bytes) else 0.0

    # the opening of the session, packet by packet
    for i in range(HEAD_PACKETS):
        f[f"head{i}"] = float(size[i]) if i < n else 0.0

    # CUMUL: the cumulative signed byte curve, resampled to a fixed length
    if n:
        curve = np.cumsum(size)
        sample_at = np.linspace(0, n - 1, CUMUL_POINTS)
        for i, v in enumerate(np.interp(sample_at, np.arange(n), curve)):
            f[f"cumul{i}"] = float(v)
    else:
        f.update({f"cumul{i}": 0.0 for i in range(CUMUL_POINTS)})

    return f


def feature_matrix(traces: list[Trace]) -> tuple[np.ndarray, list[str]]:
    rows = [extract(trace) for trace in traces]
    names = list(rows[0])
    return np.array([[row[name] for name in names] for row in rows]), names


def feature_group(name: str) -> str:
    """Coarse family a feature belongs to, for the importance breakdown."""
    for prefix, group in (("head", "first packets"), ("cumul", "cumulative curve"),
                          ("step", "steps"), ("idle", "steps"), ("burst", "bursts"),
                          ("gap", "timing"), ("time", "timing"), ("duration", "timing"),
                          ("bytes_per_s", "timing"), ("size", "packet sizes"),
                          ("frac_full", "packet sizes")):
        if name.startswith(prefix):
            return group
    return "volume"
