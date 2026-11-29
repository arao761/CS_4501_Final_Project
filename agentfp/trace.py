"""The scrubbed trace format shared by collection, attacks and defenses.

A trace is what a passive observer on the path gets to keep: for every packet,
when it was seen, how big it was and which way it was going. No addresses, no
ports, no payload bytes.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MANIFEST_NAME = "manifest.csv"
MANIFEST_FIELDS = [
    "trace_id", "condition", "category", "site", "task", "policy",
    "param", "steps", "duration_s", "packets", "started_at", "path",
]


@dataclass
class Trace:
    """Packet times (seconds since the first packet) and signed sizes.

    Sizes are IP datagram lengths in bytes: positive for packets leaving the
    client, negative for packets arriving.
    """

    t: np.ndarray
    size: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float32)
        self.size = np.asarray(self.size, dtype=np.int32)
        if self.t.shape != self.size.shape:
            raise ValueError("t and size must have the same length")

    def __len__(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0

    @property
    def bytes_out(self) -> int:
        return int(self.size[self.size > 0].sum())

    @property
    def bytes_in(self) -> int:
        return int(-self.size[self.size < 0].sum())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=self.t, size=self.size)

    @classmethod
    def load(cls, path: Path, meta: dict | None = None) -> "Trace":
        with np.load(path) as z:
            return cls(z["t"], z["size"], meta or {})


def init_manifest(root: Path) -> None:
    """Write the manifest header if the dataset is new."""
    path = root / MANIFEST_NAME
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=MANIFEST_FIELDS).writeheader()


def append_manifest(root: Path, row: dict) -> None:
    """Add one row to the dataset manifest.

    Collection workers append concurrently. Each row is a single short write
    to a file opened in append mode, which the OS keeps whole.
    """
    with (root / MANIFEST_NAME).open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=MANIFEST_FIELDS).writerow(
            {k: row.get(k, "") for k in MANIFEST_FIELDS})


def read_manifest(root: Path) -> list[dict]:
    path = root / MANIFEST_NAME
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_dataset(root: Path, condition: str | None = None, policy: str | None = "scripted",
                 min_packets: int = 20) -> list[Trace]:
    """Load the traces listed in the manifest for one condition and policy.

    `policy` defaults to the scripted agent so that human recordings and LLM
    runs, which live in the same manifest, never leak into an experiment that
    did not ask for them. Pass None for everything.

    Traces with fewer than `min_packets` packets are runs where the page never
    really loaded, so they are skipped.
    """
    traces = []
    for row in read_manifest(root):
        if condition is not None and row["condition"] != condition:
            continue
        if policy is not None and row["policy"] != policy:
            continue
        trace = Trace.load(root / row["path"], meta=row)
        if len(trace) >= min_packets:
            traces.append(trace)
    return traces


RUNS_NAME = "runs.csv"
RUNS_FIELDS = ["started_at", "condition", "task", "policy", "ok", "error", "steps", "duration_s"]


def append_run(root: Path, row: dict) -> None:
    """Log every attempted run, including failures, so success rates can be reported."""
    path = root / RUNS_NAME
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RUNS_FIELDS})


def read_runs(root: Path) -> list[dict]:
    path = root / RUNS_NAME
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))
