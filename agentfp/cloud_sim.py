"""Add the LLM API traffic a cloud-hosted agent would put on the wire.

The local-LLM agent thinks on this machine, so its captures hold the browser
traffic and the pauses but no model traffic. An agent that calls a cloud model
would also send each prompt out and get each reply back over the same network
link. This module rebuilds that exchange from the model-call log saved next to
each trace (`<trace_id>.calls.json`) and merges it into the trace.

The model of one API call over a kept-alive TLS connection:

* the first call opens the connection: TCP and TLS 1.3 handshake packets;
* at the start of the call the client sends the request: the prompt plus an
  HTTP/JSON envelope, cut into full-size segments, with an ACK from the server
  for every second segment;
* at the end of the call the server sends the reply: the model's answer plus
  an envelope, and the client ACKs it.

Request and reply sizes come from the logged prompt and reply. A real cloud
agent's prompts are often larger (screenshots, full accessibility trees), so
this is a conservative version of what it would leak. Call durations are the
local model's, not a cloud model's.

This is a simulation on recorded traces, like the defenses, and is labelled as
such wherever it is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .trace import Trace

MSS = 1448                 # TCP payload per full segment
HEADERS = 52               # IP + TCP header bytes with timestamps
TLS_RECORD = 22            # TLS record header + AEAD tag
REQUEST_ENVELOPE = 650     # HTTP request line, headers, JSON wrapping
REPLY_ENVELOPE = 750       # HTTP response headers, JSON wrapping, usage block
ACK = HEADERS
SEGMENT_GAP = 0.0004       # spacing of back-to-back segments
RTT = 0.03                 # round trip to the API endpoint

# client hello / server hello + certs / finished, as (direction, bytes, delay)
HANDSHAKE = [(+1, 64, 0.0), (-1, 64, RTT), (+1, ACK, RTT),
             (+1, 571, RTT), (-1, 1500, 2 * RTT), (-1, 1500, 2 * RTT), (-1, 1012, 2 * RTT),
             (+1, 126, 2 * RTT + 0.002)]


def calls_path(trace_path: Path) -> Path:
    return trace_path.with_suffix(".calls.json")


def load_calls(trace_path: Path) -> list[dict]:
    path = calls_path(trace_path)
    return json.loads(path.read_text()) if path.exists() else []


def _segments(payload: int, start: float, sign: int) -> tuple[list[float], list[int], float]:
    """Packets carrying `payload` bytes plus the peer's ACKs, starting at `start`."""
    times, sizes = [], []
    t = start
    n = max(1, -(-payload // MSS))
    for i in range(n):
        chunk = min(MSS, payload - i * MSS) if payload > i * MSS else 0
        times.append(t)
        sizes.append(sign * (HEADERS + chunk))
        if i % 2 == 1 or i == n - 1:
            times.append(t + RTT)
            sizes.append(-sign * ACK)
        t += SEGMENT_GAP
    return times, sizes, t


def api_packets(calls: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    times: list[float] = []
    sizes: list[int] = []
    for k, call in enumerate(calls):
        start = call["start"]
        if k == 0:
            for sign, size, delay in HANDSHAKE:
                times.append(start + delay)
                sizes.append(sign * size)
            start += 2 * RTT + 0.004
        request = call["prompt_bytes"] + REQUEST_ENVELOPE + TLS_RECORD
        t, s, _ = _segments(request, start, +1)
        times += t
        sizes += s
        reply = call["reply_bytes"] + REPLY_ENVELOPE + TLS_RECORD
        t, s, _ = _segments(reply, max(call["end"], start + RTT), -1)
        times += t
        sizes += s
    return np.array(times), np.array(sizes)


def with_api_traffic(trace: Trace, calls: list[dict]) -> Trace:
    """The trace as an observer would see it if the model calls went to the cloud."""
    if not calls:
        return Trace(trace.t.copy(), trace.size.copy(), dict(trace.meta))
    extra_t, extra_size = api_packets(calls)
    t = np.concatenate([trace.t.astype(np.float64), extra_t])
    size = np.concatenate([trace.size, extra_size])
    order = np.argsort(t, kind="stable")
    t, size = t[order], size[order]
    return Trace(t - t[0], size, dict(trace.meta))
