"""Packet capture for one agent run.

tcpdump runs with a 96 byte snap length, which is enough for the Ethernet, IP
and TCP headers and never reaches application data. The pcap is reduced to a
`Trace` (time, signed size) straight away and then deleted, so nothing with an
address in it is ever written to the dataset.
"""

from __future__ import annotations

import os
import re
import signal
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import dpkt
import numpy as np

from .trace import Trace

SNAPLEN = 96
ETH_HEADER = 14
ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_IPV6 = 0x86DD
IPV6_HEADER = 40
MTU = 1500


def default_interface() -> str:
    """Name of the interface the default route goes out of."""
    if os.uname().sysname == "Darwin":
        out = subprocess.run(["route", "-n", "get", "default"], capture_output=True, text=True).stdout
        match = re.search(r"interface: (\S+)", out)
    else:
        out = subprocess.run(["ip", "route", "show", "default"], capture_output=True, text=True).stdout
        match = re.search(r"dev (\S+)", out)
    if not match:
        raise RuntimeError("could not find the default network interface")
    return match.group(1)


def local_addresses(interface_probe: str = "1.1.1.1") -> set[bytes]:
    """Packed addresses that count as "us" when deciding packet direction."""
    addrs = set()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        # connect() on a UDP socket sends nothing; it just picks the route.
        s.connect((interface_probe, 53))
        addrs.add(socket.inet_aton(s.getsockname()[0]))
    return addrs


def parse_pcap(path: Path, local: set[bytes]) -> Trace:
    """Reduce a pcap to packet times and signed IP lengths."""
    times: list[float] = []
    sizes: list[int] = []
    with open(path, "rb") as f:
        try:
            reader = dpkt.pcap.Reader(f)
        except (ValueError, dpkt.dpkt.NeedData):
            return Trace(np.array([]), np.array([]))
        for ts, buf in reader:
            if len(buf) < ETH_HEADER + 20:
                continue
            ethertype = struct.unpack_from("!H", buf, 12)[0]
            if ethertype == ETHERTYPE_IPV4:
                length = struct.unpack_from("!H", buf, ETH_HEADER + 2)[0]
                src = buf[ETH_HEADER + 12:ETH_HEADER + 16]
            elif ethertype == ETHERTYPE_IPV6 and len(buf) >= ETH_HEADER + IPV6_HEADER:
                length = struct.unpack_from("!H", buf, ETH_HEADER + 4)[0] + IPV6_HEADER
                src = buf[ETH_HEADER + 8:ETH_HEADER + 24]
            else:
                continue
            sign = 1 if src in local else -1
            # With segmentation offload the capture can show one large
            # "packet" that goes onto the wire as several MTU-sized ones.
            # Record what the observer would see.
            while length > MTU:
                times.append(ts)
                sizes.append(sign * MTU)
                length -= MTU
            times.append(ts)
            sizes.append(sign * length)

    t = np.array(times, dtype=np.float64)
    if len(t):
        t -= t[0]
    return Trace(t, np.array(sizes))


class PacketCapture:
    """Context manager around one tcpdump process.

        with PacketCapture(bpf=ports.bpf) as cap:
            run_the_agent()
        trace = cap.trace

    `bpf` should be the relay's port-range filter, so that only the agent's
    connections are recorded.
    """

    def __init__(self, bpf: str, interface: str | None = None, settle: float = 1.0):
        self.interface = interface or default_interface()
        self.bpf = bpf
        self.settle = settle
        self.trace: Trace | None = None
        self._proc: subprocess.Popen | None = None
        self._pcap: Path | None = None

    def __enter__(self) -> "PacketCapture":
        fd, name = tempfile.mkstemp(suffix=".pcap")
        os.close(fd)
        self._pcap = Path(name)
        self._proc = subprocess.Popen(
            ["tcpdump", "-i", self.interface, "-s", str(SNAPLEN), "-U", "-n",
             "-w", str(self._pcap), self.bpf],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        # tcpdump prints "listening on ..." once the socket is open. Starting
        # the agent before that loses the first handshake.
        deadline = time.time() + 5
        while time.time() < deadline:
            line = self._proc.stderr.readline()
            if "listening on" in line:
                return self
            if self._proc.poll() is not None:
                break
        raise RuntimeError(f"tcpdump did not start on {self.interface}: {line.strip()}")

    def __exit__(self, *exc) -> None:
        time.sleep(self.settle)  # let trailing FINs and late responses arrive
        self._proc.send_signal(signal.SIGINT)
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        try:
            self.trace = parse_pcap(self._pcap, local_addresses())
        finally:
            self._pcap.unlink(missing_ok=True)
