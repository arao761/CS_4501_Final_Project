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
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import dpkt
import numpy as np

from .relay import PortRange
from .trace import Trace

SNAPLEN = 96
ETH_HEADER = 14
ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_IPV6 = 0x86DD
IPV4_MIN_HEADER = 20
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


def _records(reader):
    """Yield pcap records, stopping quietly at a truncated final record."""
    try:
        yield from reader
    except dpkt.dpkt.NeedData:
        return


def parse_pcap(path: Path, ports: PortRange) -> Trace:
    """Reduce a pcap to packet times and signed IP lengths.

    Direction comes from the TCP ports: a packet whose source port is in the
    relay's range was sent by us. Using ports rather than our address means
    IPv4 and IPv6 need no separate handling and no address is ever compared.
    """
    times: list[float] = []
    sizes: list[int] = []
    with open(path, "rb") as f:
        try:
            reader = dpkt.pcap.Reader(f)
        except (ValueError, dpkt.dpkt.NeedData):
            return Trace(np.array([]), np.array([]))
        for ts, buf in _records(reader):
            if len(buf) < ETH_HEADER + IPV4_MIN_HEADER + 4:
                continue
            ethertype = struct.unpack_from("!H", buf, 12)[0]
            if ethertype == ETHERTYPE_IPV4:
                length = struct.unpack_from("!H", buf, ETH_HEADER + 2)[0]
                tcp_offset = ETH_HEADER + (buf[ETH_HEADER] & 0x0F) * 4
            elif ethertype == ETHERTYPE_IPV6:
                length = struct.unpack_from("!H", buf, ETH_HEADER + 4)[0] + IPV6_HEADER
                tcp_offset = ETH_HEADER + IPV6_HEADER
            else:
                continue
            if len(buf) < tcp_offset + 4:
                continue
            src_port, dst_port = struct.unpack_from("!HH", buf, tcp_offset)
            if (src_port in ports) == (dst_port in ports):
                continue  # not one of the relay's connections
            sign = 1 if src_port in ports else -1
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
    meta = {}
    if len(t):
        meta["t0"] = float(t[0])  # wall-clock time of the first packet, to align agent logs
        t -= t[0]
    return Trace(t, np.array(sizes), meta)


class PacketCapture:
    """Context manager around one tcpdump process.

        with PacketCapture(ports) as cap:
            run_the_agent()
        trace = cap.trace

    `ports` is the relay's source port range. Only connections leaving from
    that range are recorded.
    """

    def __init__(self, ports: PortRange, interface: str | None = None, settle: float = 1.0):
        self.interface = interface or default_interface()
        self.ports = ports
        self.bpf = ports.bpf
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
            # tcpdump only notices the signal when its next read returns, and
            # with a narrow filter on a now-quiet connection that can take
            # seconds. -U has already flushed every packet, so do not wait.
            self._proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        try:
            self.trace = parse_pcap(self._pcap, self.ports)
        finally:
            self._pcap.unlink(missing_ok=True)
