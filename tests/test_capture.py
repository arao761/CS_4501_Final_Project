import struct

import dpkt

from agentfp.capture import parse_pcap
from agentfp.collect import build_schedule
from agentfp.relay import PortRange
from agentfp.tasks import TASKS


def _ipv4_tcp(src_port, dst_port, ip_length):
    eth = bytes(12) + struct.pack("!H", 0x0800)
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, ip_length, 0, 0, 64, 6, 0, bytes(4), bytes(4))
    tcp = struct.pack("!HH", src_port, dst_port) + bytes(16)
    return eth + ip + tcp


def _ipv6_tcp(src_port, dst_port, payload_length):
    eth = bytes(12) + struct.pack("!H", 0x86DD)
    ip = struct.pack("!IHBB", 0x60000000, payload_length, 6, 64) + bytes(32)
    tcp = struct.pack("!HH", src_port, dst_port) + bytes(16)
    return eth + ip + tcp


def _write(path, packets):
    with open(path, "wb") as f:
        writer = dpkt.pcap.Writer(f)
        for ts, buf in packets:
            writer.writepkt(buf, ts=ts)


def test_direction_comes_from_the_relay_port_range(tmp_path):
    path = tmp_path / "x.pcap"
    _write(path, [(10.0, _ipv4_tcp(40005, 443, 600)),
                  (10.2, _ipv4_tcp(443, 40005, 1500)),
                  (10.3, _ipv6_tcp(443, 40006, 1000)),
                  (10.4, _ipv4_tcp(55555, 443, 900))])   # someone else's connection
    trace = parse_pcap(path, PortRange(40000, 40999))
    assert trace.size.tolist() == [600, -1500, -1040]
    assert trace.t[0] == 0 and abs(trace.t[1] - 0.2) < 1e-3


def test_offloaded_segments_are_split_into_mtu_packets(tmp_path):
    path = tmp_path / "x.pcap"
    _write(path, [(1.0, _ipv4_tcp(443, 40005, 4000))])
    trace = parse_pcap(path, PortRange(40000, 40999))
    assert trace.size.tolist() == [-1500, -1500, -1000]


def test_port_range_wraps():
    ports = PortRange(40000, 40002)
    assert [ports.take() for _ in range(4)] == [40000, 40001, 40002, 40000]
    assert 40001 in ports and 40003 not in ports


def test_schedule_spreads_each_task_across_the_collection():
    schedule = build_schedule(list(TASKS), runs=3, seed=1)
    assert len(schedule) == 3 * len(TASKS)
    for start in range(0, len(schedule), len(TASKS)):
        block = schedule[start:start + len(TASKS)]
        assert {task.name for task, _ in block} == {task.name for task in TASKS}


def test_every_category_has_several_sites():
    sites = {}
    for task in TASKS:
        sites.setdefault(task.category, set()).add(task.site)
    assert all(len(s) >= 3 for s in sites.values())
