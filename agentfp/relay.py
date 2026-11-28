"""A local SOCKS5 relay whose only job is to make the agent's traffic findable.

The browser (or tor) connects to this relay on loopback, and the relay opens
the real connection from a source port inside a reserved range. A capture
filter on that port range then picks out the agent's packets on the physical
interface and nothing else from the machine, without needing root or a
separate network namespace.

The relay copies bytes and nothing more. It does not look at, delay or log
what passes through it.
"""

from __future__ import annotations

import argparse
import asyncio
import errno
import ipaddress
import socket
import struct
import threading

SOCKS_VERSION = 5
CMD_CONNECT = 1
ATYP_IPV4, ATYP_DOMAIN, ATYP_IPV6 = 1, 3, 4
REPLY_OK = b"\x05\x00\x00\x01" + bytes(6)
REPLY_FAIL = b"\x05\x05\x00\x01" + bytes(6)
COPY_CHUNK = 65536
CONNECT_TIMEOUT = 4.0  # seconds per address
MAX_ADDRESSES = 4


class PortRange:
    """Hands out source ports from [low, high], wrapping around."""

    def __init__(self, low: int, high: int):
        if not 1024 <= low <= high <= 65535:
            raise ValueError(f"bad port range {low}-{high}")
        self.low, self.high = low, high
        self._next = low

    def __len__(self) -> int:
        return self.high - self.low + 1

    def take(self) -> int:
        port = self._next
        self._next = self.low if port == self.high else port + 1
        return port

    def __contains__(self, port: int) -> bool:
        return self.low <= port <= self.high

    @property
    def bpf(self) -> str:
        return f"tcp portrange {self.low}-{self.high}"


class Relay:
    def __init__(self, listen_port: int, ports: PortRange, host: str = "127.0.0.1"):
        self.host = host
        self.listen_port = listen_port
        self.ports = ports
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, self.listen_port)

    async def stop(self) -> None:
        if self._server:
            self._server.close()
        # Idle keep-alive connections would otherwise hold the relay open.
        for task in list(self._connections):
            task.cancel()
        await asyncio.gather(*list(self._connections), return_exceptions=True)

    async def _read_target(self, reader, writer) -> tuple[str, int] | None:
        version, n_methods = await reader.readexactly(2)
        await reader.readexactly(n_methods)
        if version != SOCKS_VERSION:
            return None
        writer.write(b"\x05\x00")  # no authentication

        version, command, _, atyp = await reader.readexactly(4)
        if atyp == ATYP_IPV4:
            host = str(ipaddress.IPv4Address(await reader.readexactly(4)))
        elif atyp == ATYP_DOMAIN:
            length = (await reader.readexactly(1))[0]
            host = (await reader.readexactly(length)).decode("idna")
        elif atyp == ATYP_IPV6:
            host = str(ipaddress.IPv6Address(await reader.readexactly(16)))
        else:
            return None
        port = struct.unpack("!H", await reader.readexactly(2))[0]
        return (host, port) if command == CMD_CONNECT else None

    async def _connect_out(self, host: str, port: int) -> socket.socket:
        """Connect to the target from the next free port in the range."""
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)

        last_error: OSError = OSError(errno.EHOSTUNREACH, f"no address for {host}")
        # Fall through the address list the way a browser would: a host can
        # publish an address (or a whole address family) that is unreachable
        # from the current network.
        for family, _type, _proto, _name, address in infos[:MAX_ADDRESSES]:
            try:
                return await asyncio.wait_for(
                    self._connect_from_range(family, address), CONNECT_TIMEOUT)
            except asyncio.TimeoutError:
                last_error = OSError(errno.ETIMEDOUT, f"connect to {host} timed out")
            except OSError as e:
                last_error = e
        raise last_error

    async def _connect_from_range(self, family: int, address: tuple) -> socket.socket:
        loop = asyncio.get_running_loop()
        any_address = "::" if family == socket.AF_INET6 else "0.0.0.0"
        for _ in range(len(self.ports)):
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                sock.bind((any_address, self.ports.take()))
            except OSError as e:
                sock.close()
                # a port still held by a closing connection is not an error,
                # just move on to the next one
                if e.errno in (errno.EADDRINUSE, errno.EADDRNOTAVAIL):
                    continue
                raise
            try:
                await loop.sock_connect(sock, address)
                return sock
            except BaseException:
                sock.close()
                raise
        raise OSError(errno.EADDRINUSE, "no free port in relay range")

    async def _handle(self, reader, writer) -> None:
        task = asyncio.current_task()
        self._connections.add(task)
        task.add_done_callback(self._connections.discard)
        upstream_writer = None
        try:
            target = await self._read_target(reader, writer)
            if target is None:
                writer.write(REPLY_FAIL)
                return
            try:
                sock = await self._connect_out(*target)
            except OSError:
                writer.write(REPLY_FAIL)
                return
            upstream_reader, upstream_writer = await asyncio.open_connection(sock=sock)
            writer.write(REPLY_OK)
            await writer.drain()
            await asyncio.gather(
                _pipe(reader, upstream_writer),
                _pipe(upstream_reader, writer),
            )
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            for w in (writer, upstream_writer):
                if w is not None:
                    w.close()


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(COPY_CHUNK):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        # half-close so the other direction can finish on its own
        if writer.can_write_eof():
            try:
                writer.write_eof()
            except OSError:
                pass


class RelayThread:
    """Runs a relay on its own event loop so synchronous code can use it."""

    def __init__(self, listen_port: int, ports: PortRange):
        self.relay = Relay(listen_port, ports)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"socks5://127.0.0.1:{self.relay.listen_port}"

    def __enter__(self) -> "RelayThread":
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self.relay.start(), self._loop).result(timeout=5)
        return self

    def __exit__(self, *exc) -> None:
        asyncio.run_coroutine_threadsafe(self.relay.stop(), self._loop).result(timeout=5)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description="run the capture relay on its own")
    parser.add_argument("--listen", type=int, default=1080)
    parser.add_argument("--ports", default="40000-40499", help="source port range, low-high")
    args = parser.parse_args()
    low, high = map(int, args.ports.split("-"))

    async def serve() -> None:
        relay = Relay(args.listen, PortRange(low, high))
        await relay.start()
        print(f"relay on socks5://127.0.0.1:{args.listen}, outbound ports {low}-{high}")
        await asyncio.Event().wait()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
