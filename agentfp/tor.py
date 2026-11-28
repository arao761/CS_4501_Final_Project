"""A private tor client for the Tor condition.

tor is told to reach its guard through our relay (`Socks5Proxy`), so the
tor-to-guard connection leaves from the relay's source port range. That is the
leg a local observer sees, and it is the only thing the capture records.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import tempfile
import time

BASE_TOR_SOCKS = 19050
BASE_TOR_CONTROL = 19150
BOOTSTRAP_TIMEOUT = 180


class TorProcess:
    def __init__(self, index: int, upstream_socks_port: int):
        self.socks_port = BASE_TOR_SOCKS + index
        self.control_port = BASE_TOR_CONTROL + index
        self.upstream = upstream_socks_port
        self._data_dir = tempfile.mkdtemp(prefix="agentfp-tor-")
        self._proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"socks5://127.0.0.1:{self.socks_port}"

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["tor",
             "--SocksPort", str(self.socks_port),
             "--ControlPort", str(self.control_port),
             "--CookieAuthentication", "0",
             "--Socks5Proxy", f"127.0.0.1:{self.upstream}",
             "--DataDirectory", self._data_dir,
             "--Log", "notice stdout"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        deadline = time.time() + BOOTSTRAP_TIMEOUT
        while time.time() < deadline:
            line = self._proc.stdout.readline()
            if "Bootstrapped 100%" in line:
                return
            if not line and self._proc.poll() is not None:
                break
        self.stop()
        raise RuntimeError("tor did not finish bootstrapping")

    def new_circuit(self) -> None:
        """Ask tor for fresh circuits so runs do not share an exit."""
        with socket.create_connection(("127.0.0.1", self.control_port), timeout=5) as s:
            s.sendall(b'AUTHENTICATE ""\r\nSIGNAL NEWNYM\r\nQUIT\r\n')
            s.recv(256)
        time.sleep(1)

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        shutil.rmtree(self._data_dir, ignore_errors=True)
