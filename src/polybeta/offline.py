"""A pytest plugin that ``poly test`` loads: no test reaches the internet.

The projects' tests use made-up data, but some code under test still asks a public
site for what is missing and carries on without it. Here such a request fails at once,
on any machine alike, and urllib3 does not wait between its retries (England's tests
spent six minutes on those waits and nine seconds working). Connections to this
machine, which a few tests make, go through.
"""

from __future__ import annotations

import socket

import pytest
from urllib3.util.retry import Retry

_LOCAL = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})


def _host(address: object) -> object:
    return address[0] if isinstance(address, tuple) and address else None


@pytest.fixture(autouse=True, scope="session")
def _no_internet():
    connect, lookup = socket.socket.connect, socket.getaddrinfo

    def guarded_connect(self, address):
        host = _host(address)
        if host is not None and host not in _LOCAL:
            raise ConnectionRefusedError(f"测试不联网：{host}")
        return connect(self, address)

    def guarded_lookup(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name is not None and name not in _LOCAL:
            raise socket.gaierror(f"测试不联网：{name}")
        return lookup(host, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            patch.delenv(name, raising=False)
            patch.delenv(name.lower(), raising=False)
        patch.setattr(socket.socket, "connect", guarded_connect)
        patch.setattr(socket, "getaddrinfo", guarded_lookup)
        patch.setattr(Retry, "sleep", lambda self, response=None: None)
        yield
