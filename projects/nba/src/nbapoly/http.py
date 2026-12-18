"""JSON over HTTPS: patient with flaky servers, not with refusals.

Timeouts, dropped connections, transfers that break off in the middle of the
body, 429 and 5xx answers, and 2xx answers whose body is not JSON are retried
with a growing pause. A refusal is not: a host blocked by the network policy,
or any other 4xx answer, fails at once with the host named, because asking
again cannot change the outcome.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import requests

_TUNNEL_STATUS = re.compile(r"Tunnel connection failed: (\d{3})")
#: Longest server-requested pause that is honoured before the next attempt.
_MAX_RETRY_AFTER = 30.0
#: What ``requests`` raises when a connection cannot be made or stalls, and when one
#: breaks off while the body is being read (most likely on the largest answers: the
#: market list, a batch of books, a month of games, a game's summary).
RETRIED = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)


class HttpError(RuntimeError):
    """A request failed for good: retries are used up, or would be pointless."""

    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        #: HTTP status of the final answer, when there was one.
        self.status = status
        #: The start of that answer's body, for services that explain a refusal there.
        self.body = body


class BlockedHost(HttpError):
    """The network policy in front of this machine refused the destination."""


class JsonClient:
    """Send a request and decode the JSON body of the answer."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        timeout: float = 15.0,
        attempts: int = 3,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {attempts}")
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout
        self.attempts = attempts
        self.backoff = backoff
        self._sleep = sleep

    def get(self, url: str, params: Mapping[str, Any] | None = None) -> Any:
        return self._request("GET", url, params=params)

    def post(self, url: str, body: Any) -> Any:
        """POST ``body`` as JSON. Only for requests that are safe to repeat."""
        return self._request("POST", url, json=body)

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        host = urlsplit(url).hostname or url
        problem = "no attempt made"
        pause = 0.0
        for attempt in range(self.attempts):
            if attempt:
                self._sleep(max(pause, self.backoff * 2 ** (attempt - 1)))
            pause = 0.0
            try:
                response = self.session.request(method, url, timeout=self.timeout, **kwargs)
            except requests.exceptions.ProxyError as exc:
                status = _tunnel_status(exc)
                if status in (403, 407):
                    raise BlockedHost(
                        f"{host} is blocked by the network policy (proxy answered {status})",
                        status=status,
                    ) from exc
                problem = f"proxy error: {exc}"
                continue
            except RETRIED as exc:
                problem = f"{type(exc).__name__}: {exc}"
                continue

            status = response.status_code
            if status == 429 or status >= 500:
                problem = f"HTTP {status}"
                pause = _retry_after(response)
                continue
            if status >= 400:
                raise HttpError(
                    f"{host} answered HTTP {status} for {url}",
                    status=status,
                    body=str(getattr(response, "text", "") or "")[:500],
                )
            try:
                return response.json()
            except ValueError:
                # A body cut short can come with a 2xx status all the same.
                problem = f"HTTP {status} with a body that is not JSON"
                continue

        raise HttpError(f"{host} failed after {self.attempts} attempts: {problem}")


def _tunnel_status(exc: BaseException) -> int | None:
    """Status the proxy gave when it refused to open the connection, if any."""
    match = _TUNNEL_STATUS.search(str(exc))
    return int(match.group(1)) if match else None


def _retry_after(response: Any) -> float:
    """Seconds the server asked us to wait, capped; 0 when it did not say."""
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    try:
        return min(max(float(value), 0.0), _MAX_RETRY_AFTER)
    except (TypeError, ValueError):
        return 0.0
