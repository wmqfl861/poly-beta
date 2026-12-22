import pytest
import requests
from fakes import FakeResponse, FakeSession, tunnel_refused

from nbapoly import BlockedHost, HttpError, JsonClient

URL = "https://example.test/markets"


def client(session: FakeSession, **kwargs) -> tuple[JsonClient, list[float]]:
    pauses: list[float] = []
    return JsonClient(session, sleep=pauses.append, **kwargs), pauses


def test_returns_the_decoded_body():
    session = FakeSession(FakeResponse(200, [{"slug": "a"}]))
    http, pauses = client(session, timeout=7.0)
    assert http.get(URL, {"limit": 5}) == [{"slug": "a"}]
    assert session.calls == [("GET", URL, {"params": {"limit": 5}, "timeout": 7.0})]
    assert pauses == []


def test_post_sends_the_body_as_json_and_retries_like_get():
    session = FakeSession(FakeResponse(503), FakeResponse(200, [{"asset_id": "1"}]))
    http, pauses = client(session)
    assert http.post(URL, [{"token_id": "1"}]) == [{"asset_id": "1"}]
    assert session.calls[-1] == ("POST", URL, {"json": [{"token_id": "1"}], "timeout": 15.0})
    assert pauses == [1.0]


def test_server_errors_are_retried_with_a_growing_pause():
    session = FakeSession(FakeResponse(503), FakeResponse(500), FakeResponse(200, {"ok": True}))
    http, pauses = client(session, backoff=1.0)
    assert http.get(URL) == {"ok": True}
    assert pauses == [1.0, 2.0]


def test_rate_limit_waits_as_long_as_the_server_asks():
    session = FakeSession(FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200, []))
    http, pauses = client(session)
    assert http.get(URL) == []
    assert pauses == [7.0]


def test_absurd_retry_after_is_capped():
    session = FakeSession(
        FakeResponse(429, headers={"Retry-After": "86400"}), FakeResponse(200, [])
    )
    http, pauses = client(session)
    http.get(URL)
    assert pauses == [30.0]


def test_dropped_connections_and_timeouts_are_retried():
    session = FakeSession(
        requests.exceptions.ConnectionError("reset"),
        requests.exceptions.ReadTimeout("slow"),
        FakeResponse(200, {"ok": True}),
    )
    http, pauses = client(session)
    assert http.get(URL) == {"ok": True}
    assert len(session.calls) == 3


def test_gives_up_after_the_last_attempt():
    session = FakeSession(*[FakeResponse(502)] * 3)
    http, pauses = client(session, attempts=3)
    with pytest.raises(HttpError, match="example.test failed after 3 attempts: HTTP 502") as caught:
        http.get(URL)
    assert not isinstance(caught.value, BlockedHost)
    assert len(session.calls) == 3
    assert pauses == [1.0, 2.0]


@pytest.mark.parametrize("status", [403, 407])
def test_host_blocked_by_the_network_policy_is_never_asked_twice(status):
    session = FakeSession(tunnel_refused(status), FakeResponse(200, {}))
    http, pauses = client(session)
    with pytest.raises(
        BlockedHost, match="example.test is blocked by the network policy"
    ) as caught:
        http.get(URL)
    assert caught.value.status == status
    assert len(session.calls) == 1
    assert pauses == []


def test_busy_proxy_is_retried():
    # 503 on the tunnel means the proxy was busy, not that the host is refused.
    # The URL in the message contains "403" and must not be mistaken for a status.
    session = FakeSession(tunnel_refused(503), FakeResponse(200, {"ok": True}))
    http, pauses = client(session)
    assert http.get(URL) == {"ok": True}
    assert len(session.calls) == 2


@pytest.mark.parametrize("status", [400, 403, 404, 422])
def test_client_errors_fail_at_once_with_the_status(status):
    session = FakeSession(FakeResponse(status), FakeResponse(200, {}))
    http, pauses = client(session)
    with pytest.raises(HttpError, match=f"HTTP {status}") as caught:
        http.get(URL)
    assert caught.value.status == status
    assert not isinstance(caught.value, BlockedHost)
    assert len(session.calls) == 1


def test_a_refusal_keeps_the_start_of_its_body():
    refusal = FakeResponse(400)
    refusal.text = '{"error": {"code": "1301", "message": "' + "x" * 1000 + '"}}'
    http, _ = client(FakeSession(refusal))
    with pytest.raises(HttpError) as caught:
        http.post(URL, {})
    assert caught.value.body.startswith('{"error": {"code": "1301"')
    assert len(caught.value.body) == 500


def test_body_that_is_not_json_is_asked_for_again_and_then_an_error():
    session = FakeSession(FakeResponse(200, ValueError("Expecting value")), FakeResponse(200, []))
    http, pauses = client(session)
    assert http.get(URL) == [] and pauses == [1.0]
    session = FakeSession(*[FakeResponse(200, ValueError("Expecting value"))] * 3)
    http, _ = client(session)
    with pytest.raises(HttpError, match="after 3 attempts: HTTP 200 with a body that is not JSON"):
        http.get(URL)
    assert len(session.calls) == 3


BROKEN_OFF = [
    requests.exceptions.ChunkedEncodingError(
        "('Connection broken: IncompleteRead(1024 bytes read, 2048 more expected)')"
    ),
    requests.exceptions.ContentDecodingError("Received response with content-encoding: gzip"),
]


@pytest.mark.parametrize("broken", BROKEN_OFF, ids=lambda exc: type(exc).__name__)
def test_a_transfer_that_breaks_off_in_the_body_is_retried(broken):
    session = FakeSession(broken, broken, FakeResponse(200, {"ok": True}))
    http, pauses = client(session)
    assert http.post(URL, [{"token_id": "1"}]) == {"ok": True}
    assert len(session.calls) == 3 and pauses == [1.0, 2.0]
    session = FakeSession(*[broken] * 3)
    http, _ = client(session)
    with pytest.raises(HttpError, match=f"failed after 3 attempts: {type(broken).__name__}"):
        http.get(URL)
    assert len(session.calls) == 3


def test_at_least_one_attempt_is_required():
    with pytest.raises(ValueError):
        JsonClient(FakeSession(), attempts=0)
