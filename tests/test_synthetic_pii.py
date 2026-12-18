"""Synthetic PII tests. Values here are fake; never add real PII."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Config
from app.main import create_app
from app.redact import RedactionError, Redactor, aba_routing_ok, luhn_ok

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_NAMES = REPO_ROOT / "protected_terms.example.txt"

# Obviously fake identifiers. Several cards are well-known test PANs that pass Luhn.
FAKE_SSN = "123-45-6789"
FAKE_ITIN = "912-70-3456"
FAKE_EIN = "12-3456789"
FAKE_ROUTING = "021000021"
FAKE_ACCOUNT = "123456789012"
FAKE_CARD = "4111-1111-1111-1111"
FAKE_CARD_DIGITS = "4111111111111111"
FAKE_PERSON_1 = "Alex Example"
FAKE_PERSON_2 = "Jordan Sample"
FAKE_PERSON_3 = "Riley Demonstration"
FAKE_INSTITUTION = "Sampletown Medical Clinic"
FAKE_DOB = "03/15/1988"
FAKE_DIAGNOSIS = "diagnosed with example-asthma"
FAKE_MED = "prescribed sample-albuterol"

SYNTHETIC_DOCUMENT = f"""
Case note (synthetic, not real people):

{FAKE_PERSON_1} (SSN {FAKE_SSN}, ITIN {FAKE_ITIN}) visited {FAKE_INSTITUTION}.
Date of birth {FAKE_DOB}, age 38.

{FAKE_PERSON_2} was {FAKE_DIAGNOSIS} and {FAKE_MED}.
Employer identification {FAKE_EIN}.
Bank routing {FAKE_ROUTING} account {FAKE_ACCOUNT}.
Card {FAKE_CARD} / PAN {FAKE_CARD_DIGITS}.

Please also confirm {FAKE_PERSON_3}'s follow-up appointment at {FAKE_INSTITUTION}.
"""

RAW_FAKES = [
    FAKE_SSN,
    FAKE_ITIN,
    FAKE_EIN,
    FAKE_ROUTING,
    FAKE_ACCOUNT,
    FAKE_CARD,
    FAKE_CARD_DIGITS,
    FAKE_PERSON_1,
    FAKE_PERSON_2,
    FAKE_PERSON_3,
    FAKE_INSTITUTION,
    FAKE_DOB,
]


@pytest.fixture(scope="session")
def redactor() -> Redactor:
    return Redactor(protected_terms_file=str(EXAMPLE_NAMES), spacy_model="en_core_web_sm")


def _test_config(**overrides: Any) -> Config:
    values = dict(
        host="127.0.0.1",
        port=18080,
        gemini_api_key="test-not-a-real-key",
        gemini_upstream="https://generativelanguage.googleapis.com/v1beta/openai",
        proxy_model_id="gemini-2.0-flash",
        protected_terms_file=str(EXAMPLE_NAMES),
        audit_log_path="",
        debug_redaction=False,
        debug_dump_dir="/tmp/redaction-debug-tests",
        spacy_model="en_core_web_sm",
        upstream_timeout_s=5.0,
    )
    values.update(overrides)
    return Config(**values)


class StubUpstream:
    """httpx-shaped async client that records calls and never hits the network."""

    def __init__(self, response: httpx.Response | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._response = response
        self.closed = False

    def build_request(self, method: str, url: str, json: Any = None, headers: Any = None) -> httpx.Request:
        self.calls.append({"method": method, "url": str(url), "json": json, "headers": headers})
        return httpx.Request(method, url, json=json, headers=headers)

    async def send(self, request: httpx.Request, stream: bool = False) -> httpx.Response:
        if self._response is None:
            raise AssertionError("upstream send() was called unexpectedly")
        return self._response

    async def aclose(self) -> None:
        self.closed = True


def _json_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        headers={"content-type": "application/json"},
        content=json.dumps(payload).encode("utf-8"),
        request=httpx.Request("POST", "https://example.invalid/chat/completions"),
    )


def _sse_response(chunks: list[bytes]) -> httpx.Response:
    async def stream() -> Any:
        for chunk in chunks:
            yield chunk

    # httpx.Response with stream=aiter_bytes override via a simple wrapper
    class StreamResponse(httpx.Response):
        async def aiter_bytes(self, chunk_size: int | None = None):
            for chunk in chunks:
                yield chunk

        async def aread(self) -> bytes:
            return b"".join(chunks)

        async def aclose(self) -> None:
            return None

    return StreamResponse(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content=b"".join(chunks),
        request=httpx.Request("POST", "https://example.invalid/chat/completions"),
    )


def test_luhn_and_routing_helpers() -> None:
    assert luhn_ok("4111111111111111")
    assert luhn_ok("5555555555554444")
    assert not luhn_ok("4111111111111112")
    assert not luhn_ok("123456789")
    assert aba_routing_ok("021000021")
    assert not aba_routing_ok("021000022")


def test_synthetic_document_redacts_all_fake_pii(redactor: Redactor) -> None:
    redacted, counts = redactor.redact_text(SYNTHETIC_DOCUMENT)

    for raw in RAW_FAKES:
        assert raw not in redacted, f"raw value still present: {raw!r}\n{redacted}"

    # Re-check names and school explicitly (case-insensitive leftovers).
    lowered = redacted.lower()
    assert "alex example" not in lowered
    assert "jordan sample" not in lowered
    assert "riley demonstration" not in lowered
    assert "sampletown medical clinic" not in lowered
    assert FAKE_SSN not in redacted
    assert FAKE_ITIN not in redacted
    assert FAKE_EIN not in redacted
    assert FAKE_ROUTING not in redacted
    assert FAKE_ACCOUNT not in redacted
    assert FAKE_CARD not in redacted
    assert FAKE_CARD_DIGITS not in redacted
    assert FAKE_DOB not in redacted
    assert "example-asthma" not in lowered
    assert "sample-albuterol" not in lowered

    assert "[SSN]" in redacted
    assert "[ITIN]" in redacted
    assert "[EIN]" in redacted
    assert "[ROUTING]" in redacted
    assert "[ACCOUNT]" in redacted
    assert "[CARD]" in redacted
    assert "[PROTECTED_1]" in redacted
    assert "[PROTECTED_2]" in redacted
    assert "[PROTECTED_3]" in redacted
    assert "[DOB]" in redacted
    assert "[INSTITUTION]" in redacted
    assert "[MEDICAL]" in redacted

    assert counts.get("SSN", 0) >= 1
    assert counts.get("ITIN", 0) >= 1
    assert counts.get("EIN", 0) >= 1
    assert counts.get("ROUTING", 0) >= 1
    assert counts.get("ACCOUNT", 0) >= 1
    assert counts.get("CARD", 0) >= 1
    assert counts.get("PROTECTED", 0) >= 3


def test_protected_placeholders_are_stable(redactor: Redactor) -> None:
    first, _ = redactor.redact_text(f"{FAKE_PERSON_2} and {FAKE_PERSON_1}")
    second, _ = redactor.redact_text(f"{FAKE_PERSON_1} then {FAKE_PERSON_2}")
    assert "[PROTECTED_1]" in first and "[PROTECTED_2]" in first
    assert "[PROTECTED_1]" in second and "[PROTECTED_2]" in second
    # File order: Alex Example is first → PROTECTED_1 regardless of mention order.
    assert first.index("[PROTECTED_2]") < first.index("[PROTECTED_1]")
    assert second.index("[PROTECTED_1]") < second.index("[PROTECTED_2]")


def test_redact_chat_request_walks_string_and_parts(redactor: Redactor) -> None:
    body = {
        "model": "gemini-2.0-flash",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": f"Never echo SSNs like {FAKE_SSN}."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Review {FAKE_PERSON_1} account status."},
                    {"type": "text", "text": f"Card {FAKE_CARD_DIGITS}"},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": json.dumps({"ssn": FAKE_SSN, "name": FAKE_PERSON_2}),
                        },
                    }
                ],
            },
            {"role": "tool", "content": f"ITIN {FAKE_ITIN} routing {FAKE_ROUTING}"},
        ],
    }
    redacted, counts = redactor.redact_chat_request(body)
    dumped = json.dumps(redacted)
    assert FAKE_SSN not in dumped
    assert FAKE_PERSON_1 not in dumped
    assert FAKE_PERSON_2 not in dumped
    assert FAKE_CARD_DIGITS not in dumped
    assert FAKE_ITIN not in dumped
    assert FAKE_ROUTING not in dumped
    assert "[SSN]" in dumped
    assert "[PROTECTED_1]" in dumped
    assert "[PROTECTED_2]" in dumped
    assert "[CARD]" in dumped
    assert "[ITIN]" in dumped
    assert "[ROUTING]" in dumped
    assert redacted["model"] == "gemini-2.0-flash"
    assert redacted["temperature"] == 0.2
    assert counts.get("SSN", 0) >= 1
    assert counts.get("PROTECTED", 0) >= 2


def test_missing_protected_terms_file_fails_closed(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.txt"
    with pytest.raises(RedactionError):
        Redactor(protected_terms_file=str(missing), spacy_model="en_core_web_sm")


def test_presidio_init_failure_is_redaction_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self):  # noqa: ANN001
        raise RuntimeError("spaCy model missing")

    monkeypatch.setattr(
        "app.redact.NlpEngineProvider.create_engine",
        boom,
    )
    with pytest.raises(RedactionError, match="Presidio/spaCy"):
        Redactor(protected_terms_file=str(EXAMPLE_NAMES), spacy_model="en_core_web_sm")


@pytest.fixture
def proxy_client(tmp_path: Path) -> tuple[TestClient, StubUpstream]:
    dump_dir = tmp_path / "debug"
    config = _test_config(debug_redaction=True, debug_dump_dir=str(dump_dir))
    app = create_app(config)
    stub = StubUpstream(
        _json_response({"id": "cmpl-test", "object": "chat.completion", "choices": []})
    )
    with TestClient(app) as client:
        app.state.http_client = stub
        yield client, stub


def test_healthz_has_no_secrets(proxy_client: tuple[TestClient, StubUpstream]) -> None:
    client, _ = proxy_client
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    dumped = json.dumps(body)
    assert "test-not-a-real-key" not in dumped
    assert "GEMINI" not in dumped
    assert FAKE_PERSON_1 not in dumped


def test_models_lists_configured_id(proxy_client: tuple[TestClient, StubUpstream]) -> None:
    client, _ = proxy_client
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()["data"]
    assert any(item["id"] == "gemini-2.0-flash" for item in data)


def test_chat_completions_redacts_then_forwards(
    proxy_client: tuple[TestClient, StubUpstream],
) -> None:
    client, stub = proxy_client
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-2.0-flash",
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": f"{FAKE_PERSON_1} SSN {FAKE_SSN} card {FAKE_CARD}",
                }
            ],
        },
    )
    assert response.status_code == 200
    assert len(stub.calls) == 1
    outbound = stub.calls[0]["json"]
    outbound_text = json.dumps(outbound)
    assert FAKE_SSN not in outbound_text
    assert FAKE_CARD not in outbound_text
    assert FAKE_PERSON_1 not in outbound_text
    assert "[SSN]" in outbound_text
    assert "[CARD]" in outbound_text
    assert "[PROTECTED_1]" in outbound_text
    assert outbound["model"] == "gemini-2.0-flash"
    assert outbound["temperature"] == 0.1
    auth = stub.calls[0]["headers"]["Authorization"]
    assert auth == "Bearer test-not-a-real-key"


def test_redaction_failure_returns_error_and_does_not_call_upstream() -> None:
    app = create_app(_test_config())
    stub = StubUpstream(response=None)
    with TestClient(app) as client:
        app.state.http_client = stub

        def boom(_body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
            raise RedactionError("simulated analyzer failure")

        app.state.redactor.redact_chat_request = boom  # type: ignore[method-assign]
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.0-flash",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["type"] == "redaction_error"
    assert "not forwarded" in body["error"]["message"].lower()
    assert stub.calls == []


def test_engine_not_ready_does_not_call_upstream() -> None:
    app = create_app(_test_config())
    stub = StubUpstream(response=None)
    with TestClient(app) as client:
        app.state.http_client = stub
        app.state.redaction_ready = False
        app.state.redactor = None
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-2.0-flash", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 500
    assert stub.calls == []


def test_debug_dump_is_already_redacted(tmp_path: Path) -> None:
    dump_dir = tmp_path / "dumps"
    app = create_app(_test_config(debug_redaction=True, debug_dump_dir=str(dump_dir)))
    stub = StubUpstream(_json_response({"id": "x", "choices": []}))
    with TestClient(app) as client:
        app.state.http_client = stub
        response = client.post(
            "/v1/chat/completions",
            headers={"x-request-id": "debug-req-1"},
            json={
                "model": "gemini-2.0-flash",
                "messages": [{"role": "user", "content": f"SSN {FAKE_SSN} for {FAKE_PERSON_1}"}],
            },
        )
    assert response.status_code == 200
    dump_path = dump_dir / "debug-req-1.json"
    assert dump_path.is_file()
    dumped = dump_path.read_text(encoding="utf-8")
    assert FAKE_SSN not in dumped
    assert FAKE_PERSON_1 not in dumped
    assert "[SSN]" in dumped
    assert "[PROTECTED_1]" in dumped
    assert "Already-redacted" in dumped


def test_streaming_relays_sse_after_redaction(tmp_path: Path) -> None:
    chunks = [
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    app = create_app(_test_config())
    stub = StubUpstream(_sse_response(chunks))
    with TestClient(app) as client:
        app.state.http_client = stub
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "gemini-2.0-flash",
                "stream": True,
                "messages": [{"role": "user", "content": f"SSN {FAKE_SSN}"}],
            },
        ) as response:
            assert response.status_code == 200
            body = b"".join(response.iter_bytes())
    assert b"data: [DONE]" in body
    assert FAKE_SSN not in json.dumps(stub.calls[0]["json"])
    assert "[SSN]" in json.dumps(stub.calls[0]["json"])


def test_unexpected_exception_during_redaction_does_not_forward() -> None:
    app = create_app(_test_config())
    stub = StubUpstream(response=None)
    with TestClient(app) as client:
        app.state.http_client = stub
        app.state.redactor.redact_chat_request = MagicMock(side_effect=RuntimeError("boom"))
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 500
    assert stub.calls == []
    assert "not forwarded" in response.json()["error"]["message"].lower()


def test_oversized_request_rejected_without_upstream_call() -> None:
    app = create_app(_test_config(max_request_bytes=128))
    stub = StubUpstream(response=None)
    with TestClient(app) as client:
        app.state.http_client = stub
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-2.0-flash", "messages": [{"role": "user", "content": "x" * 256}]},
        )
    assert response.status_code == 413
    assert stub.calls == []
