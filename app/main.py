"""OpenAI-compatible redaction proxy. Redact locally, then forward to an OpenAI-compatible upstream."""

from __future__ import annotations

import json
import logging
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app import __version__
from app.config import Config
from app.redact import RedactionError, Redactor

LOGGER = logging.getLogger("redaction_proxy")

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )


def _audit(config: Config, record: dict[str, Any]) -> None:
    line = json.dumps(record, separators=(",", ":"), default=str)
    LOGGER.info("audit %s", line)
    if not config.audit_log_path:
        return
    path = Path(config.audit_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _debug_dump(config: Config, request_id: str, payload: dict[str, Any], counts: dict[str, int]) -> None:
    if not config.debug_redaction:
        return
    dump_dir = Path(config.debug_dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    target = dump_dir / f"{request_id}.json"
    body = {
        "request_id": request_id,
        "ts": _utc_now(),
        "note": "Already-redacted outbound payload only. Pre-redaction text is never written.",
        "entity_counts": counts,
        "outbound": payload,
    }
    target.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")


def _error_payload(message: str, error_type: str, code: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "code": code}}


def _fail_closed(message: str, code: str = "redaction_failed") -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=_error_payload(message, "redaction_error", code),
    )


def _request_id(request: Request) -> str:
    incoming = request.headers.get("x-request-id", "").strip()
    if incoming and all(ch.isalnum() or ch in "-_" for ch in incoming) and len(incoming) <= 80:
        return incoming
    return uuid.uuid4().hex


def _models_body(config: Config) -> dict[str, Any]:
    data = []
    for mid in config.allowed_model_ids():
        owned = "openrouter" if mid.startswith("google/") or mid.startswith("openrouter/") else "google"
        data.append({"id": mid, "object": "model", "created": 0, "owned_by": owned})
    return {"object": "list", "data": data}


class UpstreamRouteError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "invalid_model") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def resolve_upstream(model: str | None, config: Config) -> tuple[str, str, str]:
    """Return (url, api_key, resolved_model). Redaction must already have succeeded.

    Default (missing/blank model) stays PROXY_MODEL_ID. Unknown models are rejected
    so the proxy never forwards unlisted model IDs.
    """
    requested = (model or "").strip() or config.proxy_model_id
    allowed = set(config.allowed_model_ids())
    if requested not in allowed:
        raise UpstreamRouteError(f"Model is not enabled on this proxy: {requested}")
    is_openrouter = requested.startswith("google/") or requested.startswith("openrouter/")
    if is_openrouter:
        if not config.openrouter_api_key:
            raise UpstreamRouteError(
                "OpenRouter is not configured on this proxy; request was not forwarded.",
                status_code=503,
                code="proxy_not_configured",
            )
        return config.openrouter_chat_completions_url, config.openrouter_api_key, requested
    if not config.gemini_api_key:
        raise UpstreamRouteError(
            "Upstream API key is not configured; request was not forwarded.",
            status_code=503,
            code="proxy_not_configured",
        )
    return config.chat_completions_url, config.gemini_api_key, requested


def create_app(config: Config | None = None) -> FastAPI:
    configure_logging()
    resolved = config or Config.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.config = resolved
        app.state.redactor = None
        app.state.redaction_ready = False
        timeout = httpx.Timeout(
            resolved.upstream_timeout_s,
            connect=10.0,
        )
        app.state.http_client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        try:
            app.state.redactor = Redactor(
                protected_terms_file=resolved.protected_terms_file,
                spacy_model=resolved.spacy_model,
            )
            app.state.redaction_ready = True
            LOGGER.info("redaction engine ready (model=%s)", resolved.spacy_model)
        except Exception:
            LOGGER.exception("redaction engine failed to initialize; chat completions will fail closed")
            app.state.redaction_ready = False
        yield
        await app.state.http_client.aclose()

    app = FastAPI(
        title="Local redaction proxy",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "redaction_ready": bool(getattr(app.state, "redaction_ready", False)),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return _models_body(app.state.config)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        request_id = _request_id(request)
        config: Config = app.state.config

        if not getattr(app.state, "redaction_ready", False) or app.state.redactor is None:
            _audit(
                config,
                {
                    "event": "redaction_failed",
                    "request_id": request_id,
                    "reason": "engine_not_ready",
                    "ts": _utc_now(),
                },
            )
            return _fail_closed(
                "Redaction engine is not ready; request was not forwarded.",
                code="redaction_unavailable",
            )

        raw_bytes = await request.body()
        if len(raw_bytes) > config.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content=_error_payload("Request body exceeds MAX_REQUEST_BYTES.", "invalid_request_error", "payload_too_large"),
            )
        try:
            body = json.loads(raw_bytes)
        except Exception:
            return JSONResponse(
                status_code=400,
                content=_error_payload("Request body must be JSON.", "invalid_request_error", "invalid_json"),
            )

        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content=_error_payload(
                    "Request body must be a JSON object.",
                    "invalid_request_error",
                    "invalid_body",
                ),
            )

        stream = bool(body.get("stream", False))
        try:
            redacted, counts = app.state.redactor.redact_chat_request(body)
        except RedactionError:
            LOGGER.exception("redaction failed request_id=%s", request_id)
            _audit(
                config,
                {
                    "event": "redaction_failed",
                    "request_id": request_id,
                    "error_type": "RedactionError",
                    "ts": _utc_now(),
                },
            )
            return _fail_closed("Redaction failed; request was not forwarded.")
        except Exception:
            LOGGER.exception("redaction failed request_id=%s", request_id)
            _audit(
                config,
                {
                    "event": "redaction_failed",
                    "request_id": request_id,
                    "error_type": "unexpected",
                    "ts": _utc_now(),
                },
            )
            return _fail_closed("Redaction failed; request was not forwarded.")

        _audit(
            config,
            {
                "event": "redaction",
                "request_id": request_id,
                "path": "/v1/chat/completions",
                "stream": stream,
                "entity_counts": counts,
                "total_redactions": sum(counts.values()),
                "model": redacted.get("model") if isinstance(redacted.get("model"), str) else None,
                "ts": _utc_now(),
            },
        )
        try:
            _debug_dump(config, request_id, redacted, counts)
        except Exception:
            LOGGER.exception("debug dump failed request_id=%s", request_id)
            return _fail_closed("Debug dump failed; request was not forwarded.")

        raw_model = redacted.get("model") if isinstance(redacted.get("model"), str) else None
        try:
            upstream_url, upstream_key, resolved_model = resolve_upstream(raw_model, config)
        except UpstreamRouteError as exc:
            _audit(
                config,
                {
                    "event": "upstream_rejected",
                    "request_id": request_id,
                    "reason": exc.code,
                    "model": raw_model,
                    "ts": _utc_now(),
                },
            )
            if exc.code == "proxy_not_configured":
                return _fail_closed(exc.message, code=exc.code)
            return JSONResponse(
                status_code=exc.status_code,
                content=_error_payload(exc.message, "invalid_request_error", exc.code),
            )

        if isinstance(redacted, dict):
            redacted["model"] = resolved_model

        headers = {
            "Authorization": f"Bearer {upstream_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        client: httpx.AsyncClient = app.state.http_client
        try:
            upstream_request = client.build_request(
                "POST",
                upstream_url,
                json=redacted,
                headers=headers,
            )
            upstream = await client.send(upstream_request, stream=True)
        except Exception:
            LOGGER.exception("upstream connect failed request_id=%s", request_id)
            return JSONResponse(
                status_code=502,
                content=_error_payload(
                    "Upstream request failed after redaction.",
                    "upstream_error",
                    "upstream_unreachable",
                ),
            )

        if stream and upstream.status_code == 200:
            return _stream_upstream(upstream, request_id)

        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
        return Response(
            content=content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
            headers={"x-request-id": request_id},
        )


    @app.post("/redact")
    async def redact_text(request: Request) -> Response:
        """Local redaction only. Never forwards to any upstream."""
        request_id = _request_id(request)
        config: Config = app.state.config

        if not getattr(app.state, "redaction_ready", False) or app.state.redactor is None:
            _audit(
                config,
                {
                    "event": "redaction_failed",
                    "request_id": request_id,
                    "path": "/redact",
                    "reason": "engine_not_ready",
                    "ts": _utc_now(),
                },
            )
            return _fail_closed(
                "Redaction engine is not ready; text was not returned.",
                code="redaction_unavailable",
            )

        raw_bytes = await request.body()
        if len(raw_bytes) > config.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content=_error_payload("Request body exceeds MAX_REQUEST_BYTES.", "invalid_request_error", "payload_too_large"),
            )
        try:
            body = json.loads(raw_bytes)
        except Exception:
            return JSONResponse(
                status_code=400,
                content=_error_payload("Request body must be JSON.", "invalid_request_error", "invalid_json"),
            )

        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            return JSONResponse(
                status_code=400,
                content=_error_payload(
                    "Request body must be a JSON object with a string 'text' field.",
                    "invalid_request_error",
                    "invalid_body",
                ),
            )

        try:
            redacted, counts = app.state.redactor.redact_text(body["text"])
        except RedactionError:
            LOGGER.exception("redaction failed request_id=%s path=/redact", request_id)
            _audit(
                config,
                {
                    "event": "redaction_failed",
                    "request_id": request_id,
                    "path": "/redact",
                    "error_type": "RedactionError",
                    "ts": _utc_now(),
                },
            )
            return _fail_closed("Redaction failed; text was not returned.")
        except Exception:
            LOGGER.exception("redaction failed request_id=%s path=/redact", request_id)
            _audit(
                config,
                {
                    "event": "redaction_failed",
                    "request_id": request_id,
                    "path": "/redact",
                    "error_type": "unexpected",
                    "ts": _utc_now(),
                },
            )
            return _fail_closed("Redaction failed; text was not returned.")

        _audit(
            config,
            {
                "event": "redaction",
                "request_id": request_id,
                "path": "/redact",
                "entity_counts": counts,
                "total_redactions": sum(counts.values()),
                "ts": _utc_now(),
            },
        )
        return JSONResponse(
            {"text": redacted, "counts": counts},
            headers={"x-request-id": request_id},
        )

    return app


def _stream_upstream(upstream: httpx.Response, request_id: str) -> StreamingResponse:
    async def generate() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                if chunk:
                    yield chunk
        finally:
            await upstream.aclose()

    media = upstream.headers.get("content-type", "text/event-stream")
    return StreamingResponse(
        generate(),
        status_code=upstream.status_code,
        media_type=media,
        headers={"x-request-id": request_id, "cache-control": "no-cache"},
    )


app = create_app()


def run() -> None:
    config = Config.from_env()
    uvicorn.run(
        "app.main:app",
        host=config.host,
        port=config.port,
        access_log=False,
        log_level="info",
    )


if __name__ == "__main__":
    run()
