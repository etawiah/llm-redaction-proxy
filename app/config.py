"""Environment configuration. No secrets are logged or defaulted into the repo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_UPSTREAM = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-2.0-flash"
DEFAULT_TERMS_FILE = "/data/protected_terms.txt"
DEFAULT_DEBUG_DIR = "/tmp/redaction-debug"
DEFAULT_OPENROUTER_UPSTREAM = "https://openrouter.ai/api/v1"
NATIVE_EXTRA_MODELS = ("gemini-2.5-flash", "gemini-2.5-pro")
OPENROUTER_EXTRA_MODELS = ("google/gemini-2.5-flash", "google/gemini-2.5-pro")


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _read_secret_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def load_gemini_api_key() -> str:
    """UPSTREAM_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY, or the matching *_FILE path."""
    for var in ("UPSTREAM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = _env(var)
        if value:
            return value
    for var in ("UPSTREAM_API_KEY_FILE", "GEMINI_API_KEY_FILE", "GOOGLE_API_KEY_FILE"):
        path = _env(var)
        if path:
            return _read_secret_file(path)
    return ""


def load_openrouter_api_key() -> str:
    """OPENROUTER_API_KEY or OPENROUTER_API_KEY_FILE. Empty if unset."""
    value = _env("OPENROUTER_API_KEY")
    if value:
        return value
    path = _env("OPENROUTER_API_KEY_FILE")
    if path:
        return _read_secret_file(path)
    return ""


def parse_extra_models(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class Config:
    host: str = "0.0.0.0"
    port: int = 8080
    gemini_api_key: str = ""
    gemini_upstream: str = DEFAULT_UPSTREAM
    proxy_model_id: str = DEFAULT_MODEL
    openrouter_api_key: str = ""
    openrouter_upstream: str = DEFAULT_OPENROUTER_UPSTREAM
    extra_allowed_models: tuple[str, ...] = ()
    protected_terms_file: str = DEFAULT_TERMS_FILE
    audit_log_path: str = ""
    debug_redaction: bool = False
    debug_dump_dir: str = DEFAULT_DEBUG_DIR
    spacy_model: str = "en_core_web_sm"
    upstream_timeout_s: float = 300.0
    max_request_bytes: int = 4_194_304

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            host=_env("HOST", "0.0.0.0") or "0.0.0.0",
            port=_env_int("PORT", 8080),
            gemini_api_key=load_gemini_api_key(),
            gemini_upstream=_env("UPSTREAM_BASE_URL", _env("GEMINI_UPSTREAM_URL", DEFAULT_UPSTREAM)).rstrip("/"),
            proxy_model_id=_env("PROXY_MODEL_ID", DEFAULT_MODEL) or DEFAULT_MODEL,
            openrouter_api_key=load_openrouter_api_key(),
            openrouter_upstream=_env("OPENROUTER_UPSTREAM_URL", DEFAULT_OPENROUTER_UPSTREAM).rstrip("/"),
            extra_allowed_models=parse_extra_models(_env("PROXY_ALLOWED_MODELS")),
            protected_terms_file=_env("PROTECTED_TERMS_FILE", DEFAULT_TERMS_FILE)
            or DEFAULT_TERMS_FILE,
            audit_log_path=_env("AUDIT_LOG_PATH"),
            debug_redaction=_env_bool("DEBUG_REDACTION", False),
            debug_dump_dir=_env("DEBUG_DUMP_DIR", DEFAULT_DEBUG_DIR)
            or DEFAULT_DEBUG_DIR,
            spacy_model=_env("SPACY_MODEL", "en_core_web_sm") or "en_core_web_sm",
            upstream_timeout_s=float(_env("UPSTREAM_TIMEOUT_S", "300") or "300"),
            max_request_bytes=_env_int("MAX_REQUEST_BYTES", 4_194_304),
        )

    @property
    def chat_completions_url(self) -> str:
        return f"{self.gemini_upstream}/chat/completions"

    @property
    def openrouter_chat_completions_url(self) -> str:
        return f"{self.openrouter_upstream}/chat/completions"

    def allowed_model_ids(self) -> list[str]:
        """Default model first, then native extras, then OpenRouter extras if a key exists."""
        ids: list[str] = []
        for mid in (self.proxy_model_id, *NATIVE_EXTRA_MODELS, *self.extra_allowed_models):
            if mid and mid not in ids:
                ids.append(mid)
        if self.openrouter_api_key:
            for mid in OPENROUTER_EXTRA_MODELS:
                if mid not in ids:
                    ids.append(mid)
        return ids
