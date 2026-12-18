"""Model list and upstream routing. No live keys or network."""

from app.config import Config, NATIVE_EXTRA_MODELS, OPENROUTER_EXTRA_MODELS
from app.main import _models_body, resolve_upstream, UpstreamRouteError


def _cfg(**kwargs) -> Config:
    base = dict(
        gemini_api_key="test-gemini",
        proxy_model_id="gemini-2.0-flash",
        openrouter_api_key="",
    )
    base.update(kwargs)
    return Config(**base)


def test_models_body_default_and_native_extras():
    body = _models_body(_cfg())
    ids = [m["id"] for m in body["data"]]
    assert ids[0] == "gemini-2.0-flash"
    assert "gemini-2.5-flash" in ids
    assert "gemini-2.5-pro" in ids
    assert all(not i.startswith("google/") for i in ids)


def test_models_body_includes_openrouter_only_when_key_present():
    without = [m["id"] for m in _models_body(_cfg()).get("data")]
    assert "google/gemini-2.5-flash" not in without
    with_key = [m["id"] for m in _models_body(_cfg(openrouter_api_key="test-or")).get("data")]
    for mid in OPENROUTER_EXTRA_MODELS:
        assert mid in with_key
    for mid in NATIVE_EXTRA_MODELS:
        assert mid in with_key


def test_default_model_used_when_missing():
    url, key, model = resolve_upstream(None, _cfg())
    assert model == "gemini-2.0-flash"
    assert url.endswith("/chat/completions")
    assert "googleapis" in url
    assert key == "test-gemini"


def test_native_extra_routes_to_gemini():
    url, key, model = resolve_upstream("gemini-2.5-flash", _cfg())
    assert model == "gemini-2.5-flash"
    assert "googleapis" in url
    assert key == "test-gemini"


def test_openrouter_rejected_without_key():
    cfg = _cfg()
    try:
        resolve_upstream("google/gemini-2.5-pro", cfg)
        assert False, "should have rejected"
    except UpstreamRouteError as exc:
        assert exc.code == "invalid_model"


def test_openrouter_routes_when_key_present():
    cfg = _cfg(openrouter_api_key="test-or")
    url, key, model = resolve_upstream("google/gemini-2.5-pro", cfg)
    assert model == "google/gemini-2.5-pro"
    assert "openrouter.ai" in url
    assert key == "test-or"


def test_unknown_model_rejected():
    try:
        resolve_upstream("gemini-not-a-real-model", _cfg())
        assert False, "should have rejected"
    except UpstreamRouteError as exc:
        assert exc.code == "invalid_model"
        assert "not enabled" in exc.message
