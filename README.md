# llm-redaction-proxy

Fail-closed, OpenAI-compatible (`/v1`) local PII redaction and API-key isolation sidecar for self-hosted AI chat platforms (**Open WebUI**, **LibreChat**, **AnythingLLM**, and any client supporting a custom OpenAI Base URL).

Sits on an internal Docker network between your chat application and cloud providers (**Gemini** OpenAI-compatible API, **OpenRouter**, or another configured OpenAI-compatible endpoint), masking structured identifiers and custom protected terms locally before any prompt leaves your host.

## Why Use a Sidecar Proxy?

1. **API Key Isolation:** Your chat UI container receives only a dummy placeholder token (`local-redaction-proxy`). The real cloud provider key (`GEMINI_API_KEY` / `OPENROUTER_API_KEY`) lives exclusively inside `llm-redaction-proxy`, preventing chat-app config leaks or prompt-injected tool calls from reading your upstream API credentials.
2. **Fail-Closed Redaction:** Combines deterministic checksummed regexes (Luhn card check, ABA routing checksum, SSN, ITIN, EIN, bank accounts), Microsoft Presidio + spaCy (`en_core_web_sm`), and a live-reloaded `protected_terms.txt` roster (`[PROTECTED_1]`, `[PROTECTED_2]`, plus nearby `[DOB]`, `[INSTITUTION]`, and `[MEDICAL]` context). If any analyzer fails to load or throws mid-request, the proxy returns HTTP `500` and **never forwards the unredacted payload upstream**.
3. **Zero-PII Audit Trail:** Writes JSONL audit events recording only entity match counts (`{"SSN": 1, "PROTECTED": 2}`) and streaming status, never raw prompts or redacted values. Supports both streaming SSE (`stream: true`) and standard JSON completions, plus a local-only `POST /redact` dry-run endpoint.

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | Redacts string, multi-part array, and tool-call message payloads, then forwards to the configured upstream (streaming SSE or JSON). |
| `POST` | `/redact` | Local-only redaction test endpoint (`{"text": "..."}` -> `{"text": "...", "counts": {...}}`). Never contacts an upstream provider. |
| `GET` | `/v1/models` | Advertises enabled model IDs (`PROXY_MODEL_ID` and any configured `PROXY_ALLOWED_MODELS`). |
| `GET` | `/healthz` | Container health and `redaction_ready` status (exposes zero secrets). |

## Quick Start (Docker Compose)

```bash
# 1. Create your local protected-terms list (never commit real names or terms)
cp protected_terms.example.txt protected_terms.txt
chmod 600 protected_terms.txt

# 2. Configure your upstream API key
cp .env.example .env
chmod 600 .env

# 3. Build and start on an internal Docker network (no host ports published)
docker compose -f compose.redaction-proxy.yml up -d --build
```

Point your self-hosted chat app's **Generic OpenAI** provider at:
- **Base URL:** `http://llm-redaction-proxy:8080/v1`
- **API Key:** `local-redaction-proxy` (ignored by proxy; replaced with your server-side upstream key)
- **Model:** `gemini-2.0-flash` (or your configured `PROXY_MODEL_ID`)

> **Deployment boundary:** Do not publish host `ports:` or expose this service directly to the public internet. Keep it on a private Docker bridge shared only with trusted local containers.

## Running Offline Tests

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
PROTECTED_TERMS_FILE=./protected_terms.example.txt GEMINI_API_KEY=test-only pytest
```

## License

MIT License. See [LICENSE](LICENSE).
