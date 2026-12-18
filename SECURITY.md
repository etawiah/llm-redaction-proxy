# Security Model and Scope

## Threat Model & Controls

- **Credential isolation:** Your upstream cloud API key (`GEMINI_API_KEY` / `OPENROUTER_API_KEY`) resides only in `llm-redaction-proxy`, not in the client chat application container. Redirects are disabled (`follow_redirects=False`) so `Authorization` headers are never forwarded across HTTP redirects.
- **Fail-closed forwarding:** If spaCy/Presidio initialization fails, `PROTECTED_TERMS_FILE` is missing or unreadable, the request exceeds `MAX_REQUEST_BYTES` (default 4 MiB), or redaction raises any exception, the proxy returns an error and makes **zero** upstream network requests.
- **Zero-PII audit logs:** Audit logs record entity counts and request metadata only, never raw prompts or matched spans. When `DEBUG_REDACTION=1` is temporarily enabled for verification, only post-redaction payloads are written.

## Known Boundaries

- **Private Docker network only:** This service does not authenticate local callers on its HTTP port and must **never** be published to host ports (`0.0.0.0`) or exposed to the internet. Deploy it solely on an internal Docker bridge shared with your trusted local chat container.
- **Defense-in-depth, not magic:** Structured identifiers (Luhn cards, ABA routing numbers, SSNs, ITINs, EINs) and exact phrases in `protected_terms.txt` are matched deterministically, whereas free-form context detection (Presidio + proximity windows) is heuristic and tuned for English (`en_core_web_sm`). Always review `DEBUG_REDACTION` output on synthetic samples for your domain before relying on heuristic categories.

## Reporting Vulnerabilities

Please report suspected security vulnerabilities through GitHub's private vulnerability reporting tab on this repository.
