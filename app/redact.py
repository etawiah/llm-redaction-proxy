"""Local PII redaction: regex + Presidio Analyzer + spaCy + a local protected-terms list.

Fail closed: any error during init or redaction is raised as RedactionError so the
HTTP layer returns 500 and never forwards the request upstream.
"""

from __future__ import annotations

import re
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider

PLACEHOLDERS = {
    "SSN": "[SSN]",
    "ITIN": "[ITIN]",
    "EIN": "[EIN]",
    "ROUTING": "[ROUTING]",
    "ACCOUNT": "[ACCOUNT]",
    "CARD": "[CARD]",
    "DOB": "[DOB]",
    "INSTITUTION": "[INSTITUTION]",
    "MEDICAL": "[MEDICAL]",
}

# Higher wins when spans overlap.
_PRIORITY = {
    "PROTECTED": 100,
    "CARD": 90,
    "SSN": 85,
    "ITIN": 85,
    "EIN": 80,
    "ROUTING": 75,
    "ACCOUNT": 70,
    "DOB": 55,
    "INSTITUTION": 50,
    "MEDICAL": 50,
}

_CONTEXT_WINDOW = 220
_PRESIDIO_MIN_SCORE = 0.4

# Structured IDs
_SSN_RE = re.compile(r"\b(?!000|666)[0-8]\d{2}[-\s.]?(?!00)\d{2}[-\s.]?(?!0000)\d{4}\b")
_ITIN_RE = re.compile(
    r"\b9\d{2}[-\s.]?(?:7[0-9]|8[0-8]|9[0-2]|9[4-9])[-\s.]?\d{4}\b"
)
_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ \t-]*?){13,19}(?!\d)")
_ROUTING_RE = re.compile(
    r"(?i)\b(?:routing(?:\s*(?:transit|number|num|no\.?|#))?|"
    r"aba(?:\s*(?:routing|number|num)?)?|rtn)\b"
    r"[:\s#No.]*([0-9]{9})\b"
)
_ACCOUNT_RE = re.compile(
    r"(?i)\b(?:account(?:\s*(?:number|num|no\.?|#))?|acct\.?(?:\s*(?:number|num|#)?)|a/c)\b"
    r"[:\s#No.]*([0-9][0-9 \-]{5,16}[0-9])"
)

_DATE_RE = re.compile(
    r"(?i)\b(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?(?:,\s*|\s+)\d{4}"
    r")\b"
)
_DOB_LABEL_RE = re.compile(
    r"(?i)\b(?:d\.?o\.?b\.?|date\s+of\s+birth|birthday|born(?:\s+on)?)\b"
)
_AGE_RE = re.compile(r"(?i)\bage[d]?\s+\d{1,2}\b")

# Do not use IGNORECASE on Title-Case prefixes: (?i) would let [A-Z] eat any
# word, including protected terms, and then overlap-merge would drop the institution span.
_INSTITUTION_RE = re.compile(
    r"\b(?:"
    r"(?:[A-Z][a-zA-Z0-9.-]+\s+){1,4}"
    r"(?:Elementary|Middle|Junior|High|Primary|Secondary|Grammar|Charter|Magnet|Preparatory)\s+School"
    r"|(?i:elementary|middle|junior|high|primary|secondary|grammar|charter|magnet|preparatory)\s+(?i:school)"
    r"|(?:[A-Z][a-zA-Z0-9.-]+\s+){1,3}(?:Academy|University|College|Clinic|Hospital|Institute)"
    r")\b"
)
_MEDICAL_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:diagnosed\s+with|diagnosis\s+of|suffers\s+from)\s+[A-Za-z][\w-]{1,40}"
    r"|(?:prescribed|takes|taking)\s+[A-Za-z][\w-]{2,40}(?:\s+\d+\s*mg)?"
    r"|asthma|diabetes|hypertension|epilepsy|migraine"
    r"|cardiologist|physician|clinician|therapist|inhaler"
    r"|allerg(?:y|ies)\s+to\s+[A-Za-z][\w-]{1,40}"
    r")\b"
)

_PRESIDIO_ENTITY_MAP = {
    "US_SSN": "SSN",
    "US_ITIN": "ITIN",
    "CREDIT_CARD": "CARD",
    "US_BANK_NUMBER": "ACCOUNT",
}


class RedactionError(Exception):
    """Redaction could not be completed; the request must not be forwarded."""


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    entity: str
    placeholder: str
    priority: int


@dataclass
class _ProtectedTerms:
    path: Path
    mtime_ns: int = 0
    entries: tuple[str, ...] = ()
    placeholders: dict[str, str] = field(default_factory=dict)
    patterns: tuple[tuple[re.Pattern[str], str, str], ...] = ()


def luhn_ok(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 13 or len(digits) > 19:
        return False
    if set(digits) == {"0"}:
        return False
    if digits[0] not in "23456":
        return False
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = ord(ch) - 48
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def aba_routing_ok(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit():
        return False
    d = [ord(c) - 48 for c in digits]
    checksum = (
        3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    ) % 10
    return checksum == 0


def _term_placeholder_map(names: Iterable[str]) -> dict[str, str]:
    """Stable [PROTECTED_N] mapping for process lifetime, keyed by casefolded name.

    Index follows file order. Matching uses a separate longest-first pattern list
    so a longer phrase wins over a shorter alias without renumbering.
    """
    mapping: dict[str, str] = {}
    n = 1
    for name in names:
        key = name.casefold()
        if key not in mapping:
            mapping[key] = f"[PROTECTED_{n}]"
            n += 1
    return mapping


def _load_terms_ordered(path: Path) -> list[str]:
    if not path.is_file():
        raise RedactionError(f"protected terms file is missing: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RedactionError("protected terms file could not be read") from exc
    seen: set[str] = set()
    names: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key = stripped.casefold()
        if key in seen:
            continue
        seen.add(key)
        names.append(stripped)
    return names


def _compile_term_patterns(
    names_in_file_order: list[str],
) -> tuple[dict[str, str], tuple[tuple[re.Pattern[str], str, str], ...]]:
    placeholders = _term_placeholder_map(names_in_file_order)
    longest_first = sorted(names_in_file_order, key=lambda n: len(n), reverse=True)
    compiled: list[tuple[re.Pattern[str], str, str]] = []
    for name in longest_first:
        token = placeholders[name.casefold()]
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        compiled.append((pattern, token, name))
    return placeholders, tuple(compiled)


def _overlap(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def merge_spans(spans: list[Span]) -> list[Span]:
    """Keep higher-priority (then longer) spans when ranges overlap."""
    ordered = sorted(
        spans,
        key=lambda s: (-s.priority, -(s.end - s.start), s.start),
    )
    kept: list[Span] = []
    for span in ordered:
        if span.end <= span.start:
            continue
        if any(_overlap(span, existing) for existing in kept):
            continue
        kept.append(span)
    kept.sort(key=lambda s: s.start)
    return kept


def apply_spans(text: str, spans: list[Span]) -> str:
    out = text
    for span in sorted(spans, key=lambda s: s.start, reverse=True):
        out = out[: span.start] + span.placeholder + out[span.end :]
    return out


def _clip_away_from_terms(spans: list[Span], term_ranges: list[tuple[int, int]]) -> list[Span]:
    """Keep SCHOOL/DOB/MEDICAL hits that overlap a protected term, minus the name itself."""
    if not term_ranges:
        return spans
    clipped: list[Span] = []
    for span in spans:
        if span.entity == "PROTECTED":
            clipped.append(span)
            continue
        pieces = [(span.start, span.end)]
        for cs, ce in term_ranges:
            nxt: list[tuple[int, int]] = []
            for start, end in pieces:
                if end <= cs or start >= ce:
                    nxt.append((start, end))
                    continue
                if start < cs:
                    nxt.append((start, cs))
                if ce < end:
                    nxt.append((ce, end))
            pieces = nxt
        for start, end in pieces:
            if end - start >= 2:
                clipped.append(
                    Span(
                        start=start,
                        end=end,
                        entity=span.entity,
                        placeholder=span.placeholder,
                        priority=span.priority,
                    )
                )
    return clipped


def count_entities(spans: list[Span]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for span in spans:
        counts[span.entity] = counts.get(span.entity, 0) + 1
    return counts


def _add(spans: list[Span], start: int, end: int, entity: str, placeholder: str | None = None) -> None:
    if start < 0 or end > 10**9 or end <= start:
        return
    token = placeholder or PLACEHOLDERS[entity]
    spans.append(
        Span(
            start=start,
            end=end,
            entity=entity,
            placeholder=token,
            priority=_PRIORITY[entity],
        )
    )


def _near_term(start: int, end: int, term_spans: list[tuple[int, int]], window: int) -> bool:
    for cs, ce in term_spans:
        if end >= cs - window and start <= ce + window:
            return True
    return False


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


class Redactor:
    def __init__(self, protected_terms_file: str, spacy_model: str = "en_core_web_sm") -> None:
        self._names_path = Path(protected_terms_file)
        self._spacy_model = spacy_model
        self._lock = threading.Lock()
        self._terms = _ProtectedTerms(path=self._names_path)
        try:
            self._reload_terms(force=True)
        except RedactionError:
            raise
        except Exception as exc:
            raise RedactionError("failed to load protected terms file") from exc
        try:
            configuration = {
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": spacy_model}],
            }
            nlp_engine = NlpEngineProvider(nlp_configuration=configuration).create_engine()
            self._analyzer = AnalyzerEngine(
                nlp_engine=nlp_engine,
                supported_languages=["en"],
                default_score_threshold=_PRESIDIO_MIN_SCORE,
            )
            # Probe once so a missing model fails at init, not on the first request.
            self._analyzer.analyze(text="probe", language="en")
        except RedactionError:
            raise
        except Exception as exc:
            raise RedactionError("Presidio/spaCy failed to initialize") from exc

    def _reload_terms(self, force: bool = False) -> None:
        path = self._names_path
        if not path.is_file():
            raise RedactionError(f"protected terms file is missing: {path}")
        mtime_ns = path.stat().st_mtime_ns
        if not force and mtime_ns == self._terms.mtime_ns:
            return
        names = _load_terms_ordered(path)
        placeholders, patterns = _compile_term_patterns(names)
        self._terms = _ProtectedTerms(
            path=path,
            mtime_ns=mtime_ns,
            entries=tuple(names),
            placeholders=placeholders,
            patterns=patterns,
        )

    def redact_text(self, text: str) -> tuple[str, dict[str, int]]:
        if text is None:
            raise RedactionError("refusing to redact a null string")
        if not isinstance(text, str):
            raise RedactionError("refusing to redact a non-string value")
        if text == "":
            return text, {}
        with self._lock:
            self._reload_terms()
            spans = self._collect_spans(text)
            term_ranges = [(s.start, s.end) for s in spans if s.entity == "PROTECTED"]
            spans = _clip_away_from_terms(spans, term_ranges)
            merged = merge_spans(spans)
            redacted = apply_spans(text, merged)
            return redacted, count_entities(merged)

    def redact_chat_request(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        if not isinstance(body, dict):
            raise RedactionError("chat request body must be an object")
        try:
            payload = deepcopy(body)
        except Exception as exc:
            raise RedactionError("chat request body could not be copied") from exc

        totals: dict[str, int] = {}
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise RedactionError("messages must be an array")
        for message in messages:
            if not isinstance(message, dict):
                raise RedactionError("each message must be an object")
            self._redact_message(message, totals)

        user_field = payload.get("user")
        if isinstance(user_field, str):
            payload["user"], counts = self.redact_text(user_field)
            _merge_counts(totals, counts)
        return payload, totals

    def _redact_message(self, message: dict[str, Any], totals: dict[str, int]) -> None:
        if "content" in message:
            message["content"] = self._redact_content(message["content"], totals)
        if isinstance(message.get("name"), str):
            message["name"], counts = self.redact_text(message["name"])
            _merge_counts(totals, counts)
        function_call = message.get("function_call")
        if isinstance(function_call, dict) and isinstance(function_call.get("arguments"), str):
            function_call["arguments"], counts = self.redact_text(function_call["arguments"])
            _merge_counts(totals, counts)
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"], counts = self.redact_text(fn["arguments"])
                    _merge_counts(totals, counts)

    def _redact_content(self, content: Any, totals: dict[str, int]) -> Any:
        if content is None:
            return None
        if isinstance(content, str):
            redacted, counts = self.redact_text(content)
            _merge_counts(totals, counts)
            return redacted
        if isinstance(content, list):
            return [self._redact_part(part, totals) for part in content]
        raise RedactionError("unsupported message content type")

    def _redact_part(self, part: Any, totals: dict[str, int]) -> Any:
        if isinstance(part, str):
            redacted, counts = self.redact_text(part)
            _merge_counts(totals, counts)
            return redacted
        if isinstance(part, dict):
            updated = dict(part)
            for key in ("text", "content"):
                if isinstance(updated.get(key), str):
                    updated[key], counts = self.redact_text(updated[key])
                    _merge_counts(totals, counts)
            return updated
        raise RedactionError("unsupported content part type")

    def _collect_spans(self, text: str) -> list[Span]:
        spans: list[Span] = []
        term_spans: list[tuple[int, int]] = []

        for pattern, token, _name in self._terms.patterns:
            for match in pattern.finditer(text):
                _add(spans, match.start(), match.end(), "PROTECTED", token)
                term_spans.append((match.start(), match.end()))

        for match in _ITIN_RE.finditer(text):
            _add(spans, match.start(), match.end(), "ITIN")
        for match in _SSN_RE.finditer(text):
            _add(spans, match.start(), match.end(), "SSN")
        for match in _EIN_RE.finditer(text):
            _add(spans, match.start(), match.end(), "EIN")

        for match in _CARD_RE.finditer(text):
            digits = _digits(match.group(0))
            if luhn_ok(digits):
                _add(spans, match.start(), match.end(), "CARD")

        for match in _ROUTING_RE.finditer(text):
            raw = match.group(1)
            if aba_routing_ok(raw):
                _add(spans, match.start(1), match.end(1), "ROUTING")

        for match in _ACCOUNT_RE.finditer(text):
            raw = match.group(1)
            digits = _digits(raw)
            if 6 <= len(digits) <= 17 and not luhn_ok(digits):
                _add(spans, match.start(1), match.end(1), "ACCOUNT")

        if term_spans:
            self._collect_term_context(text, spans, term_spans)

        self._collect_presidio(text, spans, term_spans)
        return spans

    def _collect_term_context(
        self,
        text: str,
        spans: list[Span],
        term_spans: list[tuple[int, int]],
    ) -> None:
        for match in _DATE_RE.finditer(text):
            if _near_term(match.start(), match.end(), term_spans, _CONTEXT_WINDOW):
                _add(spans, match.start(), match.end(), "DOB")
        for match in _AGE_RE.finditer(text):
            if _near_term(match.start(), match.end(), term_spans, _CONTEXT_WINDOW):
                _add(spans, match.start(), match.end(), "DOB")
        for match in _DOB_LABEL_RE.finditer(text):
            if _near_term(match.start(), match.end(), term_spans, _CONTEXT_WINDOW):
                _add(spans, match.start(), match.end(), "DOB")
        for match in _INSTITUTION_RE.finditer(text):
            if _near_term(match.start(), match.end(), term_spans, _CONTEXT_WINDOW):
                _add(spans, match.start(), match.end(), "INSTITUTION")
        for match in _MEDICAL_RE.finditer(text):
            if _near_term(match.start(), match.end(), term_spans, _CONTEXT_WINDOW):
                _add(spans, match.start(), match.end(), "MEDICAL")

    def _collect_presidio(
        self,
        text: str,
        spans: list[Span],
        term_spans: list[tuple[int, int]],
    ) -> None:
        try:
            results: list[RecognizerResult] = self._analyzer.analyze(
                text=text,
                language="en",
            )
        except Exception as exc:
            raise RedactionError("Presidio analysis failed") from exc

        for result in results:
            if result.score < _PRESIDIO_MIN_SCORE:
                continue
            entity = _PRESIDIO_ENTITY_MAP.get(result.entity_type)
            if entity:
                if entity == "ACCOUNT":
                    window = text[max(0, result.start - 24) : result.end + 8].lower()
                    if not any(k in window for k in ("account", "acct", "routing", "aba")):
                        continue
                _add(spans, result.start, result.end, entity)
                continue
            if not term_spans:
                continue
            if not _near_term(result.start, result.end, term_spans, _CONTEXT_WINDOW):
                continue
            if result.entity_type in {"DATE_TIME", "DATE", "AGE"}:
                _add(spans, result.start, result.end, "DOB")
            elif result.entity_type in {"ORGANIZATION", "LOCATION"}:
                snippet = text[result.start : result.end]
                if _INSTITUTION_RE.search(snippet) or re.search(
                    r"(?i)\b(school|academy|university|college|clinic|hospital)\b", snippet
                ):
                    _add(spans, result.start, result.end, "INSTITUTION")


def _merge_counts(dest: dict[str, int], src: dict[str, int]) -> None:
    for key, value in src.items():
        dest[key] = dest.get(key, 0) + value
