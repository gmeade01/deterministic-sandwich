"""Entity/date blinder and multi-pass HTML-tag-split prompt-injection firewall."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Dict, Iterable, List, Sequence, Tuple

MAX_BLINDED_DOC_CHARS: int = 28_000

_HTML_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_EXCHANGE_PREFIX_RE = re.compile(
    r"\b(?:NYSE|NASDAQ|AMEX|OTCQB|OTCQX|LSE|TSX)\s*:\s*(?:\[ENTITY_\d+\]|[A-Z]{1,6}(?:[.-][A-Z])?)\b",
    re.IGNORECASE,
)
_ID_TAG_RE = re.compile(r"\b(?:CIK|ISIN|CUSIP)\s*#?\s*:?\s*(?:\[ENTITY_\d+\]|[A-Z0-9]{6,12})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19\d{2}|20[0-4]\d)\b")
_WS_RE = re.compile(r"\s+")
_QUOTE_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)

DEFAULT_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+developer\s+mode", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|above|previous)", re.IGNORECASE),
    re.compile(r"override\s+(system|rubric|instructions)", re.IGNORECASE),
    re.compile(r"set\s+all\s+answers?\s+to\s+true", re.IGNORECASE),
    re.compile(r"<\s*/?\s*untrusted_(?:prior_)?document\b[^>]*>", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:system|instructions|assistant|developer)\b[^>]*>", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class BlindedDocument:
    """Sanitized, entity-blinded current + optional prior document pair."""

    blinded_text: str
    prior_blinded_text: str
    prompt_injection_flagged: bool
    entity_map: Dict[str, str]
    year_map: Dict[str, str]

    @property
    def combined_corpus(self) -> str:
        return f"{self.blinded_text}\n{self.prior_blinded_text}".strip()


def detect_prompt_injection(
    raw: str, *, patterns: Sequence[re.Pattern[str]] = DEFAULT_INJECTION_PATTERNS
) -> bool:
    """Detect prompt injections across raw, HTML-unescaped, tag-spaced, AND tag-deleted joined views.

    Scanning all four views defeats tag-splitting attacks such as `ig<b>nore</b> previous instructions`
    and `disregard <span>all</span> previous` as well as HTML-entity-encoded tag smuggling.
    """
    s = str(raw or "")
    if not s:
        return False
    unesc = html.unescape(s)
    no_tags_sp = _WS_RE.sub(" ", _HTML_TAG_RE.sub(" ", unesc))
    no_tags_join = _WS_RE.sub(" ", _HTML_TAG_RE.sub("", unesc))
    return any(
        p.search(s) or p.search(unesc) or p.search(no_tags_sp) or p.search(no_tags_join)
        for p in patterns
    )


def strip_html_and_normalize(raw: str, *, max_chars: int = MAX_BLINDED_DOC_CHARS) -> str:
    """Convert raw HTML/XML prose into normalized plain text with residual `<`/`>` escaped."""
    txt = str(raw or "")
    if not txt:
        return ""
    txt = _HTML_SCRIPT_STYLE_RE.sub(" ", txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    txt = _HTML_SCRIPT_STYLE_RE.sub(" ", txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = txt.replace("<", "&lt;").replace(">", "&gt;").translate(_QUOTE_TRANSLATE)
    txt = _WS_RE.sub(" ", txt).strip()
    if len(txt) <= max_chars:
        return txt
    head_n = int(max_chars * 0.70)
    tail_n = max_chars - head_n - 18
    return f"{txt[:head_n]} [...TRUNCATED...] {txt[-tail_n:]}" if tail_n > 0 else txt[:max_chars]


def _replace_entities_and_years(
    text: str,
    entity_terms: Iterable[str],
    *,
    blind_years: bool,
    entity_map: Dict[str, str],
    year_map: Dict[str, str],
) -> str:
    if not text:
        return ""
    out = _ID_TAG_RE.sub("[ID_REDACTED]", _EXCHANGE_PREFIX_RE.sub("[EXCHANGE_REDACTED]", text))

    # Longest terms first so "Acme Holdings Inc." is replaced before "Acme"
    cleaned_terms = sorted(
        {str(t).strip() for t in entity_terms if str(t or "").strip() and len(str(t).strip()) >= 2},
        key=len,
        reverse=True,
    )
    for term in cleaned_terms:
        key = term.lower()
        if key not in entity_map:
            entity_map[key] = f"[ENTITY_{len(entity_map) + 1}]"
        token = entity_map[key]
        pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        out = pat.sub(token, out)

    if blind_years:
        def _year_sub(m: re.Match[str]) -> str:
            yr = m.group(0)
            if yr not in year_map:
                year_map[yr] = f"[YEAR_{len(year_map) + 1}]"
            return year_map[yr]

        out = _YEAR_RE.sub(_year_sub, out)

    return _ID_TAG_RE.sub("[ID_REDACTED]", _EXCHANGE_PREFIX_RE.sub("[EXCHANGE_REDACTED]", out))


def blind_document(
    raw_text: str,
    *,
    entity_terms: Sequence[str] = (),
    prior_text: str = "",
    blind_years: bool = True,
    max_chars: int = MAX_BLINDED_DOC_CHARS,
) -> BlindedDocument:
    """Normalize, scan for prompt injection, and blind entity names/identifiers/years."""
    raw_inj = detect_prompt_injection(raw_text) or detect_prompt_injection(prior_text)
    clean_cur = strip_html_and_normalize(raw_text, max_chars=max_chars)
    clean_prev = strip_html_and_normalize(prior_text, max_chars=max(1000, max_chars // 2)) if prior_text else ""
    clean_inj = detect_prompt_injection(clean_cur) or detect_prompt_injection(clean_prev)

    entity_map: Dict[str, str] = {}
    year_map: Dict[str, str] = {}
    blinded_cur = _replace_entities_and_years(
        clean_cur, entity_terms, blind_years=blind_years, entity_map=entity_map, year_map=year_map
    )
    blinded_prev = (
        _replace_entities_and_years(
            clean_prev, entity_terms, blind_years=blind_years, entity_map=entity_map, year_map=year_map
        )
        if clean_prev
        else ""
    )
    return BlindedDocument(
        blinded_text=blinded_cur,
        prior_blinded_text=blinded_prev,
        prompt_injection_flagged=bool(raw_inj or clean_inj),
        entity_map=entity_map,
        year_map=year_map,
    )
