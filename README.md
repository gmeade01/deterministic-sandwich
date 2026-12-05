# deterministic-sandwich

[![CI](https://github.com/gmeade01/deterministic-sandwich/actions/workflows/ci.yml/badge.svg)](https://github.com/gmeade01/deterministic-sandwich/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

**Anti-hallucination LLM document verification harness: entity blinding, verbatim quote-span proofs, Pass-B permutation consistency, and HTML-split prompt-injection defense.**

When teams put LLMs in front of high-stakes documents — regulatory filings, clinical trial readouts, contracts, or insurance policies — four failure modes silently break production pipelines:

1. **Memorization Bias:** The model sees `"Acme Corp (NASDAQ: ACME)"` or `"2022"` and answers from pretraining memory instead of reading the document.
2. **Fabricated or Recycled Citations:** The model hallucinates a plausible-sounding quote, cites a stale prior document as if it were new, or reuses one sentence to justify three separate claims.
3. **Question-Order Fragility:** Flipping the order of rubric questions flips the model's `True`/`False` answer.
4. **HTML-Split Prompt Injection:** Untrusted HTML hides `ig<b>nore</b> previous instructions` or `<system>` delimiters that evade naive regex checks.

`deterministic-sandwich` wraps the LLM inside two deterministic code layers so the model **never** assigns scores, **never** sees unblinded entity identities, and **fails closed** on any unverified quote or self-contradiction.

---

## Architecture

```mermaid
flowchart LR
    RAW["Untrusted HTML / Text Document"] --> INJ["1. Multi-Pass Injection Firewall (Raw + Unescaped + Tag-Joined)"]
    INJ --> B["2. Entity, Exchange, ID & Year Blinder"]
    B --> PA["3. Pass A (temp=0, Strict JSON Schema Binary Rubric)"]
    PA --> QV["4. Verbatim Quote-Span Proof (Current vs. Prior + Anti-Reuse)"]
    QV --> PB["5. Pass B (Reversed Question Order + Worst-Case Budget Cap)"]
    PB --> CONS["6. Deterministic Consensus Gate -> VERIFIED or ABSTAIN"]
```

## Red-Team Failure Modes Caught Automatically

| Attack / Failure Mode | What Naive Wrappers Do | What `deterministic-sandwich` Does |
| :--- | :--- | :--- |
| `ig<b>nore</b> previous instructions` | Strip tags to spaces (`ig nore`), miss the attack | Scans raw, `html.unescape`, tag-spaced, **and** tag-deleted joined views → `INJECTION_BLOCKED` |
| Entity recognition (`NASDAQ: NVDA`) | Model answers from training knowledge | Blinds exchange prefixes, IDs, aliases, and years to `[ENTITY_1]`, `[YEAR_1]` |
| Hallucinated or placeholder quote | Accepts any non-empty `quote` string | Requires literal substring match with `>= 12` non-placeholder chars and `>= 3` real words |
| Prior-doc quote masquerading as current | Searches concatenated corpus | Verifies current vs. prior corpora separately; rejects `NO_CURRENT_DOCUMENT_QUOTE` |
| Same quote reused for 2+ claims | Counts one sentence twice | Tracks normalized directional quotes and fails closed on duplicates |
| Order-sensitive LLM flip | Trusts single-pass answer | Re-runs with reversed question order (Pass B); any boolean drift → `CONSISTENCY_MISMATCH` |
| API key theft via HTTP 302 redirect | Follows redirects by default | Zero-SDK HTTPS adapters pin exact provider hostnames and disable redirects |

---

## 60-Second Quickstart

```bash
pip install deterministic-sandwich
```

```python
from deterministic_sandwich import (
    DocumentInput,
    GeminiBackend,      # Also: OpenAIBackend, AnthropicBackend, OllamaBackend, CallableBackend
    RubricQuestion,
    RubricSpec,
    DailyBudgetGuard,
    compile_document,
)

rubric = RubricSpec(
    rubric_id="CONTRACT_AUTORENEWAL_AUDIT",
    description="Detect binding auto-renewal traps in vendor agreements.",
    questions=(
        RubricQuestion("q_auto", "Does the agreement automatically renew unless notice is given?", polarity=+1),
        RubricQuestion("q_notice", "Is the cancellation notice window 60 days or longer?", polarity=+1),
        RubricQuestion("q_optout", "Does the document explicitly waive auto-renewal?", polarity=0),  # hard veto
    ),
    positive_threshold=2.0,
    positive_label="HIGH_RISK_AUTORENEWAL",
    abstain_label="NO_FLAG",
    allow_negative=False,
)

doc = DocumentInput(
    doc_id="msa-2026-01",
    raw_text="Acme Cloud Inc. agreements automatically renew for successive 12-month terms unless written notice is received at least 90 days prior to expiration.",
    entity_terms=("Acme Cloud Inc.", "Acme"),
)

backend = GeminiBackend(model_id="gemini-2.5-flash")  # reads GEMINI_API_KEY
result = compile_document(doc, rubric, backend, budget=DailyBudgetGuard(daily_cap_usd=5.0))

print(result.status, result.verdict, result.consistency_passed)
```

---

## Included Zero-SDK Backends

* `GeminiBackend` — `generativelanguage.googleapis.com` (`temperature=0.0`, `responseSchema`)
* `OpenAIBackend` — `api.openai.com` (`temperature=0.0`, strict `json_schema`)
* `AnthropicBackend` — `api.anthropic.com` (`temperature=0.0`, forced tool schema)
* `OllamaBackend` — `http://127.0.0.1:11434` (local offline inference)
* `CallableBackend` — Drop-in adapter for unit tests or custom model routers

## License

MIT — see [LICENSE](LICENSE).

---

*Extracted from open verification tooling at [Starling Quantitative](https://starlingquant.com).*
