"""Two-pass Deterministic Sandwich compiler with worst-case budget firewall."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from deterministic_sandwich.backends import ModelBackend
from deterministic_sandwich.blinder import blind_document
from deterministic_sandwich.rubric import (
    DocumentInput,
    RubricSpec,
    build_json_schema,
    build_prompt,
    check_two_pass_consistency,
    evaluate_rubric_response,
)


class DailyBudgetGuard:
    """In-memory daily USD spend firewall checking worst-case cost before every pass."""

    def __init__(self, daily_cap_usd: float) -> None:
        self.daily_cap_usd = max(0.0, float(daily_cap_usd))
        self._spent_by_day: Dict[str, float] = {}

    def spent(self, day_iso: str) -> float:
        return round(self._spent_by_day.get(day_iso, 0.0), 6)

    def can_spend(self, day_iso: str, estimated_usd: float) -> bool:
        return (self.spent(day_iso) + max(0.0, float(estimated_usd))) <= self.daily_cap_usd + 1e-9

    def record(self, day_iso: str, actual_usd: float) -> None:
        self._spent_by_day[day_iso] = round(self.spent(day_iso) + max(0.0, float(actual_usd)), 6)


@dataclass(frozen=True, slots=True)
class SandwichResult:
    """Immutable audit record produced by `compile_document`."""

    doc_id: str
    rubric_id: str
    model_id: str
    status: str  # VERIFIED | ABSTAIN | QUOTE_FAILED | CONSISTENCY_MISMATCH | INJECTION_BLOCKED | BUDGET_BLOCKED | API_ERROR
    verdict: str
    rubric_score: float
    entity_blinded: bool
    prompt_injection_flagged: bool
    consistency_passed: bool
    pass_a_hash: str
    pass_b_hash: str
    quotes_total: int
    quotes_verified: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    compiled_at_utc: str
    rubric_answers: Dict[str, bool] = field(default_factory=dict)
    verified_quotes: List[Dict[str, Any]] = field(default_factory=list)
    rationale_fields: Dict[str, str] = field(default_factory=dict)
    reject_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compile_document(
    doc: DocumentInput,
    rubric: RubricSpec,
    backend: ModelBackend,
    *,
    budget: Optional[DailyBudgetGuard] = None,
    blind_years: bool = True,
    max_output_tokens: int = 4096,
    enable_pass_b: bool = True,
) -> SandwichResult:
    """Run the full 2-pass Deterministic Sandwich: Blind -> Pass A -> Quote Proof -> Pass B -> Consensus."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    day_iso = now_utc[:10]

    def _emit(**kw: Any) -> SandwichResult:
        defaults = dict(
            doc_id=doc.doc_id,
            rubric_id=rubric.rubric_id,
            model_id=backend.model_id,
            status="ABSTAIN",
            verdict=rubric.abstain_label,
            rubric_score=0.0,
            entity_blinded=True,
            prompt_injection_flagged=False,
            consistency_passed=False,
            pass_a_hash="",
            pass_b_hash="",
            quotes_total=0,
            quotes_verified=0,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            compiled_at_utc=now_utc,
            rubric_answers={},
            verified_quotes=[],
            rationale_fields={},
            reject_reason="",
        )
        defaults.update(kw)
        return SandwichResult(**defaults)

    blinded = blind_document(
        doc.raw_text,
        entity_terms=doc.entity_terms,
        prior_text=doc.prior_text,
        blind_years=blind_years,
    )
    if blinded.prompt_injection_flagged:
        return _emit(status="INJECTION_BLOCKED", prompt_injection_flagged=True, reject_reason="PROMPT_INJECTION_DETECTED")
    if len(blinded.blinded_text) < 30:
        return _emit(status="ABSTAIN", reject_reason="DOCUMENT_TOO_SHORT")

    est_a = backend.estimate_pass_cost_usd(len(blinded.combined_corpus), max_output_tokens)
    if budget is not None and not budget.can_spend(day_iso, est_a):
        return _emit(status="BUDGET_BLOCKED", reject_reason="PASS_A_DAILY_BUDGET_EXCEEDED")

    prompt_a = build_prompt(rubric, blinded.blinded_text, prior_blinded_text=blinded.prior_blinded_text, reverse_questions=False)
    schema_a = build_json_schema(rubric, reverse_questions=False)
    res_a = backend.invoke_structured(prompt=prompt_a, response_schema=schema_a, max_output_tokens=max_output_tokens)
    if budget is not None:
        budget.record(day_iso, res_a.cost_usd)
    if not res_a.ok:
        return _emit(
            status="API_ERROR",
            input_tokens=res_a.input_tokens,
            output_tokens=res_a.output_tokens,
            estimated_cost_usd=res_a.cost_usd,
            reject_reason=f"PASS_A_{res_a.error}",
        )

    eval_a = evaluate_rubric_response(rubric, res_a.parsed, blinded.blinded_text, prior_corpus=blinded.prior_blinded_text)
    if not eval_a["valid_schema"] or eval_a["quote_failed"]:
        return _emit(
            status="QUOTE_FAILED",
            pass_a_hash=eval_a["canonical_hash"],
            quotes_total=eval_a["quotes_total"],
            quotes_verified=eval_a["quotes_verified"],
            input_tokens=res_a.input_tokens,
            output_tokens=res_a.output_tokens,
            estimated_cost_usd=res_a.cost_usd,
            rubric_answers=eval_a["rubric_answers"],
            verified_quotes=eval_a["verified_quotes"],
            reject_reason=eval_a["reject_reason"],
        )

    if eval_a["verdict"] == rubric.abstain_label or not enable_pass_b:
        return _emit(
            status="VERIFIED" if eval_a["verdict"] != rubric.abstain_label else "ABSTAIN",
            verdict=eval_a["verdict"],
            rubric_score=eval_a["rubric_score"],
            consistency_passed=not enable_pass_b and eval_a["verdict"] != rubric.abstain_label,
            pass_a_hash=eval_a["canonical_hash"],
            quotes_total=eval_a["quotes_total"],
            quotes_verified=eval_a["quotes_verified"],
            input_tokens=res_a.input_tokens,
            output_tokens=res_a.output_tokens,
            estimated_cost_usd=res_a.cost_usd,
            rubric_answers=eval_a["rubric_answers"],
            verified_quotes=eval_a["verified_quotes"],
            rationale_fields=eval_a["rationale_fields"],
            reject_reason=eval_a["reject_reason"],
        )

    # Check worst-case budget BEFORE firing Pass B (reversed question order)
    est_b = backend.estimate_pass_cost_usd(len(blinded.combined_corpus), max_output_tokens)
    if budget is not None and not budget.can_spend(day_iso, est_b):
        return _emit(
            status="BUDGET_BLOCKED",
            pass_a_hash=eval_a["canonical_hash"],
            input_tokens=res_a.input_tokens,
            output_tokens=res_a.output_tokens,
            estimated_cost_usd=res_a.cost_usd,
            reject_reason="PASS_B_DAILY_BUDGET_EXCEEDED",
        )

    prompt_b = build_prompt(rubric, blinded.blinded_text, prior_blinded_text=blinded.prior_blinded_text, reverse_questions=True)
    schema_b = build_json_schema(rubric, reverse_questions=True)
    res_b = backend.invoke_structured(prompt=prompt_b, response_schema=schema_b, max_output_tokens=max_output_tokens)
    if budget is not None:
        budget.record(day_iso, res_b.cost_usd)

    tot_in = res_a.input_tokens + res_b.input_tokens
    tot_out = res_a.output_tokens + res_b.output_tokens
    tot_cost = round(res_a.cost_usd + res_b.cost_usd, 6)
    if not res_b.ok:
        return _emit(
            status="API_ERROR",
            pass_a_hash=eval_a["canonical_hash"],
            quotes_total=eval_a["quotes_total"],
            quotes_verified=eval_a["quotes_verified"],
            input_tokens=tot_in,
            output_tokens=tot_out,
            estimated_cost_usd=tot_cost,
            reject_reason=f"PASS_B_{res_b.error}",
        )

    eval_b = evaluate_rubric_response(rubric, res_b.parsed, blinded.blinded_text, prior_corpus=blinded.prior_blinded_text)
    q_tot = eval_a["quotes_total"] + eval_b["quotes_total"]
    q_ver = eval_a["quotes_verified"] + eval_b["quotes_verified"]
    ok_cons, cons_reason = check_two_pass_consistency(
        eval_a, eval_b, require_rationale_fields=rubric.require_rationale_fields
    )
    if not ok_cons:
        return _emit(
            status="CONSISTENCY_MISMATCH",
            rubric_score=eval_a["rubric_score"],
            pass_a_hash=eval_a["canonical_hash"],
            pass_b_hash=eval_b["canonical_hash"],
            quotes_total=q_tot,
            quotes_verified=q_ver,
            input_tokens=tot_in,
            output_tokens=tot_out,
            estimated_cost_usd=tot_cost,
            rubric_answers=eval_a["rubric_answers"],
            verified_quotes=eval_a["verified_quotes"],
            reject_reason=cons_reason,
        )

    return _emit(
        status="VERIFIED",
        verdict=eval_a["verdict"],
        rubric_score=eval_a["rubric_score"],
        consistency_passed=True,
        pass_a_hash=eval_a["canonical_hash"],
        pass_b_hash=eval_b["canonical_hash"],
        quotes_total=q_tot,
        quotes_verified=q_ver,
        input_tokens=tot_in,
        output_tokens=tot_out,
        estimated_cost_usd=tot_cost,
        rubric_answers=eval_a["rubric_answers"],
        verified_quotes=eval_a["verified_quotes"],
        rationale_fields=eval_a["rationale_fields"],
    )
