"""deterministic-sandwich: Anti-hallucination LLM document verification harness."""

from deterministic_sandwich.backends import (
    AnthropicBackend,
    BackendResponse,
    CallableBackend,
    GeminiBackend,
    ModelBackend,
    OllamaBackend,
    OpenAIBackend,
)
from deterministic_sandwich.blinder import (
    BlindedDocument,
    blind_document,
    detect_prompt_injection,
    strip_html_and_normalize,
)
from deterministic_sandwich.compiler import (
    DailyBudgetGuard,
    SandwichResult,
    compile_document,
)
from deterministic_sandwich.rubric import (
    DocumentInput,
    RubricQuestion,
    RubricSpec,
    build_json_schema,
    build_prompt,
    check_two_pass_consistency,
    evaluate_rubric_response,
    verify_verbatim_quote,
)

__all__ = [
    "AnthropicBackend",
    "BackendResponse",
    "BlindedDocument",
    "CallableBackend",
    "DailyBudgetGuard",
    "DocumentInput",
    "GeminiBackend",
    "ModelBackend",
    "OllamaBackend",
    "OpenAIBackend",
    "RubricQuestion",
    "RubricSpec",
    "SandwichResult",
    "blind_document",
    "build_json_schema",
    "build_prompt",
    "check_two_pass_consistency",
    "compile_document",
    "detect_prompt_injection",
    "evaluate_rubric_response",
    "strip_html_and_normalize",
    "verify_verbatim_quote",
]
__version__ = "0.1.0"
