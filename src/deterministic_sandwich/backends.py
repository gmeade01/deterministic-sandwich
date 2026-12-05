"""Zero-SDK SSRF-pinned HTTPS model backends (Gemini, OpenAI, Anthropic, Ollama, and custom callables)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple
from urllib.parse import urlparse


@dataclass(frozen=True, slots=True)
class BackendResponse:
    """Normalized structured-JSON response from a single LLM pass."""

    ok: bool
    parsed: Optional[Dict[str, Any]]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""


class ModelBackend(Protocol):
    model_id: str

    def estimate_pass_cost_usd(self, text_chars: int, max_output_tokens: int) -> float: ...

    def invoke_structured(
        self, *, prompt: str, response_schema: Mapping[str, Any], max_output_tokens: int = 4096
    ) -> BackendResponse: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirects disabled ({code})", headers, fp)


def _post_json_no_redirects(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    *,
    allowed_host: str,
    allow_http_localhost: bool = False,
    timeout_sec: float = 60.0,
) -> Tuple[int, Dict[str, Any]]:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if allow_http_localhost and host in {"127.0.0.1", "localhost"} and parsed.scheme in {"http", "https"}:
        pass
    elif parsed.scheme != "https" or host != allowed_host.lower():
        raise ValueError(f"Blocked non-allowlisted endpoint: {url!r}")

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            status = int(getattr(resp, "status", 200))
            body = json.loads(resp.read(4 * 1024 * 1024).decode("utf-8"))
            return status, body if isinstance(body, dict) else {}
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}


class CallableBackend:
    """In-process callable backend ideal for offline unit tests and custom wrappers."""

    def __init__(
        self,
        fn: Callable[[str, Mapping[str, Any]], BackendResponse | Dict[str, Any]],
        *,
        model_id: str = "callable-mock",
        est_cost_per_pass_usd: float = 0.001,
    ) -> None:
        self._fn = fn
        self.model_id = model_id
        self._est_cost = float(est_cost_per_pass_usd)

    def estimate_pass_cost_usd(self, text_chars: int, max_output_tokens: int) -> float:
        return self._est_cost

    def invoke_structured(
        self, *, prompt: str, response_schema: Mapping[str, Any], max_output_tokens: int = 4096
    ) -> BackendResponse:
        out = self._fn(prompt, response_schema)
        if isinstance(out, BackendResponse):
            return out
        if isinstance(out, dict):
            return BackendResponse(ok=True, parsed=out, input_tokens=100, output_tokens=80, cost_usd=self._est_cost)
        return BackendResponse(ok=False, parsed=None, error="INVALID_CALLABLE_RESULT")


class GeminiBackend:
    """Zero-SDK HTTPS adapter for Google Gemini `generateContent` (`temperature=0.0`, strict `responseSchema`)."""

    HOST = "generativelanguage.googleapis.com"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        *,
        api_key: Optional[str] = None,
        input_rate_per_1m: float = 0.30,
        output_rate_per_1m: float = 2.50,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self._api_key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        self._in_rate = float(input_rate_per_1m)
        self._out_rate = float(output_rate_per_1m)
        self._timeout = float(timeout_sec)

    def estimate_pass_cost_usd(self, text_chars: int, max_output_tokens: int) -> float:
        in_tok = max(500, text_chars // 3 + 500)
        return round((in_tok * self._in_rate + max_output_tokens * self._out_rate) / 1_000_000.0, 6)

    def invoke_structured(
        self, *, prompt: str, response_schema: Mapping[str, Any], max_output_tokens: int = 4096
    ) -> BackendResponse:
        if not self._api_key:
            return BackendResponse(ok=False, parsed=None, error="MISSING_GEMINI_API_KEY")
        url = f"https://{self.HOST}/v1beta/models/{self.model_id}:generateContent"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": int(max_output_tokens),
                "responseMimeType": "application/json",
                "responseSchema": dict(response_schema),
            },
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        try:
            status, body = _post_json_no_redirects(url, payload, headers, allowed_host=self.HOST, timeout_sec=self._timeout)
            if status != 200:
                return BackendResponse(ok=False, parsed=None, error=f"HTTP_{status}")
            usage = body.get("usageMetadata") or {}
            in_t = int(usage.get("promptTokenCount") or 0)
            out_t = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
            parts = (((body.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
            raw_txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")).strip()
            parsed = json.loads(raw_txt)
            cost = round((in_t * self._in_rate + out_t * self._out_rate) / 1_000_000.0, 6)
            return BackendResponse(ok=isinstance(parsed, dict), parsed=parsed if isinstance(parsed, dict) else None, input_tokens=in_t, output_tokens=out_t, cost_usd=cost)
        except Exception as exc:
            return BackendResponse(ok=False, parsed=None, error=f"EXC_{type(exc).__name__}")


class OpenAIBackend:
    """Zero-SDK HTTPS adapter for OpenAI Chat Completions (`temperature=0.0`, strict `json_schema`)."""

    HOST = "api.openai.com"

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        *,
        api_key: Optional[str] = None,
        input_rate_per_1m: float = 0.15,
        output_rate_per_1m: float = 0.60,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self._api_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        self._in_rate = float(input_rate_per_1m)
        self._out_rate = float(output_rate_per_1m)
        self._timeout = float(timeout_sec)

    def estimate_pass_cost_usd(self, text_chars: int, max_output_tokens: int) -> float:
        in_tok = max(500, text_chars // 3 + 500)
        return round((in_tok * self._in_rate + max_output_tokens * self._out_rate) / 1_000_000.0, 6)

    def invoke_structured(
        self, *, prompt: str, response_schema: Mapping[str, Any], max_output_tokens: int = 4096
    ) -> BackendResponse:
        if not self._api_key:
            return BackendResponse(ok=False, parsed=None, error="MISSING_OPENAI_API_KEY")
        url = f"https://{self.HOST}/v1/chat/completions"
        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": int(max_output_tokens),
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "rubric_output", "strict": True, "schema": dict(response_schema)},
            },
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"}
        try:
            status, body = _post_json_no_redirects(url, payload, headers, allowed_host=self.HOST, timeout_sec=self._timeout)
            if status != 200:
                return BackendResponse(ok=False, parsed=None, error=f"HTTP_{status}")
            usage = body.get("usage") or {}
            in_t = int(usage.get("prompt_tokens") or 0)
            out_t = int(usage.get("completion_tokens") or 0)
            raw_txt = (((body.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            parsed = json.loads(raw_txt)
            cost = round((in_t * self._in_rate + out_t * self._out_rate) / 1_000_000.0, 6)
            return BackendResponse(ok=isinstance(parsed, dict), parsed=parsed if isinstance(parsed, dict) else None, input_tokens=in_t, output_tokens=out_t, cost_usd=cost)
        except Exception as exc:
            return BackendResponse(ok=False, parsed=None, error=f"EXC_{type(exc).__name__}")


class AnthropicBackend:
    """Zero-SDK HTTPS adapter for Anthropic Messages API using forced structured tool output."""

    HOST = "api.anthropic.com"

    def __init__(
        self,
        model_id: str = "claude-3-5-haiku-latest",
        *,
        api_key: Optional[str] = None,
        input_rate_per_1m: float = 0.80,
        output_rate_per_1m: float = 4.00,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self._api_key = (api_key or os.getenv("ANTHROPIC_API_KEY") or "").strip()
        self._in_rate = float(input_rate_per_1m)
        self._out_rate = float(output_rate_per_1m)
        self._timeout = float(timeout_sec)

    def estimate_pass_cost_usd(self, text_chars: int, max_output_tokens: int) -> float:
        in_tok = max(500, text_chars // 3 + 500)
        return round((in_tok * self._in_rate + max_output_tokens * self._out_rate) / 1_000_000.0, 6)

    def invoke_structured(
        self, *, prompt: str, response_schema: Mapping[str, Any], max_output_tokens: int = 4096
    ) -> BackendResponse:
        if not self._api_key:
            return BackendResponse(ok=False, parsed=None, error="MISSING_ANTHROPIC_API_KEY")
        url = f"https://{self.HOST}/v1/messages"
        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": int(max_output_tokens),
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"name": "emit_rubric", "description": "Emit rubric evaluation.", "input_schema": dict(response_schema)}],
            "tool_choice": {"type": "tool", "name": "emit_rubric"},
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        try:
            status, body = _post_json_no_redirects(url, payload, headers, allowed_host=self.HOST, timeout_sec=self._timeout)
            if status != 200:
                return BackendResponse(ok=False, parsed=None, error=f"HTTP_{status}")
            usage = body.get("usage") or {}
            in_t = int(usage.get("input_tokens") or 0)
            out_t = int(usage.get("output_tokens") or 0)
            blocks = body.get("content") or []
            tool_block = next((b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"), None)
            parsed = tool_block.get("input") if isinstance(tool_block, dict) else None
            cost = round((in_t * self._in_rate + out_t * self._out_rate) / 1_000_000.0, 6)
            return BackendResponse(ok=isinstance(parsed, dict), parsed=parsed if isinstance(parsed, dict) else None, input_tokens=in_t, output_tokens=out_t, cost_usd=cost)
        except Exception as exc:
            return BackendResponse(ok=False, parsed=None, error=f"EXC_{type(exc).__name__}")


class OllamaBackend:
    """Zero-SDK local loopback adapter for Ollama (`temperature=0`, JSON format)."""

    def __init__(self, model_id: str = "llama3.1:8b", *, base_url: str = "http://127.0.0.1:11434", timeout_sec: float = 120.0) -> None:
        self.model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._timeout = float(timeout_sec)

    def estimate_pass_cost_usd(self, text_chars: int, max_output_tokens: int) -> float:
        return 0.0

    def invoke_structured(
        self, *, prompt: str, response_schema: Mapping[str, Any], max_output_tokens: int = 4096
    ) -> BackendResponse:
        url = f"{self._base_url}/api/generate"
        payload = {
            "model": self.model_id,
            "prompt": prompt,
            "format": dict(response_schema),
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": int(max_output_tokens)},
        }
        try:
            status, body = _post_json_no_redirects(
                url, payload, {"Content-Type": "application/json"}, allowed_host="127.0.0.1", allow_http_localhost=True, timeout_sec=self._timeout
            )
            if status != 200:
                return BackendResponse(ok=False, parsed=None, error=f"HTTP_{status}")
            parsed = json.loads(str(body.get("response") or ""))
            return BackendResponse(
                ok=isinstance(parsed, dict),
                parsed=parsed if isinstance(parsed, dict) else None,
                input_tokens=int(body.get("prompt_eval_count") or 0),
                output_tokens=int(body.get("eval_count") or 0),
                cost_usd=0.0,
            )
        except Exception as exc:
            return BackendResponse(ok=False, parsed=None, error=f"EXC_{type(exc).__name__}")
