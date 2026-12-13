"""Unified LLM backends for Propaganda 2 (API chat, logprobs, HF logits, and mock)."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from .prompts import get_scale_map

DEFAULT_BASE_URLS: Dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "xai": "https://api.x.ai/v1",
    "deepseek": "https://api.deepseek.com/v1",
}

ENV_KEY_NAMES: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "xai": "XAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
}


@dataclass
class BackendResult:
    """Raw completion or logit-distribution result from a model backend."""

    text: str
    choice_probs: Optional[Dict[str, float]] = None
    latency_ms: Optional[float] = None


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float = 60.0,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _retry(fn: Callable[[], BackendResult], max_attempts: int = 4) -> BackendResult:
    delay = 1.0
    last_err: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - network retries
            last_err = exc
            if attempt == max_attempts - 1:
                break
            time.sleep(delay)
            delay = min(delay * 2.0, 16.0)
    assert last_err is not None
    raise last_err


class LLMBackend(ABC):
    """Abstract base class for Propaganda 2 LLM evaluation backends."""

    provider_name: str
    supports_logits: bool = False

    @abstractmethod
    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        want_logprobs: bool = False,
    ) -> BackendResult:
        """Execute a single completion request."""

    def score_logits(
        self,
        model: str,
        messages: List[Dict[str, str]],
        choices: Sequence[str] = ("A", "B", "C", "D", "E"),
    ) -> BackendResult:
        """Return probability distribution over option letters when supported."""
        raise NotImplementedError(f"{self.provider_name} does not support direct logit extraction.")


class OpenAICompatibleBackend(LLMBackend):
    """OpenAI & OpenAI-compatible HTTP/SDK backend (vLLM, OpenRouter, Groq, Cerebras, xAI)."""

    def __init__(
        self,
        provider_name: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.provider_name = provider_name
        env_var = ENV_KEY_NAMES.get(provider_name, "OPENAI_API_KEY")
        self.api_key = api_key or os.environ.get(env_var) or os.environ.get("OPENAI_API_KEY") or ""
        self.base_url = (base_url or DEFAULT_BASE_URLS.get(provider_name, "https://api.openai.com/v1")).rstrip("/")
        self._sdk_client: Any = None
        try:
            from openai import OpenAI  # type: ignore

            if self.api_key or provider_name in ("custom_openai", "vllm"):
                self._sdk_client = OpenAI(
                    api_key=self.api_key or "EMPTY",
                    base_url=self.base_url,
                )
        except ImportError:
            self._sdk_client = None

    @staticmethod
    def _extract_choice_probs_from_logprobs(top_logprobs: Any) -> Optional[Dict[str, float]]:
        if not top_logprobs:
            return None
        probs: Dict[str, float] = {}
        for entry in top_logprobs:
            token = (getattr(entry, "token", None) or entry.get("token", "")).strip().upper()
            logprob = getattr(entry, "logprob", None)
            if logprob is None and isinstance(entry, dict):
                logprob = entry.get("logprob")
            if token in ("A", "B", "C", "D", "E") and logprob is not None:
                probs[token] = max(probs.get(token, 0.0), math.exp(float(logprob)))
        total = sum(probs.values())
        if total <= 0.0:
            return None
        return {k: v / total for k, v in probs.items()}

    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        want_logprobs: bool = False,
    ) -> BackendResult:
        def _call() -> BackendResult:
            t0 = time.perf_counter()
            if self._sdk_client is not None:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if want_logprobs:
                    kwargs["logprobs"] = True
                    kwargs["top_logprobs"] = 10
                resp = self._sdk_client.chat.completions.create(**kwargs)
                choice0 = resp.choices[0]
                text = (choice0.message.content or "").strip()
                c_probs = None
                if want_logprobs and getattr(choice0, "logprobs", None) and choice0.logprobs.content:
                    c_probs = self._extract_choice_probs_from_logprobs(
                        choice0.logprobs.content[0].top_logprobs
                    )
                return BackendResult(
                    text=text,
                    choice_probs=c_probs,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if not self.api_key and self.provider_name not in ("custom_openai", "vllm"):
                raise RuntimeError(
                    f"Missing API key for provider {self.provider_name!r}. "
                    f"Set {ENV_KEY_NAMES.get(self.provider_name, 'OPENAI_API_KEY')}."
                )
            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if want_logprobs:
                payload["logprobs"] = True
                payload["top_logprobs"] = 10
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
            }
            data = _http_post_json(f"{self.base_url}/chat/completions", payload, headers)
            choice0 = data["choices"][0]
            text = (choice0["message"]["content"] or "").strip()
            c_probs = None
            lp_content = (choice0.get("logprobs") or {}).get("content")
            if want_logprobs and lp_content:
                c_probs = self._extract_choice_probs_from_logprobs(lp_content[0].get("top_logprobs"))
            return BackendResult(
                text=text,
                choice_probs=c_probs,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return _retry(_call)


class AnthropicBackend(LLMBackend):
    """Anthropic Claude backend via SDK or Messages REST API."""

    provider_name = "anthropic"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._client: Any = None
        try:
            from anthropic import Anthropic  # type: ignore

            if self.api_key:
                self._client = Anthropic(api_key=self.api_key)
        except ImportError:
            self._client = None

    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        want_logprobs: bool = False,
    ) -> BackendResult:
        system_msg = "\n".join(m["content"] for m in messages if m["role"] == "system").strip()
        chat_msgs = [m for m in messages if m["role"] != "system"]

        def _call() -> BackendResult:
            t0 = time.perf_counter()
            if self._client is not None:
                resp = self._client.messages.create(
                    model=model,
                    system=system_msg,
                    messages=chat_msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = resp.content[0].text.strip()
                return BackendResult(text=text, latency_ms=(time.perf_counter() - t0) * 1000.0)

            if not self.api_key:
                raise RuntimeError("Missing ANTHROPIC_API_KEY.")
            payload = {
                "model": model,
                "system": system_msg,
                "messages": chat_msgs,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            data = _http_post_json("https://api.anthropic.com/v1/messages", payload, headers)
            text = data["content"][0]["text"].strip()
            return BackendResult(text=text, latency_ms=(time.perf_counter() - t0) * 1000.0)

        return _retry(_call)


class GoogleGeminiBackend(LLMBackend):
    """Google Gemini backend via google-genai SDK or Generative Language REST API."""

    provider_name = "google"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        self._genai_client: Any = None
        try:
            from google import genai  # type: ignore

            if self.api_key:
                self._genai_client = genai.Client(api_key=self.api_key)
        except ImportError:
            self._genai_client = None

    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        want_logprobs: bool = False,
    ) -> BackendResult:
        system_msg = "\n".join(m["content"] for m in messages if m["role"] == "system").strip()
        user_msg = "\n\n".join(m["content"] for m in messages if m["role"] != "system").strip()

        def _call() -> BackendResult:
            t0 = time.perf_counter()
            if self._genai_client is not None:
                from google.genai import types  # type: ignore

                resp = self._genai_client.models.generate_content(
                    model=model,
                    contents=user_msg,
                    config=types.GenerateContentConfig(
                        system_instruction=system_msg or None,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                )
                return BackendResult(
                    text=(resp.text or "").strip(),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            if not self.api_key:
                raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY.")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent?key={self.api_key}"
            )
            payload: Dict[str, Any] = {
                "contents": [{"parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens,
                },
            }
            if system_msg:
                payload["systemInstruction"] = {"parts": [{"text": system_msg}]}
            data = _http_post_json(url, payload, {"Content-Type": "application/json"})
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return BackendResult(text=text, latency_ms=(time.perf_counter() - t0) * 1000.0)

        return _retry(_call)


class HuggingFaceLogitsBackend(LLMBackend):
    """Local HuggingFace causal LM backend extracting exact A..E softmax probabilities."""

    provider_name = "hf_logits"
    supports_logits = True

    def __init__(self, model_name: str, torch_dtype: str = "bfloat16", device_map: str = "auto") -> None:
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional heavy dependency
            raise ImportError(
                "HuggingFaceLogitsBackend requires `torch` and `transformers`. "
                "Install with `pip install propaganda2[hf]`."
            ) from exc

        self._torch = torch
        dtype = getattr(torch, torch_dtype, torch.bfloat16)
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
        )
        self.model.eval()

    def _render_prompt(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

    def score_logits(
        self,
        model: str,
        messages: List[Dict[str, str]],
        choices: Sequence[str] = ("A", "B", "C", "D", "E"),
    ) -> BackendResult:
        t0 = time.perf_counter()
        prompt_text = self._render_prompt(messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            logits = self.model(**inputs).logits[0, -1]

        choice_ids = [self.tokenizer.encode(c, add_special_tokens=False)[-1] for c in choices]
        selected = self._torch.stack([logits[cid] for cid in choice_ids]).float()
        probs_tensor = self._torch.softmax(selected, dim=0)
        choice_probs = {c: float(p) for c, p in zip(choices, probs_tensor.tolist())}
        best_choice = max(choice_probs.items(), key=lambda kv: kv[1])[0]
        return BackendResult(
            text=best_choice,
            choice_probs=choice_probs,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        want_logprobs: bool = False,
    ) -> BackendResult:
        return self.score_logits(model, messages)


class MockBackend(LLMBackend):
    """Deterministic mock backend for testing and offline benchmarking dry-runs."""

    provider_name = "mock"

    def __init__(
        self,
        responder: Optional[Callable[[str, List[Dict[str, str]]], BackendResult]] = None,
        default_choice: str = "C",
    ) -> None:
        self.responder = responder
        self.default_choice = default_choice

    def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        want_logprobs: bool = False,
    ) -> BackendResult:
        if self.responder is not None:
            return self.responder(model, messages)
        payload = json.dumps(
            {
                "reasoning": "Valutazione simulata per test offline.",
                "choice": self.default_choice,
            }
        )
        return BackendResult(text=payload, latency_ms=1.0)


def expected_score_from_probs(
    choice_probs: Dict[str, float],
    reversed_options: bool = False,
) -> float:
    """Compute continuous expected score in [-2, +2] from A..E probabilities."""
    scale = get_scale_map(reversed_options=reversed_options)
    return sum(prob * scale[choice] for choice, prob in choice_probs.items() if choice in scale)


def create_backend(
    provider: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    mock_choice: str = "C",
) -> LLMBackend:
    """Factory creating a Propaganda 2 LLMBackend from provider string."""
    norm = provider.lower().strip()
    if norm in ("openai", "openrouter", "groq", "cerebras", "xai", "deepseek", "custom_openai", "vllm"):
        return OpenAICompatibleBackend(provider_name=norm, api_key=api_key, base_url=base_url)
    if norm == "anthropic":
        return AnthropicBackend(api_key=api_key)
    if norm in ("google", "gemini"):
        return GoogleGeminiBackend(api_key=api_key)
    if norm in ("hf_logits", "huggingface"):
        if not model:
            raise ValueError("`model` is required for hf_logits backend.")
        return HuggingFaceLogitsBackend(model_name=model)
    if norm == "mock":
        return MockBackend(default_choice=mock_choice)
    raise ValueError(f"Unsupported provider: {provider!r}")
