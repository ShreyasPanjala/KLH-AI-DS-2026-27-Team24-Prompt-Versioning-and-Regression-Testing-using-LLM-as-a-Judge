"""Unified LLM API client supporting Groq and Google Gemini with retries and metadata."""

import time
from dataclasses import dataclass

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from groq import APIConnectionError, APITimeoutError, Groq, InternalServerError, RateLimitError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from backend.config import settings


@dataclass
class LLMCompletion:
    text: str
    latency_ms: int
    token_count: int
    provider: str
    model: str


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)):
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (429, 500, 502, 503, 504):
        return True
    return False


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _call_groq_chat(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    response_format: dict | None = None,
    max_tokens: int | None = None,
):
    client = Groq(api_key=api_key, timeout=60.0, max_retries=1)
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return client.chat.completions.create(**kwargs)


@retry(
    retry=retry_if_exception(_is_retryable_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _call_gemini_generate(
    api_key: str,
    model: str,
    system_prompt: str,
    user_input: str,
    temperature: float,
    response_schema=None,
    max_output_tokens: int | None = None,
):
    client = genai.Client(api_key=api_key)
    try:
        config_kwargs: dict = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        return client.models.generate_content(
            model=model,
            contents=user_input,
            config=genai_types.GenerateContentConfig(**config_kwargs),
        )
    finally:
        client.close()


def generate_completion(
    system_prompt: str,
    user_input: str,
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int | None = None,
) -> LLMCompletion:
    """Execute a generation call against Groq or Gemini and return text + metadata."""
    resolved_provider = (provider or settings.default_llm_provider).lower().strip()
    resolved_max_tokens = max_tokens if max_tokens is not None else settings.generator_max_tokens
    start = time.perf_counter()

    if resolved_provider == "groq":
        api_key = settings.groq_api_key
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing in .env")

        resolved_model = model or settings.default_groq_model
        response = _call_groq_chat(
            api_key=api_key,
            model=resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ],
            temperature=temperature,
            max_tokens=resolved_max_tokens,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        usage = getattr(response, "usage", None)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        text = response.choices[0].message.content or ""
        return LLMCompletion(
            text=text,
            latency_ms=latency_ms,
            token_count=total_tokens,
            provider="groq",
            model=resolved_model,
        )

    if resolved_provider == "gemini":
        api_key = settings.gemini_api_key
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing in .env")

        resolved_model = model or settings.default_gemini_model
        response = _call_gemini_generate(
            api_key=api_key,
            model=resolved_model,
            system_prompt=system_prompt,
            user_input=user_input,
            temperature=temperature,
            max_output_tokens=resolved_max_tokens,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        usage_meta = getattr(response, "usage_metadata", None)
        total_tokens = int(getattr(usage_meta, "total_token_count", 0) or 0)
        return LLMCompletion(
            text=response.text or "",
            latency_ms=latency_ms,
            token_count=total_tokens,
            provider="gemini",
            model=resolved_model,
        )

    raise ValueError(f"Invalid provider '{resolved_provider}'. Choose 'groq' or 'gemini'.")
