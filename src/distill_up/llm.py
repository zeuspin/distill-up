from __future__ import annotations

import os
from dataclasses import dataclass
from collections.abc import Iterator

import httpx

from .config import load_env


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2


def load_llm_config(*, fast: bool = False, temperature: float = 0.2) -> LLMConfig:
    load_env()
    custom_key = os.environ.get("DISTILL_UP_LLM_API_KEY")
    model_env = "DISTILL_UP_LLM_FAST_MODEL" if fast else "DISTILL_UP_LLM_MODEL"
    if custom_key:
        return LLMConfig(
            provider=os.environ.get("DISTILL_UP_LLM_PROVIDER", "custom"),
            base_url=os.environ.get("DISTILL_UP_LLM_BASE_URL", "https://api.deepseek.com"),
            api_key=custom_key,
            model=os.environ.get(model_env, os.environ.get("DISTILL_UP_LLM_MODEL", "deepseek-v4-pro")),
            temperature=temperature,
        )
    if os.environ.get("DEEPSEEK_API_KEY"):
        default_model = "deepseek-v4-flash" if fast else "deepseek-v4-pro"
        return LLMConfig(
            "deepseek",
            "https://api.deepseek.com",
            os.environ["DEEPSEEK_API_KEY"],
            os.environ.get(model_env, default_model),
            temperature,
        )
    if os.environ.get("GLM_API_KEY"):
        return LLMConfig("glm", "https://open.bigmodel.cn/api/paas/v4", os.environ["GLM_API_KEY"], "glm-4", temperature)
    raise RuntimeError("No LLM API key found. Set DEEPSEEK_API_KEY, GLM_API_KEY, or DISTILL_UP_LLM_API_KEY.")


def chat(messages: list[dict[str, str]], config: LLMConfig | None = None) -> tuple[str, LLMConfig]:
    config = config or load_llm_config()
    url = config.base_url.rstrip("/") + "/v1/chat/completions"
    response = httpx.post(
        url,
        headers={"Authorization": f"Bearer {config.api_key}"},
        json={"model": config.model, "messages": messages, "temperature": config.temperature},
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"], config


def stream_chat(messages: list[dict[str, str]], config: LLMConfig | None = None) -> Iterator[str]:
    config = config or load_llm_config()
    url = config.base_url.rstrip("/") + "/v1/chat/completions"
    with httpx.stream(
        "POST",
        url,
        headers={"Authorization": f"Bearer {config.api_key}"},
        json={"model": config.model, "messages": messages, "temperature": config.temperature, "stream": True},
        timeout=120,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                data = json_loads(line)
            except ValueError:
                continue
            delta = data.get("choices", [{}])[0].get("delta", {})
            content = delta.get("content")
            if content:
                yield content


def json_loads(value: str) -> dict:
    import json

    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed
