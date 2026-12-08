"""Reasoning and extra request options for llama.cpp Plus.

Turns the per-subentry options (thinking, reasoning effort, extra body) into
keyword arguments for ``client.chat.completions.create``.
"""

from collections.abc import Mapping
import json
import re
from typing import Any

from .const import (
    CONF_EXTRA_BODY,
    CONF_REASONING_EFFORT,
    CONF_THINKING,
    EXTRA_BODY_RESERVED_KEYS,
    REASONING_EFFORT_DEFAULT,
    THINKING_OFF,
    THINKING_ON,
)

# Reasoning that ends up inside the content (e.g. llama-server started with
# --reasoning-format none). Qwen3 templates may open the <think> tag in the
# prompt, so the content can start right after it and only hold the end tag.
_THINK_END_TAG = "</think>"
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class InvalidExtraBody(ValueError):
    """The extra body is not a valid JSON object."""


def parse_extra_body(text: str | None) -> dict[str, Any]:
    """Parse the extra body JSON text into a dict.

    Raises InvalidExtraBody when the text is not a JSON object or sets a
    request field that the integration manages itself.
    """
    if text is None or not text.strip():
        return {}
    try:
        value = json.loads(text)
    except ValueError as err:
        raise InvalidExtraBody(str(err)) from err
    if not isinstance(value, dict):
        raise InvalidExtraBody("Extra body must be a JSON object")
    if reserved := sorted(EXTRA_BODY_RESERVED_KEYS.intersection(value)):
        raise InvalidExtraBody(f"Extra body must not set {', '.join(reserved)}")
    return value


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge override into a copy of base, recursing into nested dicts."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def build_request_kwargs(options: Mapping[str, Any]) -> dict[str, Any]:
    """Return extra keyword arguments for the chat completions request.

    The extra body JSON is the base; the thinking setting is merged over it,
    so other chat_template_kwargs from the extra body are kept.
    """
    kwargs: dict[str, Any] = {}

    extra_body = parse_extra_body(options.get(CONF_EXTRA_BODY))

    thinking = options.get(CONF_THINKING)
    if thinking in (THINKING_ON, THINKING_OFF):
        extra_body = _deep_merge(
            extra_body,
            {"chat_template_kwargs": {"enable_thinking": thinking == THINKING_ON}},
        )

    if extra_body:
        kwargs["extra_body"] = extra_body

    effort = options.get(CONF_REASONING_EFFORT)
    if effort and effort != REASONING_EFFORT_DEFAULT:
        kwargs["reasoning_effort"] = effort

    return kwargs


def strip_reasoning(text: str) -> str:
    """Remove reasoning that the server left inside the answer content."""
    if _THINK_END_TAG not in text:
        return text
    text = _THINK_BLOCK.sub("", text)
    # An unmatched end tag means the opening tag was part of the prompt
    if _THINK_END_TAG in text:
        text = text.rsplit(_THINK_END_TAG, 1)[1]
    return text.strip()
