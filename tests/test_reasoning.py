"""Tests for the llama.cpp Plus reasoning helpers."""

from typing import Any

import pytest

from custom_components.llama_cpp_plus.const import (
    CONF_EXTRA_BODY,
    CONF_REASONING_EFFORT,
    CONF_THINKING,
)
from custom_components.llama_cpp_plus.reasoning import (
    InvalidExtraBody,
    build_request_kwargs,
    parse_extra_body,
    strip_reasoning,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (None, {}),
        ("", {}),
        ("   \n", {}),
        ('{"top_k": 20}', {"top_k": 20}),
        ('{"chat_template_kwargs": {"a": true}}', {"chat_template_kwargs": {"a": True}}),
    ],
)
def test_parse_extra_body(text: str | None, expected: dict[str, Any]) -> None:
    """Test parsing valid extra bodies."""
    assert parse_extra_body(text) == expected


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("{not json", "Expecting property name"),
        ("[1, 2]", "must be a JSON object"),
        ('"text"', "must be a JSON object"),
        ('{"model": "x", "stream": true}', "must not set model, stream"),
    ],
)
def test_parse_invalid_extra_body(text: str, match: str) -> None:
    """Test invalid extra bodies are rejected."""
    with pytest.raises(InvalidExtraBody, match=match):
        parse_extra_body(text)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {}),
        ({CONF_THINKING: "default", CONF_REASONING_EFFORT: "default"}, {}),
        (
            {CONF_THINKING: "on"},
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        ),
        (
            {CONF_THINKING: "off"},
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        ),
        ({CONF_REASONING_EFFORT: "none"}, {"reasoning_effort": "none"}),
        ({CONF_REASONING_EFFORT: "high"}, {"reasoning_effort": "high"}),
        (
            {CONF_EXTRA_BODY: '{"top_k": 20}'},
            {"extra_body": {"top_k": 20}},
        ),
        (
            # The thinking setting wins over the extra body, other keys stay
            {
                CONF_THINKING: "off",
                CONF_EXTRA_BODY: (
                    '{"chat_template_kwargs": {"enable_thinking": true, "x": 1},'
                    ' "min_p": 0}'
                ),
            },
            {
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": False, "x": 1},
                    "min_p": 0,
                }
            },
        ),
        (
            # Model default leaves the extra body untouched
            {
                CONF_THINKING: "default",
                CONF_EXTRA_BODY: '{"chat_template_kwargs": {"enable_thinking": true}}',
            },
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        ),
    ],
)
def test_build_request_kwargs(
    options: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Test building request keyword arguments from options."""
    assert build_request_kwargs(options) == expected


def test_build_request_kwargs_invalid_extra_body() -> None:
    """Test an invalid stored extra body raises."""
    with pytest.raises(InvalidExtraBody):
        build_request_kwargs({CONF_EXTRA_BODY: "nope"})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello", "Hello"),
        ("", ""),
        ("<think>reasoning</think>\n\nHello", "Hello"),
        ("<think>\na\n</think><think>b</think> Hi ", "Hi"),
        ("reasoning without start tag\n</think>\nAnswer", "Answer"),
        ('{"a": "<b>"}', '{"a": "<b>"}'),
    ],
)
def test_strip_reasoning(text: str, expected: str) -> None:
    """Test removing reasoning from content."""
    assert strip_reasoning(text) == expected
