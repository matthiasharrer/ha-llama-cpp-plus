"""Tests for the llama.cpp Plus AI Task platform."""

from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock

from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice, ChoiceDelta
import probatio
import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.llama_cpp_plus.const import (
    CONF_EXTRA_BODY,
    CONF_REASONING_EFFORT,
    CONF_RECOMMENDED,
    CONF_STREAMING,
    CONF_THINKING,
)
from homeassistant.components import ai_task
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er, selector

ENTITY_ID = "ai_task.llama_cpp_plus_ai_task"

STRUCTURE = probatio.Schema(
    {
        probatio.Required("characters"): selector.selector(
            {"text": {"multiple": True}}
        )
    }
)


def _completion(content: str | None, **message_extra: Any) -> ChatCompletion:
    """Return a chat completion with the given content."""
    return ChatCompletion(
        id="chatcmpl-1",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(
                    content=content, role="assistant", **message_extra
                ),
            )
        ],
        created=1700000000,
        model="qwen3",
        object="chat.completion",
    )


def _chunk(delta: ChoiceDelta, finish_reason: Any = None) -> ChatCompletionChunk:
    """Return a stream chunk."""
    return ChatCompletionChunk.model_construct(
        id="chatcmpl-1",
        choices=[
            ChunkChoice.model_construct(
                index=0, delta=delta, finish_reason=finish_reason
            )
        ],
        created=1700000000,
        model="qwen3",
        object="chat.completion.chunk",
    )


@pytest.fixture(autouse=True)
async def mock_setup_integration_fixture(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Set up the integration."""
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()


async def test_entities_per_subentry_type(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test each subentry only gets the entity of its own type."""
    subentry_ids = {
        subentry.subentry_type: subentry.subentry_id
        for subentry in mock_config_entry.subentries.values()
    }
    entries = er.async_entries_for_config_entry(
        entity_registry, mock_config_entry.entry_id
    )
    assert sorted((e.entity_id, e.config_subentry_id) for e in entries) == [
        (ENTITY_ID, subentry_ids["ai_task_data"]),
        (
            "conversation.llama_cpp_plus_conversation",
            subentry_ids["conversation"],
        ),
    ]
    state = hass.states.get(ENTITY_ID)
    assert state is not None
    assert state.attributes["supported_features"] == (
        ai_task.AITaskEntityFeature.GENERATE_DATA
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
    )


async def test_generate_data(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test generating text with the default AI Task options (thinking off)."""
    mock_completion.return_value = _completion("Generated test data")

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Generate test data",
    )

    assert result.data == "Generated test data"
    assert mock_completion.call_count == 1
    kwargs = mock_completion.call_args.kwargs
    assert kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "reasoning_effort" not in kwargs
    user_messages = [m for m in kwargs["messages"] if m["role"] == "user"]
    assert user_messages == [{"role": "user", "content": "Generate test data"}]


async def test_generate_structured_data(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test generating structured data."""
    mock_completion.return_value = _completion('{"characters": ["Mario", "Luigi"]}')

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Generate test data",
        structure=STRUCTURE,
    )

    assert result.data == {"characters": ["Mario", "Luigi"]}
    response_format = mock_completion.call_args.kwargs["response_format"]
    assert response_format == {
        "type": "json_schema",
        "json_schema": {
            "name": "test_task",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "characters": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["characters"],
                "additionalProperties": False,
            },
        },
    }


async def test_generate_structured_data_schema_name(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test the schema name is a valid name for any task name."""
    mock_completion.return_value = _completion('{"characters": []}')

    await ai_task.async_generate_data(
        hass,
        task_name="Wetter für Morgen!",
        entity_id=ENTITY_ID,
        instructions="Generate test data",
        structure=STRUCTURE,
    )

    response_format = mock_completion.call_args.kwargs["response_format"]
    assert response_format["json_schema"]["name"] == "wetter_fur_morgen"


async def test_generate_invalid_structured_data(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test a clean error when the model does not return valid JSON."""
    mock_completion.return_value = _completion("not json")

    with pytest.raises(
        HomeAssistantError,
        match="The model did not return valid JSON for the requested structure",
    ):
        await ai_task.async_generate_data(
            hass,
            task_name="Test Task",
            entity_id=ENTITY_ID,
            instructions="Generate test data",
            structure=STRUCTURE,
        )


async def test_reasoning_content_is_ignored(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test reasoning_content never reaches the result or the JSON parse."""
    mock_completion.return_value = _completion(
        '{"characters": ["Mario"]}',
        reasoning_content='Let me think. {"characters": ["Wrong"]}',
    )

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Generate test data",
        structure=STRUCTURE,
    )

    assert result.data == {"characters": ["Mario"]}


@pytest.mark.parametrize(
    "content",
    [
        '<think>\nI should answer {"characters": []}\n</think>\n\n{"characters": ["Mario"]}',
        'I should answer {"characters": []}\n</think>\n\n{"characters": ["Mario"]}',
    ],
    ids=["think_block", "think_end_tag_only"],
)
async def test_reasoning_in_content_is_removed(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
    content: str,
) -> None:
    """Test reasoning left inside the content is removed before parsing."""
    mock_completion.return_value = _completion(content)

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Generate test data",
        structure=STRUCTURE,
    )

    assert result.data == {"characters": ["Mario"]}


async def test_reasoning_in_text_content_is_removed(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test reasoning left inside the content is removed from text results."""
    mock_completion.return_value = _completion("<think>Hmm.</think>\n\nHello")

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Say hello",
    )

    assert result.data == "Hello"


@pytest.mark.parametrize("config_entry_data", [{CONF_STREAMING: True}])
async def test_streaming_reasoning_content_is_ignored(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test streamed reasoning_content deltas are not part of the result."""

    async def mock_stream() -> AsyncGenerator[ChatCompletionChunk]:
        yield _chunk(
            ChoiceDelta.model_validate(
                {"role": "assistant", "content": None, "reasoning_content": "Hmm, "}
            )
        )
        yield _chunk(
            ChoiceDelta.model_validate(
                {"content": None, "reasoning_content": '{"characters": ["No"]}'}
            )
        )
        yield _chunk(ChoiceDelta(content='{"characters": '))
        yield _chunk(ChoiceDelta(content='["Mario"]}'))
        yield _chunk(ChoiceDelta(), finish_reason="stop")

    mock_completion.return_value = mock_stream()

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Generate test data",
        structure=STRUCTURE,
    )

    assert result.data == {"characters": ["Mario"]}
    assert mock_completion.call_args.kwargs["stream"] is True


@pytest.mark.parametrize(
    ("ai_task_options", "expected_kwargs"),
    [
        (
            {CONF_RECOMMENDED: True, CONF_THINKING: "default"},
            {},
        ),
        (
            {
                CONF_RECOMMENDED: True,
                CONF_THINKING: "on",
                CONF_REASONING_EFFORT: "low",
            },
            {
                "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
                "reasoning_effort": "low",
            },
        ),
        (
            {
                CONF_RECOMMENDED: False,
                CONF_THINKING: "off",
                CONF_REASONING_EFFORT: "default",
                CONF_EXTRA_BODY: '{"top_k": 20, "chat_template_kwargs": {"x": 1}}',
            },
            {
                "extra_body": {
                    "top_k": 20,
                    "chat_template_kwargs": {"x": 1, "enable_thinking": False},
                },
            },
        ),
    ],
    ids=["model_default", "thinking_on_effort_low", "extra_body_merged"],
)
async def test_request_options(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
    expected_kwargs: dict[str, Any],
) -> None:
    """Test the subentry options are sent with the request."""
    mock_completion.return_value = _completion("Done")

    await ai_task.async_generate_data(
        hass,
        task_name="Test Task",
        entity_id=ENTITY_ID,
        instructions="Do it",
    )

    kwargs = mock_completion.call_args.kwargs
    assert {
        key: kwargs[key]
        for key in ("extra_body", "reasoning_effort")
        if key in kwargs
    } == expected_kwargs


@pytest.mark.parametrize(
    "ai_task_options",
    [{CONF_RECOMMENDED: False, CONF_EXTRA_BODY: "[1, 2]"}],
)
async def test_invalid_stored_extra_body(
    hass: HomeAssistant,
    mock_completion: AsyncMock,
) -> None:
    """Test an invalid extra body raises a clean error and sends nothing."""
    with pytest.raises(HomeAssistantError, match="Invalid extra body"):
        await ai_task.async_generate_data(
            hass,
            task_name="Test Task",
            entity_id=ENTITY_ID,
            instructions="Do it",
        )

    assert mock_completion.call_count == 0
