"""Tests for the llama.cpp Plus config flow."""

from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import openai
import pytest
from pytest_homeassistant.common import MockConfigEntry

from homeassistant import config_entries
from custom_components.llama_cpp_plus.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_EXTRA_BODY,
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_RECOMMENDED,
    CONF_STREAMING,
    CONF_TEMPERATURE,
    CONF_THINKING,
    CONF_TOP_P,
    DEFAULT_MODEL,
    DOMAIN,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import llm

RECOMMENDED_OPTIONS = {
    CONF_RECOMMENDED: True,
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_CHAT_MODEL: DEFAULT_MODEL,
}


@pytest.fixture(name="mock_setup")
def mock_setup(hass: HomeAssistant) -> Generator[AsyncMock]:
    """Mock the setup of the integration."""
    with patch(
        f"custom_components.{DOMAIN}.async_setup_entry", return_value=None
    ) as mock_setup_entry:
        yield mock_setup_entry


async def test_config_flow(
    hass: HomeAssistant,
    mock_setup: AsyncMock,
) -> None:
    """Test selecting a model in the configuration flow."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result.get("type") is FlowResultType.FORM
    assert not result.get("errors")

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_API_KEY: "sk-0000000000000000000",
            CONF_BASE_URL: "http://localhost:8080/v1",
        },
    )
    assert result.get("type") is FlowResultType.FORM
    assert not result.get("errors")

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_CHAT_MODEL: "gpt-4",
        },
    )
    await hass.async_block_till_done()

    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "http://localhost:8080/v1"
    assert result.get("data") == {
        CONF_API_KEY: "sk-0000000000000000000",
        CONF_BASE_URL: "http://localhost:8080/v1",
        CONF_STREAMING: True,
    }
    assert result["options"] == {}
    assert result["subentries"] == [
        {
            "subentry_type": "conversation",
            "data": {
                **RECOMMENDED_OPTIONS,
                CONF_CHAT_MODEL: "gpt-4",
            },
            "title": "Gpt 4",
            "unique_id": None,
        },
        {
            "subentry_type": "ai_task_data",
            "data": {
                CONF_RECOMMENDED: True,
                CONF_CHAT_MODEL: "gpt-4",
                CONF_THINKING: "off",
            },
            "title": "Gpt 4 AI Task",
            "unique_id": None,
        },
    ]

    assert len(mock_setup.mock_calls) == 1


@pytest.mark.parametrize(
    ("side_effect", "expected_error"),
    [
        (
            openai.APIConnectionError(
                request=httpx2.Request(method="POST", url="test")
            ),
            "cannot_connect",
        ),
        (
            openai.AuthenticationError(
                message="Invalid key",
                response=httpx2.Response(
                    status_code=401,
                    request=httpx2.Request(method="POST", url="test"),
                ),
                body=None,
            ),
            "invalid_auth",
        ),
        (
            openai.OpenAIError("Generic error"),
            "api_error",
        ),
    ],
)
async def test_config_flow_fail_completion(
    hass: HomeAssistant,
    mock_setup: AsyncMock,
    mock_completion: AsyncMock,
    side_effect: Exception,
    expected_error: str,
) -> None:
    """Test config flow where the API completion validation fails."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result.get("type") is FlowResultType.FORM
    assert not result.get("errors")

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_API_KEY: "sk-0000000000000000000",
            CONF_BASE_URL: "http://localhost:8080/v1",
        },
    )
    assert result.get("type") is FlowResultType.FORM
    assert not result.get("errors")

    mock_completion.side_effect = side_effect

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_CHAT_MODEL: "gpt-4",
        },
    )
    await hass.async_block_till_done()

    assert result.get("type") is FlowResultType.FORM
    assert result.get("errors") == {"base": expected_error}

    assert len(mock_setup.mock_calls) == 0

    mock_completion.side_effect = None
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_CHAT_MODEL: "gpt-4",
        },
    )
    await hass.async_block_till_done()

    assert result.get("type") is FlowResultType.CREATE_ENTRY


async def test_config_flow_no_streaming(
    hass: HomeAssistant,
    mock_setup: AsyncMock,
    mock_completion: AsyncMock,
) -> None:
    """Test config flow where the API does not support streaming."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result.get("type") is FlowResultType.FORM
    assert not result.get("errors")

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_API_KEY: "sk-0000000000000000000",
            CONF_BASE_URL: "http://localhost:8080/v1",
        },
    )
    assert result.get("type") is FlowResultType.FORM
    assert not result.get("errors")

    def fail_streaming(stream: bool | None = None, **kwargs: Any) -> None:
        """Allow first check to succeed by fail streaming."""
        if stream:
            raise openai.OpenAIError("Invalid request")

    mock_completion.side_effect = fail_streaming

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_CHAT_MODEL: "gpt-4",
        },
    )
    await hass.async_block_till_done()

    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "http://localhost:8080/v1"
    assert result.get("data") == {
        CONF_API_KEY: "sk-0000000000000000000",
        CONF_BASE_URL: "http://localhost:8080/v1",
        CONF_STREAMING: False,
    }
    assert result["subentries"] == [
        {
            "subentry_type": "conversation",
            "data": {
                **RECOMMENDED_OPTIONS,
                CONF_CHAT_MODEL: "gpt-4",
            },
            "title": "Gpt 4",
            "unique_id": None,
        },
        {
            "subentry_type": "ai_task_data",
            "data": {
                CONF_RECOMMENDED: True,
                CONF_CHAT_MODEL: "gpt-4",
                CONF_THINKING: "off",
            },
            "title": "Gpt 4 AI Task",
            "unique_id": None,
        },
    ]

    assert len(mock_setup.mock_calls) == 1


@pytest.mark.usefixtures("setup_integration")
async def test_creating_conversation_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a conversation subentry."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    assert not result["errors"]

    # Advanced options are hidden when recommended and must not be saved
    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            **RECOMMENDED_OPTIONS,
            CONF_MAX_TOKENS: 500,
            CONF_TEMPERATURE: 0.5,
            CONF_TOP_P: 0.9,
        },
    )
    await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.CREATE_ENTRY
    assert result2["title"] == "Gpt 3.5 Turbo"

    assert result2["data"] == RECOMMENDED_OPTIONS


@pytest.mark.usefixtures("setup_integration")
async def test_creating_conversation_subentry_not_loaded(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a conversation subentry when entry is not loaded."""
    await hass.config_entries.async_unload(mock_config_entry.entry_id)
    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        return_value=[],
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": config_entries.SOURCE_USER},
        )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "entry_not_loaded"


@pytest.mark.usefixtures("setup_integration")
async def test_creating_conversation_subentry_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a conversation subentry handles connection errors."""
    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        side_effect=openai.APIConnectionError(request=None),
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": config_entries.SOURCE_USER},
        )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_connect"


@pytest.mark.usefixtures("setup_integration")
async def test_creating_conversation_subentry_advanced(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a conversation subentry with custom/advanced settings."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"

    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_RECOMMENDED: False,
            CONF_CHAT_MODEL: "gpt-4",
            CONF_PROMPT: "Custom instructions",
            CONF_MAX_TOKENS: 500,
            CONF_TEMPERATURE: 0.5,
            CONF_TOP_P: 0.9,
        },
    )
    await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.CREATE_ENTRY
    assert result2["title"] == "Gpt 4"
    assert result2["data"] == {
        CONF_RECOMMENDED: False,
        CONF_CHAT_MODEL: "gpt-4",
        CONF_PROMPT: "Custom instructions",
        CONF_MAX_TOKENS: 500,
        CONF_TEMPERATURE: 0.5,
        CONF_TOP_P: 0.9,
    }


async def test_config_flow_model_selection_fallbacks(
    hass: HomeAssistant,
    mock_setup: AsyncMock,
) -> None:
    """Test model selection fallback options through the config flow."""
    # 1. Test empty list fallback (should fallback to DEFAULT_MODEL)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    async def mock_empty_list(*args, **kwargs):
        return
        yield

    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        side_effect=mock_empty_list,
    ):
        result2 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_BASE_URL: "http://localhost:8080/v1",
            },
        )
        assert result2["type"] is FlowResultType.FORM
        assert result2["step_id"] == "model"
        schema = result2["data_schema"].schema
        chat_model_key = next(k for k in schema if k == CONF_CHAT_MODEL)
        assert chat_model_key.description["suggested_value"] == DEFAULT_MODEL

    # 2. Test no recommended models match fallback (should select first model in the list)
    result_custom = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    model1 = MagicMock()
    model1.id = "my-custom-model-1"
    model2 = MagicMock()
    model2.id = "my-custom-model-2"

    async def mock_custom_list(*args, **kwargs):
        yield model1
        yield model2

    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        side_effect=mock_custom_list,
    ):
        result3 = await hass.config_entries.flow.async_configure(
            result_custom["flow_id"],
            {
                CONF_BASE_URL: "http://localhost:8080/v1",
            },
        )
        assert result3["type"] is FlowResultType.FORM
        assert result3["step_id"] == "model"
        schema = result3["data_schema"].schema
        chat_model_key = next(k for k in schema if k == CONF_CHAT_MODEL)
        assert chat_model_key.description["suggested_value"] == "my-custom-model-1"


@pytest.mark.usefixtures("mock_setup")
async def test_config_flow_connection_errors(
    hass: HomeAssistant,
) -> None:
    """Test config flow handles connection validation errors."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    # 1. Test AuthenticationError
    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        side_effect=openai.AuthenticationError(
            message="Invalid Key",
            response=httpx2.Response(
                status_code=401,
                request=httpx2.Request(method="GET", url="test"),
            ),
            body=None,
        ),
    ):
        result2 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_BASE_URL: "http://localhost:8080/v1",
            },
        )
        assert result2["type"] is FlowResultType.FORM
        assert result2["errors"] == {"base": "invalid_auth"}

    # 2. Test APIConnectionError
    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        side_effect=openai.APIConnectionError(
            request=httpx2.Request(method="GET", url="test")
        ),
    ):
        result3 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_BASE_URL: "http://localhost:8080/v1",
            },
        )
        assert result3["type"] is FlowResultType.FORM
        assert result3["errors"] == {"base": "cannot_connect"}

    # 3. Test OpenAIError (Generic API errors)
    with patch(
        "custom_components.llama_cpp_plus.config_flow.openai.resources.models.AsyncModels.list",
        side_effect=openai.OpenAIError("generic error"),
    ):
        result4 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_BASE_URL: "http://localhost:8080/v1",
            },
        )
        assert result4["type"] is FlowResultType.FORM
        assert result4["errors"] == {"base": "api_error"}

    result5 = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_BASE_URL: "http://localhost:8080/v1",
        },
    )
    assert result5["type"] is FlowResultType.FORM
    assert result5["step_id"] == "model"

    result6 = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_CHAT_MODEL: "gpt-4",
        },
    )
    await hass.async_block_till_done()

    assert result6["type"] is FlowResultType.CREATE_ENTRY


@pytest.mark.usefixtures("setup_integration")
async def test_reconfiguring_conversation_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test reconfiguring an existing conversation subentry."""
    subentry = list(mock_config_entry.subentries.values())[0]

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": "reconfigure", "subentry_id": subentry.subentry_id},
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"

    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_RECOMMENDED: False,
            CONF_CHAT_MODEL: "gpt-4",
            CONF_PROMPT: "New prompt",
        },
    )
    await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.ABORT
    assert result2["reason"] == "reconfigure_successful"

    updated_subentry = list(mock_config_entry.subentries.values())[0]
    assert updated_subentry.title == "Gpt 4"
    assert updated_subentry.data[CONF_CHAT_MODEL] == "gpt-4"
    assert updated_subentry.data[CONF_PROMPT] == "New prompt"
    assert CONF_STREAMING not in updated_subentry.data


async def test_subentry_options_entry_not_loaded(
    hass: HomeAssistant,
    setup_integration: None,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test options flow aborts if config entry is not loaded."""
    subentry = list(mock_config_entry.subentries.values())[0]

    await hass.config_entries.async_unload(mock_config_entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": "reconfigure", "subentry_id": subentry.subentry_id},
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "entry_not_loaded"


async def test_reconfiguring_conversation_subentry_connection_error(
    hass: HomeAssistant,
    setup_integration: None,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test reconfiguring subentry aborts if model listing fails."""
    subentry = list(mock_config_entry.subentries.values())[0]

    with patch(
        "openai.resources.models.AsyncModels.list",
        side_effect=openai.APIConnectionError(request=None),
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": "reconfigure", "subentry_id": subentry.subentry_id},
        )
        assert result["type"] is FlowResultType.ABORT
        assert result["reason"] == "cannot_connect"


@pytest.mark.usefixtures("setup_integration")
async def test_reconfiguring_conversation_subentry_validation_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test reconfiguring subentry shows form with error if model validation fails."""
    subentry = list(mock_config_entry.subentries.values())[0]

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": "reconfigure", "subentry_id": subentry.subentry_id},
    )
    assert result["type"] is FlowResultType.FORM

    with patch(
        "openai.resources.chat.completions.AsyncCompletions.create",
        side_effect=openai.OpenAIError("generic error"),
    ):
        result2 = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_RECOMMENDED: False,
                CONF_CHAT_MODEL: "gpt-4",
                CONF_PROMPT: "New prompt",
            },
        )
        assert result2["type"] is FlowResultType.FORM
        assert result2["errors"] == {"base": "api_error"}

    result3 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_RECOMMENDED: False,
            CONF_CHAT_MODEL: "gpt-4",
            CONF_PROMPT: "New prompt",
        },
    )
    await hass.async_block_till_done()

    assert result3["type"] is FlowResultType.ABORT
    assert result3["reason"] == "reconfigure_successful"


@pytest.mark.usefixtures("mock_setup")
async def test_config_flow_unexpected_exception(
    hass: HomeAssistant,
) -> None:
    """Test user step handles unexpected exception by showing unknown error."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"

    with patch(
        "custom_components.llama_cpp_plus.config_flow.async_create_client",
        side_effect=RuntimeError("Unexpected error"),
    ):
        result2 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_BASE_URL: "http://localhost:8080/v1",
            },
        )
        assert result2["type"] is FlowResultType.FORM
        assert result2["errors"] == {"base": "unknown"}

    result3 = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_BASE_URL: "http://localhost:8080/v1",
        },
    )
    assert result3["type"] is FlowResultType.FORM
    assert result3["step_id"] == "model"

    result4 = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_CHAT_MODEL: "gpt-4",
        },
    )
    await hass.async_block_till_done()

    assert result4["type"] is FlowResultType.CREATE_ENTRY


async def test_reauth_flow(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_setup: AsyncMock,
    mock_models_list: AsyncMock,
) -> None:
    """Test the reauthentication flow."""
    result = await mock_config_entry.start_reauth_flow(hass)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["description_placeholders"] == {
        "name": "llama.cpp Plus",
        CONF_BASE_URL: "http://localhost:8080/v1",
    }

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "sk-new-key"}
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert mock_config_entry.data == {
        CONF_API_KEY: "sk-new-key",
        CONF_BASE_URL: "http://localhost:8080/v1",
    }
    assert mock_models_list.call_count == 1
    assert len(mock_setup.mock_calls) == 1


@pytest.mark.parametrize(
    "api_key",
    [
        pytest.param("sk-new-key", id="changed_key"),
        pytest.param("sk-0000000000000000000", id="same_key"),
    ],
)
@pytest.mark.usefixtures("setup_integration")
async def test_reauth_flow_loaded_entry_reloads_once(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_models_list: AsyncMock,
    api_key: str,
) -> None:
    """Test reauth of a loaded entry reloads it exactly once."""
    assert mock_config_entry.state is config_entries.ConfigEntryState.LOADED
    mock_models_list.reset_mock()

    result = await mock_config_entry.start_reauth_flow(hass)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: api_key}
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert mock_config_entry.data[CONF_API_KEY] == api_key
    assert mock_config_entry.state is config_entries.ConfigEntryState.LOADED
    # One call validates the key in the flow, one comes from the single reload
    assert mock_models_list.call_count == 2


@pytest.mark.parametrize(
    ("side_effect", "expected_error"),
    [
        pytest.param(
            openai.AuthenticationError(
                message="Invalid Key",
                response=httpx2.Response(
                    status_code=401,
                    request=httpx2.Request(method="GET", url="test"),
                ),
                body=None,
            ),
            "invalid_auth",
            id="invalid_auth",
        ),
        pytest.param(
            openai.APIConnectionError(request=httpx2.Request(method="GET", url="test")),
            "cannot_connect",
            id="cannot_connect",
        ),
        pytest.param(openai.OpenAIError("generic error"), "api_error", id="api_error"),
        pytest.param(RuntimeError("Unexpected error"), "unknown", id="unknown"),
    ],
)
@pytest.mark.usefixtures("mock_setup")
async def test_reauth_flow_errors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_models_list: AsyncMock,
    side_effect: Exception,
    expected_error: str,
) -> None:
    """Test reauth flow errors and recovery."""
    result = await mock_config_entry.start_reauth_flow(hass)

    mock_models_list.side_effect = side_effect
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "sk-new-key"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["errors"] == {"base": expected_error}

    mock_models_list.side_effect = None
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: "sk-new-key"}
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert mock_config_entry.data[CONF_API_KEY] == "sk-new-key"


def _suggested_values(result: Any) -> dict[str, Any]:
    """Return the suggested values of a form, by field name."""
    return {
        str(key): (key.description or {}).get("suggested_value")
        for key in result["data_schema"].schema
    }


@pytest.mark.usefixtures("setup_integration")
async def test_creating_ai_task_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating an AI Task subentry, with thinking off by default."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_data"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    suggested = _suggested_values(result)
    assert CONF_PROMPT not in suggested
    assert CONF_LLM_HASS_API not in suggested
    assert suggested[CONF_THINKING] == "off"
    assert suggested[CONF_CHAT_MODEL] == DEFAULT_MODEL

    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_RECOMMENDED: True,
            CONF_CHAT_MODEL: "qwen3-8b",
            CONF_THINKING: "off",
            CONF_REASONING_EFFORT: "none",
        },
    )
    await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.CREATE_ENTRY
    assert result2["title"] == "Qwen3 8b AI Task"
    assert result2["data"] == {
        CONF_RECOMMENDED: True,
        CONF_CHAT_MODEL: "qwen3-8b",
        CONF_THINKING: "off",
        CONF_REASONING_EFFORT: "none",
    }


@pytest.mark.usefixtures("setup_integration")
async def test_conversation_subentry_reasoning_options(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test thinking and reasoning effort are kept in recommended mode."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )
    suggested = _suggested_values(result)
    assert suggested[CONF_THINKING] is None
    assert CONF_PROMPT in suggested

    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            **RECOMMENDED_OPTIONS,
            CONF_THINKING: "on",
            CONF_REASONING_EFFORT: "high",
            CONF_EXTRA_BODY: '{"top_k": 20}',
        },
    )
    await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.CREATE_ENTRY
    # The extra body is an advanced option, hidden in recommended mode
    assert result2["data"] == {
        **RECOMMENDED_OPTIONS,
        CONF_THINKING: "on",
        CONF_REASONING_EFFORT: "high",
    }


@pytest.mark.parametrize("subentry_type", ["conversation", "ai_task_data"])
@pytest.mark.usefixtures("setup_integration")
async def test_subentry_invalid_extra_body(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_completion: AsyncMock,
    subentry_type: str,
) -> None:
    """Test an invalid extra body is rejected before calling the server."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, subentry_type),
        context={"source": config_entries.SOURCE_USER},
    )
    mock_completion.reset_mock()

    user_input = {
        CONF_RECOMMENDED: False,
        CONF_CHAT_MODEL: "gpt-4",
        CONF_THINKING: "off",
        CONF_EXTRA_BODY: '{"model": "other"}',
    }
    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"], user_input
    )

    assert result2["type"] is FlowResultType.FORM
    assert result2["errors"] == {CONF_EXTRA_BODY: "invalid_extra_body"}
    assert mock_completion.call_count == 0
    assert _suggested_values(result2)[CONF_EXTRA_BODY] == '{"model": "other"}'

    result3 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {**user_input, CONF_EXTRA_BODY: '{"top_k": 20, "min_p": 0}'},
    )
    await hass.async_block_till_done()

    assert result3["type"] is FlowResultType.CREATE_ENTRY
    assert result3["data"][CONF_EXTRA_BODY] == '{"top_k": 20, "min_p": 0}'


@pytest.mark.usefixtures("setup_integration")
async def test_reconfiguring_ai_task_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test reconfiguring an existing AI Task subentry."""
    subentry = next(
        subentry
        for subentry in mock_config_entry.subentries.values()
        if subentry.subentry_type == "ai_task_data"
    )

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_data"),
        context={"source": "reconfigure", "subentry_id": subentry.subentry_id},
    )
    assert result["type"] is FlowResultType.FORM
    assert _suggested_values(result)[CONF_THINKING] == "off"

    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_RECOMMENDED: True,
            CONF_CHAT_MODEL: "gpt-4",
            CONF_THINKING: "on",
        },
    )
    await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.ABORT
    assert result2["reason"] == "reconfigure_successful"
    updated = mock_config_entry.subentries[subentry.subentry_id]
    assert updated.title == "Gpt 4 AI Task"
    assert updated.data == {
        CONF_RECOMMENDED: True,
        CONF_CHAT_MODEL: "gpt-4",
        CONF_THINKING: "on",
    }
