"""AI Task integration for llama.cpp Plus."""

from json import JSONDecodeError
import logging
from typing import override

from homeassistant.components import ai_task, conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import slugify
from homeassistant.util.json import json_loads

from . import LlamaCppConfigEntry
from .const import DOMAIN, SUBENTRY_AI_TASK
from .entity import LlamaCppBaseLLMEntity
from .reasoning import strip_reasoning

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: LlamaCppConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI Task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_AI_TASK:
            continue

        async_add_entities(
            [LlamaCppTaskEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class LlamaCppTaskEntity(
    ai_task.AITaskEntity,
    LlamaCppBaseLLMEntity,
):
    """llama.cpp Plus AI Task entity."""

    _attr_supported_features = (
        ai_task.AITaskEntityFeature.GENERATE_DATA
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
    )

    @override
    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        await self._async_handle_chat_log(
            chat_log,
            # The schema name only allows letters, digits, "_" and "-"
            structure_name=slugify(task.name),
            structure=task.structure,
        )

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="no_assistant_response",
            )

        # Only the answer content is used. reasoning_content from the server
        # never reaches the chat log content, and reasoning that the server
        # left inside the content is removed here.
        text = strip_reasoning(chat_log.content[-1].content or "")

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )
        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            # pylint: disable-next=home-assistant-log-and-raise
            _LOGGER.error(
                "Failed to parse JSON response: %s. Response: %s",
                err,
                text,
            )
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="invalid_structured_response",
                translation_placeholders={"message": str(err)},
            ) from err

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )
