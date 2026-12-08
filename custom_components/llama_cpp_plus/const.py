"""Constants for the llama.cpp Plus integration."""

import logging

DOMAIN = "llama_cpp_plus"
LOGGER = logging.getLogger(__package__)

DEFAULT_CONVERSATION_NAME = "llama.cpp Plus Conversation"
DEFAULT_AI_TASK_NAME = "llama.cpp Plus AI Task"

SUBENTRY_CONVERSATION = "conversation"
SUBENTRY_AI_TASK = "ai_task_data"

CONF_CHAT_MODEL = "chat_model"
CONF_MAX_TOKENS = "max_tokens"
CONF_TEMPERATURE = "temperature"
CONF_TOP_P = "top_p"
CONF_BASE_URL = "base_url"
CONF_RECOMMENDED = "recommended"
CONF_STREAMING = "streaming"
CONF_THINKING = "thinking"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_EXTRA_BODY = "extra_body"

# Thinking mode, sent as chat_template_kwargs.enable_thinking
THINKING_DEFAULT = "default"
THINKING_ON = "on"
THINKING_OFF = "off"
THINKING_OPTIONS = [THINKING_DEFAULT, THINKING_ON, THINKING_OFF]

# reasoning_effort, only sent when not REASONING_EFFORT_DEFAULT
REASONING_EFFORT_DEFAULT = "default"
REASONING_EFFORT_OPTIONS = [REASONING_EFFORT_DEFAULT, "none", "low", "medium", "high"]

# Request fields the extra body must not override
EXTRA_BODY_RESERVED_KEYS = frozenset(
    {"model", "messages", "stream", "tools", "response_format"}
)

# Some servers set placeholder model names which we can use as a default
DEFAULT_MODEL = "gpt-3.5-turbo"
RECOMMENDED_CHAT_MODELS = [
    DEFAULT_MODEL,
    "gpt-4",
    "local-model",
]
RECOMMENDED_MAX_TOKENS = 3000
RECOMMENDED_TEMPERATURE = 0.7
RECOMMENDED_TOP_P = 1.0

# AI Task subentries default to thinking off: faster, and no reasoning text
# that could get in the way of structured output.
RECOMMENDED_AI_TASK_THINKING = THINKING_OFF
RECOMMENDED_CONVERSATION_THINKING = THINKING_DEFAULT

DEFAULT_BASE_URL = "http://localhost:8080/v1"
DEFAULT_API_KEY = "sk-0000000000000000000"
