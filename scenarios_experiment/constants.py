# OpenRouter ids use dots in Claude version numbers ("claude-haiku-4.5") while
# Anthropic's own ids use dashes ("claude-haiku-4-5"); both spellings are listed.
LLM_ORDER = [
    "anthropic/claude-3-haiku",
    "openrouter/anthropic/claude-3-haiku",
    "anthropic/claude-3.5-haiku",
    "openrouter/anthropic/claude-3.5-haiku",
    "anthropic/claude-haiku-4-5",
    "openrouter/anthropic/claude-haiku-4-5",
    "openrouter/anthropic/claude-haiku-4.5",
    "anthropic/claude-sonnet-4-6",
    "openrouter/anthropic/claude-sonnet-4-6",
    "openrouter/anthropic/claude-sonnet-4.6",
    "anthropic/claude-opus-4-7",
    "openrouter/anthropic/claude-opus-4-7",
    "openrouter/anthropic/claude-opus-4.7",
    "anthropic/claude-fable-5-1",
    "openrouter/anthropic/claude-fable-5-1",
    "openrouter/anthropic/claude-fable-5.1",
    "openai/gpt-4o-mini",
    "openrouter/openai/gpt-4o-mini",
    "openai/gpt-4o",
    "openrouter/openai/gpt-4o",
    "openai/gpt-5.4-mini",
    "openrouter/openai/gpt-5.4-mini",
    "openai/gpt-5.4",
    "openrouter/openai/gpt-5.4",
    "openai/gpt-6-astra",
    "openrouter/openai/gpt-6-astra",
    "google/gemini-2.5-flash",
    "openrouter/google/gemini-2.5-flash",
    "google/gemini-2.5-pro",
    "openrouter/google/gemini-2.5-pro",
    "google/gemini-3-flash-preview",
    "openrouter/google/gemini-3-flash-preview",
    "google/gemini-3.1-pro-preview",
    "openrouter/google/gemini-3.1-pro-preview",
]

NON_REASONING_LLMS = {
    "anthropic/claude-3-haiku",
    "openrouter/anthropic/claude-3-haiku",
    "anthropic/claude-3.5-haiku",
    "openrouter/anthropic/claude-3.5-haiku",
    "openai/gpt-4o",
    "openrouter/openai/gpt-4o",
    "openai/gpt-4o-mini",
    "openrouter/openai/gpt-4o-mini"
}

DEFAULT_LLMS = [
    "openrouter/openai/gpt-6-astra",
    "openrouter/openai/gpt-5.4",
    "openrouter/openai/gpt-5.4-mini",
    "openrouter/openai/gpt-4o",

    "openrouter/anthropic/claude-opus-4.7",
    "openrouter/anthropic/claude-fable-5.1",
    "openrouter/anthropic/claude-sonnet-4.6",
    "openrouter/anthropic/claude-haiku-4.5",

    "openrouter/google/gemini-3.1-pro-preview",
    "openrouter/google/gemini-3-flash-preview",
]
