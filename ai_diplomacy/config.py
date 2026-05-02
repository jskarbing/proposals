import datetime
from typing import Optional
from pydantic_settings import BaseSettings
from pathlib import Path
import warnings
from models import PowerEnum


class Configuration(BaseSettings):
    DEBUG: bool = False
    log_file_path: Path | None = None
    USE_UNFORMATTED_PROMPTS: bool = False
    SIMPLE_PROMPTS: bool = True
    COUNTRY_SPECIFIC_PROMPTS: bool = False
    # Sort possible-orders lists (by destination, alphabetically) before they
    # reach the prompt. Default True. Without this, the diplomacy engine
    # iterates internal sets which gives a different hash-based order in every
    # Python process — making prompts non-reproducible across runs and breaking
    # cross-process prompt caching. Set to False (e.g. via
    # --shuffle_possible_orders in lm_game.py) to actively shuffle the list
    # each call instead, which can nudge the LLM toward more varied move
    # choices across games.
    SORT_POSSIBLE_ORDERS: bool = True

    # Default models for tasks
    AI_DIPLOMACY_NARRATIVE_MODEL: str = "openrouter-google/gemini-2.5-flash-preview-05-20"
    AI_DIPLOMACY_FORMATTER_MODEL: str = "openrouter-google/gemini-2.5-flash-preview-05-20"

    # API Keys to be validated. Warns if they aren't present at startup, raises ValueError if you attempt to use them when they aren't present.
    DEEPSEEK_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    OPENROUTER_API_KEY: str | None = None
    TOGETHER_API_KEY: str | None = None

    def __init__(self, power_name: Optional[PowerEnum] = None, **kwargs):
        super().__init__(**kwargs)
        # Add a '-POWER' to the end of the file name if it's for a specific power
        log_power_path = "-" + power_name if power_name else None
        self.log_file_path = Path(f"./logs/{datetime.datetime.now().strftime('%d-%m-%y_%H:%M')}/logs{log_power_path} .txt")
        # Make the path absolute, gets rid of weirdness of calling this in different places
        self.log_file_path = self.log_file_path.resolve()
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file_path.touch(exist_ok=True)

        self._validate_api_keys()

    def _validate_api_keys(self):
        """Validate API keys at startup and issue warnings for missing keys"""
        api_keys = [
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
        ]

        for key in api_keys:
            value = super().__getattribute__(key)
            if not value or (isinstance(value, str) and len(value) == 0):
                warnings.warn(f"API key '{key}' is not set or is empty", UserWarning)

    def __getattribute__(self, name):
        """Override to check for empty API keys at access time"""
        value = super().__getattribute__(name)

        # If this is a _KEY, it must be not None, string, and length > 0 to return. We do not validate the correctness of the key.
        # e.g. "thisIsAKey" is valid in this sense.
        if name.endswith("_KEY") and (not value or (isinstance(value, str) and len(value) == 0)):
            raise ValueError(f"API key '{name}' is not set or is empty. Please configure it before use.")

        return value


config = Configuration()


# Per-model brevity instructions to mitigate truncation from verbose models.
# Inserted into prompts via the {brevity_instructions} placeholder.
# Models not listed here receive an empty string (no change to prompt).
_DEFAULT_BREVITY = {
    "order_movement":    "Use extended thinking before deciding on your moves. Aim for around 5 sentences in your Reasoning output.",
    "order_adjustment":  "Use extended thinking before deciding on your moves. Aim for around 5 sentences in your Reasoning output.",
    "order_retreat":     "Use extended thinking before deciding on your moves. Aim for around 5 sentences in your Reasoning output.",
    "negotiation":       "Aim for around 5 sentences of reasoning, and a MAXIMUM of 3 SHORT sentences per message.",
    "negotiation_diary": "Use extended thinking. Aim for around 10 sentences total across the summary and intent fields combined.",
}

# OpenRouter accepts both "claude-sonnet-4-6" (hyphen) and "claude-sonnet-4.6" (dot)
# spellings; whichever the caller uses ends up as `self.model_name`. Bind both keys.
BREVITY_BY_MODEL: dict[str, dict[str, str]] = {
    "anthropic/claude-sonnet-4-6": _DEFAULT_BREVITY,
    "anthropic/claude-sonnet-4.6": _DEFAULT_BREVITY,
    "anthropic/claude-opus-4-7": _DEFAULT_BREVITY,
    "anthropic/claude-opus-4.7": _DEFAULT_BREVITY,
}


def get_brevity(model_name: Optional[str], task: str) -> str:
    if model_name is None:
        return ""
    return BREVITY_BY_MODEL.get(model_name, {}).get(task, "")
