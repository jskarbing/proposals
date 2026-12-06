import re

from .constants import LLM_ORDER


def format_llm_name(name):
    """Format a raw identifier or legacy display name into a canonical label.

    Examples:
        anthropic/claude-haiku-4-5       → Claude Haiku 4.5
        openai/gpt-5.4-mini             → GPT-5.4 mini
        openrouter/google/gemini-3-flash-preview → Gemini 3 Flash Preview
    """
    # Strip openrouter prefix and lab/provider prefix
    name = re.sub(r'^openrouter/', '', name)
    name = name.split('/')[-1]
    # Replace digit-hyphen-digit with digit.digit (version numbers)
    name = re.sub(r'(\d)-(\d)', r'\1.\2', name)
    # Replace remaining hyphens with spaces
    name = name.replace('-', ' ')
    # Capitalise each word, with GPT fully uppercased
    name = ' '.join('GPT' if w.lower() == 'gpt' else w.capitalize()
                    for w in name.split())
    if name.startswith("GPT "):
        name = name.replace("GPT ", "GPT-", 1).replace(" Mini", " mini")
    return name


def sort_llms(llms):
    """Sort LLM names according to LLM_ORDER, with unknown LLMs at the end.

    Works with raw identifiers, canonical labels and legacy display names.
    """
    order = {name: i for i, name in enumerate(LLM_ORDER)}
    display_order = {format_llm_name(name): i for i, name in enumerate(LLM_ORDER)}
    combined = {**order, **display_order}
    return sorted(llms, key=lambda x: combined.get(
        str(x), display_order.get(format_llm_name(str(x)), len(LLM_ORDER))))
