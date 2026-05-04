import os
import json
import re
import logging
import ast  # For literal_eval in JSON fallback parsing

from typing import Any, List, Dict, Optional, Tuple, NamedTuple
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Use Async versions of clients
import openai
from openai import AsyncOpenAI
import asyncio
from enum import StrEnum

from config import config, get_brevity
from .game_history import GameHistory
from .utils import load_prompt, run_llm_and_log, log_llm_response, log_llm_response_async, generate_random_seed, get_prompt_path, title_case_power_names, MaxTokensExceededError

# Import DiplomacyAgent for type hinting if needed, but avoid circular import if possible
from .prompt_constructor import construct_order_generation_prompt, build_context_prompt
# Moved formatter imports to avoid circular import - imported locally where needed

# set logger back to just info
logger = logging.getLogger("client")
logger.setLevel(logging.DEBUG)  # Keep debug for now during async changes
# Note: BasicConfig might conflict if already configured in lm_game. Keep client-specific for now.
# logging.basicConfig(level=logging.DEBUG) # Might be redundant if lm_game configures root

load_dotenv()


##############################################################################
# 0) Structured return type for LLM calls
##############################################################################
@dataclass
class LLMResponse:
    """Structured return type from generate_response / generate_response_with_history.

    All clients populate ``output_text``.  ``reasoning`` holds a plaintext
    reasoning string when available.
    ``reasoning_details`` is a structured list used for reasoning continuity.
    """
    output_text: str
    reasoning: Optional[str] = None
    reasoning_details: Optional[list] = None   # provider-specific continuation data
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    cost: Optional[float] = None


def _extract_usage(response) -> dict:
    """Extract token usage fields from an API response object.

    OpenRouter mirrors the OpenAI usage shape: reasoning tokens live at
    ``usage.completion_tokens_details.reasoning_tokens``, and are already
    counted inside ``completion_tokens`` (output_tokens) for billing.
    """
    usage = getattr(response, "usage", None)
    if not usage:
        return {"input_tokens": None, "output_tokens": None, "reasoning_tokens": None, "cached_tokens": None, "cache_write_tokens": None, "cost": None}
    prompt_tokens_details = getattr(usage, "prompt_tokens_details", None)
    completion_tokens_details = getattr(usage, "completion_tokens_details", None)
    return {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(completion_tokens_details, "reasoning_tokens", None),
        "cached_tokens": getattr(prompt_tokens_details, "cached_tokens", None),
        "cache_write_tokens": getattr(prompt_tokens_details, "cache_write_tokens", None),
        "cost": getattr(usage, "cost", None),
    }


def _empty_response_diagnostics(response) -> str:
    """Best-effort summary of usage + finish_reason for an empty-content response.

    Reasoning models sometimes consume the full max_tokens budget on reasoning and
    emit no visible content. Surfacing usage and finish_reason in the error
    message makes that case diagnosable from the log.
    """
    diag = ""
    try:
        usage = getattr(response, "usage", None)
        if usage is not None:
            parts = [
                f"prompt_tokens={getattr(usage, 'prompt_tokens', None)}",
                f"completion_tokens={getattr(usage, 'completion_tokens', None)}",
            ]
            details = getattr(usage, "completion_tokens_details", None)
            rt = getattr(details, "reasoning_tokens", None) if details else None
            if rt is not None:
                parts.append(f"reasoning_tokens={rt}")
            diag += f" usage=({', '.join(parts)})"
        choices = getattr(response, "choices", None)
        if choices:
            finish_reason = getattr(choices[0], "finish_reason", None)
            if finish_reason:
                diag += f" finish_reason={finish_reason}"
    except Exception:
        pass
    return diag


_REASONING_EFFORT_TO_MAX_TOKENS_RATIO = {
    "xhigh": 0.95,
    "high": 0.80,
    "medium": 0.50,
    "low": 0.20,
    "minimal": 0.10,
}
_REASONING_PATCH_WARNED = set()


def _reasoning_config(model_name: str, reasoning: Optional[dict], max_tokens: int) -> Optional[dict]:
    if reasoning is None:
        return None

    effort = reasoning.get("effort")
    if effort not in _REASONING_EFFORT_TO_MAX_TOKENS_RATIO:
        return reasoning

    normalized_model_name = model_name.lower().replace("-", ".")
    is_claude_46 = (
        "claude.sonnet.4.6" in normalized_model_name
        or "claude.opus.4.6" in normalized_model_name
    )
    if not is_claude_46:
        return reasoning

    # OpenRouter ignores reasoning.effort for Claude 4.6 adaptive thinking.
    # Convert effort suffixes to explicit thinking budgets using OpenRouter's
    # documented effort ratios.
    reasoning_max_tokens = int(max_tokens * _REASONING_EFFORT_TO_MAX_TOKENS_RATIO[effort])
    warning_key = (model_name, effort, reasoning_max_tokens)
    if warning_key not in _REASONING_PATCH_WARNED:
        _REASONING_PATCH_WARNED.add(warning_key)
        logger.warning(
            f"[{model_name}] OpenRouter ignores reasoning.effort for Claude 4.6; "
            f"converting effort={effort!r} to reasoning.max_tokens={reasoning_max_tokens}."
        )
    return {"max_tokens": reasoning_max_tokens}


##############################################################################
# 1) Base Interface
##############################################################################
class BaseModelClient:
    """
    Base interface for any LLM client we want to plug in.
    Each must provide:
      - generate_response(prompt: str) -> LLMResponse
      - get_orders(board_state, power_name, possible_orders) -> List[str]
      - get_conversation_reply(power_name, conversation_so_far, game_phase) -> str
    """

    def __init__(self, model_name: str, prompts_dir: Optional[str] = None):
        self.model_name = model_name
        self.prompts_dir = prompts_dir
        logger.info(f"[{model_name}] BaseModelClient initialized with prompts_dir: {prompts_dir}")
        # Load a default initially, can be overwritten by set_system_prompt
        self.system_prompt = load_prompt("system_prompt.txt", prompts_dir=self.prompts_dir)
        self.max_tokens = 16000  # default unless overridden

    def set_system_prompt(self, content: str):
        """Allows updating the system prompt after initialization."""
        self.system_prompt = content
        logger.info(f"[{self.model_name}] System prompt updated.")

    async def generate_response(self, prompt: str, temperature: float = 1.0, inject_random_seed: bool = False) -> LLMResponse:
        """
        Returns an LLMResponse from the LLM.
        Subclasses override this.
        """
        raise NotImplementedError("Subclasses must implement generate_response().")

    async def generate_response_with_history(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 1.0,
        inject_random_seed: bool = False,
        previous_reasoning_details: Optional[list] = None,
    ) -> LLMResponse:
        """
        Generate a response given a multi-turn conversation history.

        messages: list of {"role": "user"/"assistant", "content": "..."} dicts.
            The system prompt is handled internally by each client.
        previous_reasoning_details: if provided, attaches reasoning_details to the
            last assistant message in the history, allowing the model to continue
            from its prior reasoning.
        """
        raise NotImplementedError("Subclasses must implement generate_response_with_history().")

    # build_context_prompt and build_prompt (now construct_order_generation_prompt)
    # have been moved to prompt_constructor.py

    async def get_orders(
        self,
        game,
        board_state,
        power_name: str,
        possible_orders: Dict[str, List[str]],
        conversation_text: str,  # This is GameHistory
        model_error_stats: dict,
        log_file_path: str,
        phase: str,
        agent_goals: Optional[List[str]] = None,
        agent_relationships: Optional[Dict[str, str]] = None,
        agent_private_diary_str: Optional[str] = None,  # Added
    ) -> List[str]:
        """
        1) Builds the prompt with conversation context if available
        2) Calls LLM
        3) Parses JSON block
        """
        # The 'conversation_text' parameter was GameHistory. Renaming for clarity.
        game_history_obj = conversation_text

        prompt = construct_order_generation_prompt(
            game=game,
            board_state=board_state,
            power_name=power_name,
            possible_orders=possible_orders,
            game_history=game_history_obj,  # Pass GameHistory object
            agent_goals=agent_goals,
            agent_relationships=agent_relationships,
            agent_private_diary_str=agent_private_diary_str,
            prompts_dir=self.prompts_dir,
            model_name=self.model_name,
        )

        llm_response = None
        raw_response = ""
        # Initialize success status. Will be updated based on outcome.
        success_status = "Failure: Initialized"
        parsed_orders_for_return = self.fallback_orders(possible_orders)  # Default to fallback

        try:
            # Call LLM using the logging wrapper
            llm_response = await run_llm_and_log(
                client=self,
                prompt=prompt,
                power_name=power_name,
                phase=phase,
                response_type="order",  # Context for run_llm_and_log's own error logging
            )
            raw_response = llm_response.output_text
            logger.debug(f"[{self.model_name}] Raw LLM response for {power_name} orders:\n{raw_response}")

            # Conditionally format the response based on USE_UNFORMATTED_PROMPTS
            if config.USE_UNFORMATTED_PROMPTS:
                # Local import to avoid circular dependency
                from .formatter import format_with_gemini_flash, FORMAT_ORDERS

                # Format the natural language response into structured format
                formatted_response = await format_with_gemini_flash(
                    raw_response, FORMAT_ORDERS, power_name=power_name, phase=phase, log_file_path=log_file_path
                )
            else:
                # Use the raw response directly (already formatted)
                formatted_response = raw_response

            # Attempt to parse the final "orders" from the formatted response
            move_list = self._extract_moves(formatted_response, power_name)

            if not move_list:
                logger.warning(f"[{self.model_name}] Could not extract moves for {power_name}. Using fallback.")
                if model_error_stats is not None and self.model_name in model_error_stats:
                    model_error_stats[self.model_name].setdefault("order_decoding_errors", 0)
                    model_error_stats[self.model_name]["order_decoding_errors"] += 1
                success_status = "Failure: No moves extracted"
                # Fallback is already set to parsed_orders_for_return
            else:
                # Validate or fallback
                validated_moves, invalid_moves_list = self._validate_orders(move_list, possible_orders)
                logger.debug(f"[{self.model_name}] Validated moves for {power_name}: {validated_moves}")
                parsed_orders_for_return = validated_moves
                if invalid_moves_list:
                    # Truncate if too many invalid moves to keep log readable
                    max_invalid_to_log = 5
                    display_invalid_moves = invalid_moves_list[:max_invalid_to_log]
                    omitted_count = len(invalid_moves_list) - len(display_invalid_moves)

                    invalid_moves_str = ", ".join(display_invalid_moves)
                    if omitted_count > 0:
                        invalid_moves_str += f", ... ({omitted_count} more)"

                    success_status = f"Failure: Invalid LLM Moves ({len(invalid_moves_list)}): {invalid_moves_str}"
                    # If some moves were validated despite others being invalid, it's still not a full 'Success'
                    # because the LLM didn't provide a fully usable set of orders without intervention/fallbacks.
                    # The fallback_orders logic within _validate_orders might fill in missing pieces,
                    # but the key is that the LLM *proposed* invalid moves.
                    if not validated_moves:  # All LLM moves were invalid
                        logger.warning(f"[{power_name}] All LLM-proposed moves were invalid. Using fallbacks. Invalid: {invalid_moves_list}")
                    else:
                        logger.info(f"[{power_name}] Some LLM-proposed moves were invalid. Using fallbacks/validated. Invalid: {invalid_moves_list}")
                else:
                    success_status = "Success"

        except Exception as e:
            logger.error(f"[{self.model_name}] LLM error for {power_name} in get_orders: {e}", exc_info=True)
            success_status = f"Failure: Exception ({type(e).__name__})"
            # Fallback is already set to parsed_orders_for_return
        finally:
            # Log the attempt regardless of outcome
            if log_file_path:  # Only log if a path is provided
                await log_llm_response_async(
                    log_file_path=log_file_path,
                    model_name=self.model_name,
                    power_name=power_name,
                    phase=phase,
                    response_type="order_generation",  # Specific type for CSV logging
                    raw_input_prompt=prompt,  # Renamed from 'prompt' to match log_llm_response arg
                    raw_response=raw_response,
                    success=success_status,
                    reasoning_content=llm_response.reasoning if llm_response else None,
                    reasoning_details=llm_response.reasoning_details if llm_response else None,
                    input_tokens=llm_response.input_tokens if llm_response else None,
                    output_tokens=llm_response.output_tokens if llm_response else None,
                    reasoning_tokens=llm_response.reasoning_tokens if llm_response else None,
                    cached_tokens=llm_response.cached_tokens if llm_response else None,
                    cache_write_tokens=llm_response.cache_write_tokens if llm_response else None,
                    cost=llm_response.cost if llm_response else None,
                )
        return parsed_orders_for_return

    def _extract_moves(self, raw_response: str, power_name: str) -> Optional[List[str]]:
        """
        Attempt multiple parse strategies to find JSON array of moves.

        1. Regex for PARSABLE OUTPUT lines.
        2. If that fails, also look for fenced code blocks with { ... }.
        3. Attempt bracket-based fallback if needed.

        Returns a list of move strings or None if everything fails.
        """
        # 1) Regex for "PARSABLE OUTPUT:{...}"
        pattern = r"PARSABLE OUTPUT:\s*(\{[\s\S]*\})"
        matches = re.search(pattern, raw_response, re.DOTALL)

        if not matches:
            # Some LLMs might not put the colon or might have triple backtick fences.
            logger.debug(f"[{self.model_name}] Regex parse #1 failed for {power_name}. Trying alternative patterns.")

            # 1b) Check for inline JSON after "PARSABLE OUTPUT"
            pattern_alt = r"PARSABLE OUTPUT\s*\{(.*?)\}\s*$"
            matches = re.search(pattern_alt, raw_response, re.DOTALL)

        if not matches:
            # 1c) Check for **PARSABLE OUTPUT:** pattern (with asterisks)
            logger.debug(f"[{self.model_name}] Regex parse #2 failed for {power_name}. Trying asterisk-wrapped pattern.")
            pattern_asterisk = r"\*\*PARSABLE OUTPUT:\*\*\s*(\{[\s\S]*?\})"
            matches = re.search(pattern_asterisk, raw_response, re.DOTALL)

        if not matches:
            logger.debug(f"[{self.model_name}] Regex parse #3 failed for {power_name}. Trying triple-backtick code fences.")

        # 2) If still no match, check for triple-backtick code fences containing JSON
        if not matches:
            code_fence_pattern = r"```json\n(.*?)\n```"
            matches = re.search(code_fence_pattern, raw_response, re.DOTALL)
            if matches:
                logger.debug(f"[{self.model_name}] Found triple-backtick JSON block for {power_name}.")

        # 2b) Also try plain ``` code fences without json marker
        if not matches:
            code_fence_plain = r"```\n(.*?)\n```"
            matches = re.search(code_fence_plain, raw_response, re.DOTALL)
            if matches:
                logger.debug(f"[{self.model_name}] Found plain triple-backtick block for {power_name}.")

        # 2c) Try to find bare JSON object anywhere in the response
        if not matches:
            logger.debug(f"[{self.model_name}] No explicit markers found for {power_name}. Looking for bare JSON.")
            # Look for a JSON object that contains "orders" key
            bare_json_pattern = r'(\{[^{}]*"orders"\s*:\s*\[[^\]]*\][^{}]*\})'
            matches = re.search(bare_json_pattern, raw_response, re.DOTALL)
            if matches:
                logger.debug(f"[{self.model_name}] Found bare JSON object with 'orders' key for {power_name}.")

        # 3) Attempt to parse JSON if we found anything
        json_text = None
        if matches:
            # Add braces back around the captured group if needed
            captured = matches.group(1).strip()
            if captured.startswith(r"{{"):
                json_text = captured[1:-1]
            elif captured.startswith(r"{"):
                json_text = captured
            else:
                json_text = "{%s}" % captured

            json_text = json_text.strip()

        if not json_text:
            logger.debug(f"[{self.model_name}] No JSON text found in LLM response for {power_name}.")
            return None

        # 3a) Try JSON loading
        try:
            data = json.loads(json_text)
            return data.get("orders", None)
        except json.JSONDecodeError as e:
            logger.warning(f"[{self.model_name}] JSON decode failed for {power_name}: {e}. Trying to fix common issues.")

            # Try to fix common JSON issues
            try:
                # Remove trailing commas
                fixed_json = re.sub(r",\s*([\}\]])", r"\1", json_text)
                # Fix single quotes to double quotes
                fixed_json = fixed_json.replace("'", '"')
                # Try parsing again
                data = json.loads(fixed_json)
                logger.info(f"[{self.model_name}] Successfully parsed JSON after fixes for {power_name}")
                return data.get("orders", None)
            except json.JSONDecodeError:
                logger.warning(f"[{self.model_name}] JSON decode still failed after fixes for {power_name}. Trying to remove inline comments.")

                # Try to remove inline comments (// style)
                try:
                    # Remove // comments from each line
                    lines = json_text.split("\n")
                    cleaned_lines = []
                    for line in lines:
                        # Find // that's not inside quotes
                        comment_pos = -1
                        in_quotes = False
                        escape_next = False
                        for i, char in enumerate(line):
                            if escape_next:
                                escape_next = False
                                continue
                            if char == "\\":
                                escape_next = True
                                continue
                            if char == '"' and not escape_next:
                                in_quotes = not in_quotes
                            if not in_quotes and line[i : i + 2] == "//":
                                comment_pos = i
                                break

                        if comment_pos >= 0:
                            # Remove comment but keep any trailing comma
                            cleaned_line = line[:comment_pos].rstrip()
                        else:
                            cleaned_line = line
                        cleaned_lines.append(cleaned_line)

                    comment_free_json = "\n".join(cleaned_lines)
                    # Also remove trailing commas after comment removal
                    comment_free_json = re.sub(r",\s*([\}\]])", r"\1", comment_free_json)

                    data = json.loads(comment_free_json)
                    logger.info(f"[{self.model_name}] Successfully parsed JSON after removing inline comments for {power_name}")
                    return data.get("orders", None)
                except json.JSONDecodeError:
                    logger.warning(f"[{self.model_name}] JSON decode still failed after removing comments for {power_name}. Trying bracket fallback.")

        # 3b) Attempt bracket fallback: we look for the substring after "orders"
        #     E.g. "orders: ['A BUD H']" and parse it. This is risky but can help with minor JSON format errors.
        #     We only do this if we see something like "orders": ...
        bracket_pattern = r'["\']orders["\']\s*:\s*\[([^\]]*)\]'
        bracket_match = re.search(bracket_pattern, json_text, re.DOTALL)
        if bracket_match:
            try:
                raw_list_str = "[" + bracket_match.group(1).strip() + "]"
                moves = ast.literal_eval(raw_list_str)
                if isinstance(moves, list):
                    return moves
            except Exception as e2:
                logger.warning(f"[{self.model_name}] Bracket fallback parse also failed for {power_name}: {e2}")

        # If all attempts failed
        return None

    def _validate_orders(self, moves: List[str], possible_orders: Dict[str, List[str]]) -> Tuple[List[str], List[str]]:  # MODIFIED RETURN TYPE
        """
        Filter out invalid moves, fill missing with HOLD, else fallback.
        Returns a tuple: (validated_moves, invalid_moves_found)
        """
        logger.debug(f"[{self.model_name}] Proposed LLM moves: {moves}")
        validated = []
        invalid_moves_found = []  # ADDED: To collect invalid moves
        used_locs = set()

        if not isinstance(moves, list):
            logger.debug(f"[{self.model_name}] Moves not a list, fallback.")
            # Return fallback and empty list for invalid_moves_found as no specific LLM moves were processed
            return self.fallback_orders(possible_orders), []

        for move_str in moves:
            # Check if it's in possible orders
            if any(move_str in loc_orders for loc_orders in possible_orders.values()):
                validated.append(move_str)
                parts = move_str.split()
                if len(parts) >= 2:
                    used_locs.add(parts[1][:3])
            else:
                logger.debug(f"[{self.model_name}] Invalid move from LLM: {move_str}")
                invalid_moves_found.append(move_str)  # ADDED: Collect invalid move

        # Fill missing with hold
        for loc, orders_list in possible_orders.items():
            if loc not in used_locs and orders_list:
                hold_candidates = [o for o in orders_list if o.endswith("H")]
                validated.append(hold_candidates[0] if hold_candidates else orders_list[0])

        if not validated and not invalid_moves_found:  # Only if LLM provided no valid moves and no invalid moves (e.g. empty list from LLM)
            logger.warning(f"[{self.model_name}] No valid LLM moves provided and no invalid ones to report. Using fallback.")
            return self.fallback_orders(possible_orders), []
        elif not validated and invalid_moves_found:  # All LLM moves were invalid
            logger.warning(
                f"[{self.model_name}] All LLM moves invalid ({len(invalid_moves_found)} found), using fallback. Invalid: {invalid_moves_found}"
            )
            # We return empty list for validated, but the invalid_moves_found list is populated
            return self.fallback_orders(possible_orders), invalid_moves_found

        # If we have some validated moves, return them along with any invalid ones found
        return validated, invalid_moves_found

    def fallback_orders(self, possible_orders: Dict[str, List[str]]) -> List[str]:
        """
        Just picks HOLD if possible, else first option.
        """
        fallback = []
        for loc, orders_list in possible_orders.items():
            if orders_list:
                holds = [o for o in orders_list if o.endswith("H")]
                fallback.append(holds[0] if holds else orders_list[0])
        return fallback

    def build_planning_prompt(
        self,
        game,
        board_state,
        power_name: str,
        possible_orders: Dict[str, List[str]],
        game_history: GameHistory,
        # game_phase: str, # Not used directly by build_context_prompt
        # log_file_path: str, # Not used directly by build_context_prompt
        agent_goals: Optional[List[str]] = None,
        agent_relationships: Optional[Dict[str, str]] = None,
        agent_private_diary_str: Optional[str] = None,  # Added
    ) -> str:
        instructions = load_prompt("planning_instructions.txt", prompts_dir=self.prompts_dir)

        context = self.build_context_prompt(
            game,
            board_state,
            power_name,
            possible_orders,
            game_history,
            agent_goals=agent_goals,
            agent_relationships=agent_relationships,
            agent_private_diary=agent_private_diary_str,  # Pass diary string
            prompts_dir=self.prompts_dir,
        )

        return title_case_power_names(context + "\n\n" + instructions)

    def build_conversation_prompt(
        self,
        game,
        board_state,
        power_name: str,
        possible_orders: Dict[str, List[str]],
        game_history: GameHistory,
        # game_phase: str, # Not used directly by build_context_prompt
        # log_file_path: str, # Not used directly by build_context_prompt
        agent_goals: Optional[List[str]] = None,
        agent_relationships: Optional[Dict[str, str]] = None,
        agent_private_diary_str: Optional[str] = None,  # Added
        negotiation_round: Optional[int] = None,
        num_negotiation_rounds: Optional[int] = None,
        speaker_position_in_round: Optional[int] = None,
        total_speakers_in_round: Optional[int] = None,
    ) -> str:
        # MINIMAL CHANGE: Just change to load unformatted version conditionally
        # Check if country-specific prompts are enabled
        if config.COUNTRY_SPECIFIC_PROMPTS:
            # Try to load country-specific version first
            country_specific_file = get_prompt_path(f"conversation_instructions_{power_name.lower()}.txt")
            instructions = load_prompt(country_specific_file, prompts_dir=self.prompts_dir)
            
            # Fall back to generic if country-specific not found
            if not instructions:
                instructions = load_prompt(get_prompt_path("conversation_instructions.txt"), prompts_dir=self.prompts_dir)
        else:
            # Load generic conversation instructions
            instructions = load_prompt(get_prompt_path("conversation_instructions.txt"), prompts_dir=self.prompts_dir)

        context = build_context_prompt(
            game,
            board_state,
            power_name,
            possible_orders,
            game_history,
            agent_goals=agent_goals,
            agent_relationships=agent_relationships,
            agent_private_diary=agent_private_diary_str,  # Pass diary string
            prompts_dir=self.prompts_dir,
        )

        # Fill negotiation round placeholders if present in the template
        if negotiation_round is not None and "{negotiation_round}" in instructions:
            instructions = instructions.replace("{negotiation_round}", str(negotiation_round + 1))
        if num_negotiation_rounds is not None and "{num_negotiation_rounds}" in instructions:
            instructions = instructions.replace("{num_negotiation_rounds}", str(num_negotiation_rounds))
        if speaker_position_in_round is not None and "{speaker_position_in_round}" in instructions:
            instructions = instructions.replace("{speaker_position_in_round}", str(speaker_position_in_round + 1))
        if total_speakers_in_round is not None and "{total_speakers_in_round}" in instructions:
            instructions = instructions.replace("{total_speakers_in_round}", str(total_speakers_in_round))
        instructions = instructions.replace("{brevity_instructions}", get_brevity(self.model_name, "negotiation"))

        final_prompt = context + "\n\n" + instructions
        return title_case_power_names(final_prompt)

    async def get_planning_reply(  # Renamed from get_plan to avoid conflict with get_plan in agent.py
        self,
        game,
        board_state,
        power_name: str,
        possible_orders: Dict[str, List[str]],
        game_history: GameHistory,
        game_phase: str,  # Used for logging
        log_file_path: str,  # Used for logging
        agent_goals: Optional[List[str]] = None,
        agent_relationships: Optional[Dict[str, str]] = None,
        agent_private_diary_str: Optional[str] = None,  # Added
    ) -> str:
        prompt = self.build_planning_prompt(
            game,
            board_state,
            power_name,
            possible_orders,
            game_history,
            # game_phase, # Not passed to build_planning_prompt directly
            # log_file_path, # Not passed to build_planning_prompt directly
            agent_goals=agent_goals,
            agent_relationships=agent_relationships,
            agent_private_diary_str=agent_private_diary_str,  # Pass diary string
        )

        # Call LLM using the logging wrapper
        llm_response = await run_llm_and_log(
            client=self,
            prompt=prompt,
            power_name=power_name,
            phase=game_phase,  # Use game_phase for logging
            response_type="plan_reply",  # Changed from 'plan' to avoid confusion
        )
        raw_response = llm_response.output_text
        logger.debug(f"[{self.model_name}] Raw LLM response for {power_name} planning reply:\n{raw_response}")
        return raw_response

    async def get_conversation_reply(
        self,
        game,
        board_state,
        power_name: str,
        possible_orders: Dict[str, List[str]],
        game_history: GameHistory,
        game_phase: str,
        log_file_path: str,
        active_powers: Optional[List[str]] = None,
        agent_goals: Optional[List[str]] = None,
        agent_relationships: Optional[Dict[str, str]] = None,
        agent_private_diary_str: Optional[str] = None,
        negotiation_round: Optional[int] = None,
        num_negotiation_rounds: Optional[int] = None,
        speaker_position_in_round: Optional[int] = None,
        total_speakers_in_round: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Generates a negotiation message, considering agent state.
        """
        raw_input_prompt = ""  # Initialize for finally block
        llm_response = None
        raw_response = ""  # Initialize for finally block
        success_status = "Failure: Initialized"  # Default status
        messages_to_return = []  # Initialize to ensure it's defined

        try:
            raw_input_prompt = self.build_conversation_prompt(
                game,
                board_state,
                power_name,
                possible_orders,
                game_history,
                agent_goals=agent_goals,
                agent_relationships=agent_relationships,
                agent_private_diary_str=agent_private_diary_str,
                negotiation_round=negotiation_round,
                num_negotiation_rounds=num_negotiation_rounds,
                speaker_position_in_round=speaker_position_in_round,
                total_speakers_in_round=total_speakers_in_round,
            )

            logger.debug(f"[{self.model_name}] Conversation prompt for {power_name}:\n{raw_input_prompt}")

            llm_response = await run_llm_and_log(
                client=self,
                prompt=raw_input_prompt,
                power_name=power_name,
                phase=game_phase,
                response_type="negotiation",  # For run_llm_and_log's internal context
            )
            raw_response = llm_response.output_text
            logger.debug(f"[{self.model_name}] Raw LLM response for {power_name}:\n{raw_response}")

            # Conditionally format the response based on USE_UNFORMATTED_PROMPTS
            if config.USE_UNFORMATTED_PROMPTS:
                # Local import to avoid circular dependency
                from .formatter import format_with_gemini_flash, FORMAT_CONVERSATION

                # Format the natural language response into structured JSON
                formatted_response = await format_with_gemini_flash(
                    raw_response, FORMAT_CONVERSATION, power_name=power_name, phase=game_phase, log_file_path=log_file_path
                )
            else:
                # Use the raw response directly (already formatted)
                formatted_response = raw_response

            parsed_messages = []
            json_blocks = []
            json_decode_error_occurred = False

            # The conversation prompt asks the LLM to return a "Reasoning: ..."
            # preamble followed by "PARSABLE OUTPUT:\n[...]". Strip the preamble
            # so json.loads sees only the JSON array. If the marker isn't found,
            # fall back to parsing the whole response.
            parsable_match = re.search(
                r"PARSABLE OUTPUT:\s*(\[[\s\S]*\])", formatted_response
            )
            json_candidate = parsable_match.group(1) if parsable_match else formatted_response

            try:
                data = json.loads(json_candidate)
                if isinstance(data, list):
                    parsed_messages = data
                    json_blocks = [json.dumps(item) for item in data if isinstance(item, dict)]
                else:
                    logger.warning(f"[{self.model_name}] Formatted response is not a list")
            except json.JSONDecodeError:
                logger.warning(f"[{self.model_name}] Failed to parse formatted response as JSON, falling back to regex")
                # Fall back to original parsing logic using formatted_response
                raw_response = formatted_response

            # Original parsing logic as fallback
            if not parsed_messages:
                # Attempt to find blocks enclosed in {{...}}
                double_brace_blocks = re.findall(r"\{\{(.*?)\}\}", raw_response, re.DOTALL)
                if double_brace_blocks:
                    # If {{...}} blocks are found, assume each is a self-contained JSON object
                    json_blocks.extend(["{" + block.strip() + "}" for block in double_brace_blocks])
                else:
                    # If no {{...}} blocks, look for ```json ... ``` markdown blocks
                    code_block_match = re.search(r"```json\n(.*?)\n```", raw_response, re.DOTALL)
                    if code_block_match:
                        potential_json_array_or_objects = code_block_match.group(1).strip()
                        # Try to parse as a list of objects or a single object
                        try:
                            data = json.loads(potential_json_array_or_objects)
                            if isinstance(data, list):
                                json_blocks = [json.dumps(item) for item in data if isinstance(item, dict)]
                            elif isinstance(data, dict):
                                json_blocks = [json.dumps(data)]
                        except json.JSONDecodeError:
                            # If parsing the whole block fails, fall back to regex for individual objects
                            json_blocks = re.findall(r"\{.*?\}", potential_json_array_or_objects, re.DOTALL)
                    else:
                        # If no markdown block, fall back to regex for any JSON object in the response
                        json_blocks = re.findall(r"\{.*?\}", raw_response, re.DOTALL)

            # Process json_blocks if we have them from fallback parsing
            if not parsed_messages and json_blocks:
                for block_index, block in enumerate(json_blocks):
                    try:
                        cleaned_block = block.strip()
                        # Attempt to fix common JSON issues like trailing commas before parsing
                        cleaned_block = re.sub(r",\s*([\}\]])", r"\1", cleaned_block)
                        parsed_message = json.loads(cleaned_block)
                        parsed_messages.append(parsed_message)
                    except json.JSONDecodeError as e:
                        logger.warning(f"[{self.model_name}] Failed to parse JSON block {block_index} for {power_name}: {e}")
                        json_decode_error_occurred = True

            if not parsed_messages:
                logger.warning(f"[{self.model_name}] No valid messages found in response for {power_name}")
                success_status = "Success: No messages found"
                # messages_to_return remains empty
            else:
                # Validate parsed messages
                validated_messages = []
                for msg in parsed_messages:
                    if isinstance(msg, dict) and "message_type" in msg and "content" in msg:
                        if msg["message_type"] == "private" and "recipient" not in msg:
                            logger.warning(f"[{self.model_name}] Private message missing recipient for {power_name}")
                            continue
                        validated_messages.append(msg)
                    else:
                        logger.warning(f"[{self.model_name}] Invalid message structure for {power_name}")
                parsed_messages = validated_messages

            # Set final status and return value
            if parsed_messages:
                success_status = "Success: Messages extracted"
                messages_to_return = parsed_messages
            else:
                success_status = "Success: No valid messages"
                messages_to_return = []

            logger.debug(f"[{self.model_name}] Validated conversation replies for {power_name}: {messages_to_return}")
            # return messages_to_return # Return will happen in finally block or after

        except Exception as e:
            logger.error(f"[{self.model_name}] Error in get_conversation_reply for {power_name}: {e}", exc_info=True)
            success_status = f"Failure: Exception ({type(e).__name__})"
            messages_to_return = []  # Ensure empty list on general exception
        finally:
            if log_file_path:
                await log_llm_response_async(
                    log_file_path=log_file_path,
                    model_name=self.model_name,
                    power_name=power_name,
                    phase=game_phase,
                    response_type="negotiation_message",
                    raw_input_prompt=raw_input_prompt,
                    raw_response=raw_response,
                    success=success_status,
                    negotiation_round=negotiation_round,
                    position_in_round=speaker_position_in_round,
                    reasoning_content=llm_response.reasoning if llm_response else None,
                    reasoning_details=llm_response.reasoning_details if llm_response else None,
                    input_tokens=llm_response.input_tokens if llm_response else None,
                    output_tokens=llm_response.output_tokens if llm_response else None,
                    reasoning_tokens=llm_response.reasoning_tokens if llm_response else None,
                    cached_tokens=llm_response.cached_tokens if llm_response else None,
                    cache_write_tokens=llm_response.cache_write_tokens if llm_response else None,
                    cost=llm_response.cost if llm_response else None,
                )
            return messages_to_return

    async def get_plan(  # This is the original get_plan, now distinct from get_planning_reply
        self,
        game,
        board_state,
        power_name: str,
        # possible_orders: Dict[str, List[str]], # Not typically needed for high-level plan
        game_history: GameHistory,
        log_file_path: str,
        agent_goals: Optional[List[str]] = None,
        agent_relationships: Optional[Dict[str, str]] = None,
        agent_private_diary_str: Optional[str] = None,  # Added
    ) -> str:
        """
        Generates a strategic plan for the given power based on the current state.
        This method is called by the agent's generate_plan method.
        """
        logger.info(f"Client generating strategic plan for {power_name}...")

        planning_instructions = load_prompt("planning_instructions.txt", prompts_dir=self.prompts_dir)
        if not planning_instructions:
            logger.error("Could not load planning_instructions.txt! Cannot generate plan.")
            return "Error: Planning instructions not found."

        # For planning, possible_orders might be less critical for the context,
        # but build_context_prompt expects it. We can pass an empty dict or calculate it.
        # For simplicity, let's pass empty if not strictly needed by context for planning.
        possible_orders_for_context = {}  # game.get_all_possible_orders() if needed by context

        context_prompt = self.build_context_prompt(
            game,
            board_state,
            power_name,
            possible_orders_for_context,
            game_history,
            agent_goals=agent_goals,
            agent_relationships=agent_relationships,
            agent_private_diary=agent_private_diary_str,  # Pass diary string
            prompts_dir=self.prompts_dir,
        )

        full_prompt = f"{context_prompt}\n\n{planning_instructions}"
        if self.system_prompt:
            full_prompt = f"{self.system_prompt}\n\n{full_prompt}"
        full_prompt = title_case_power_names(full_prompt)

        llm_response = None
        raw_plan_response = ""
        success_status = "Failure: Initialized"
        plan_to_return = f"Error: Plan generation failed for {power_name} (initial state)"

        try:
            # Use run_llm_and_log for the actual LLM call
            llm_response = await run_llm_and_log(
                client=self,  # Pass self (the client instance)
                prompt=full_prompt,
                power_name=power_name,
                phase=game.current_short_phase,
                response_type="plan_generation",  # More specific type for run_llm_and_log context
            )
            raw_plan_response = llm_response.output_text
            logger.debug(f"[{self.model_name}] Raw LLM response for {power_name} plan generation:\n{raw_plan_response}")
            # No parsing needed for the plan, return the raw string
            plan_to_return = raw_plan_response.strip()
            success_status = "Success"
        except Exception as e:
            logger.error(f"Failed to generate plan for {power_name}: {e}", exc_info=True)
            success_status = f"Failure: Exception ({type(e).__name__})"
            plan_to_return = f"Error: Failed to generate plan for {power_name} due to exception: {e}"
        finally:
            if log_file_path:  # Only log if a path is provided
                await log_llm_response_async(
                    log_file_path=log_file_path,
                    model_name=self.model_name,
                    power_name=power_name,
                    phase=game.current_short_phase if game else "UnknownPhase",
                    response_type="plan_generation",  # Specific type for CSV logging
                    raw_input_prompt=full_prompt,  # Renamed from 'full_prompt' to match log_llm_response arg
                    raw_response=raw_plan_response,
                    success=success_status,
                    reasoning_content=llm_response.reasoning if llm_response else None,
                    reasoning_details=llm_response.reasoning_details if llm_response else None,
                    input_tokens=llm_response.input_tokens if llm_response else None,
                    output_tokens=llm_response.output_tokens if llm_response else None,
                    reasoning_tokens=llm_response.reasoning_tokens if llm_response else None,
                    cached_tokens=llm_response.cached_tokens if llm_response else None,
                    cache_write_tokens=llm_response.cache_write_tokens if llm_response else None,
                    cost=llm_response.cost if llm_response else None,
                )
        return plan_to_return


##############################################################################
# 2) Concrete Implementations
##############################################################################

class OpenRouterClient(BaseModelClient):
    """
    For OpenRouter models, with default being 'openrouter/quasar-alpha'
    """

    def __init__(self, model_name: str = "openrouter/quasar-alpha", prompts_dir: Optional[str] = None, reasoning: Optional[dict] = None):
        # Allow specifying just the model identifier or the full path
        if not model_name.startswith("openrouter/") and "/" not in model_name:
            model_name = f"openrouter/{model_name}"
        if model_name.startswith("openrouter-"):
            model_name = model_name.replace("openrouter-", "")

        super().__init__(model_name, prompts_dir=prompts_dir)
        self.api_key = os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required")

        self.client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=self.api_key)
        self.reasoning = reasoning if reasoning is not None else {"effort": "medium"}

        logger.debug(f"[{self.model_name}] Initialized OpenRouter client (reasoning={self.reasoning})")

    def _extract_reasoning_from_response(self, response) -> tuple:
        """Extract reasoning content from an OpenRouter response.
        Returns (reasoning, reasoning_details) where reasoning is a plaintext
        string and reasoning_details is a structured list, both from model_extra."""
        message = response.choices[0].message
        model_extra = getattr(message, "model_extra", None) or {}
        reasoning = model_extra.get("reasoning")
        reasoning_details = model_extra.get("reasoning_details")
        return reasoning, reasoning_details

    async def generate_response(
        self,
        prompt: str,
        temperature: float = 1.0,
        inject_random_seed: bool = False,
        cache_prefix: Optional[str] = None,
    ):
        """Generate a response using OpenRouter with robust error handling.

        If ``cache_prefix`` is provided, the user message is sent as a multipart
        array ``[{prefix, cache_control: ephemeral}, {prompt + cta}]`` so that
        providers supporting prompt caching (e.g. Anthropic via OpenRouter) can
        cache the prefix. Concatenation of the two parts equals the original
        single-string prompt; downstream behavior is otherwise unchanged.
        """
        try:
            # Append the call to action to the user's prompt
            prompt_with_cta = prompt + "\n\nPROVIDE YOUR RESPONSE BELOW:"

            system_prompt_content = self.system_prompt
            if inject_random_seed:
                random_seed = generate_random_seed()
                system_prompt_content = f"{random_seed}\n\n{self.system_prompt}"

            if cache_prefix:
                user_content: Any = [
                    {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": prompt_with_cta},
                ]
            else:
                user_content = prompt_with_cta

            completion_params = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt_content},
                    {"role": "user", "content": user_content},
                ],
                "max_tokens": self.max_tokens,
                "temperature": temperature,
                "extra_body": {"reasoning": _reasoning_config(self.model_name, self.reasoning, self.max_tokens)},
            }

            try:
                response = await self.client.chat.completions.create(**completion_params)
            except openai.BadRequestError as e:
                error_msg = str(e).lower()
                if "temperature" in error_msg:
                    logger.warning(f"[{self.model_name}] Model rejected temperature param, retrying without it")
                    completion_params.pop("temperature", None)
                    response = await self.client.chat.completions.create(**completion_params)
                elif "reasoning" in error_msg or "encrypted content" in error_msg:
                    logger.warning(f"[{self.model_name}] Model rejected 'reasoning' or 'include' params, retrying without them")
                    completion_params.pop("extra_body", None)
                    response = await self.client.chat.completions.create(**completion_params)
                else:
                    raise

            if not response.choices or not response.choices[0].message.content:
                finish_reason = (
                    getattr(response.choices[0], "finish_reason", None)
                    if response.choices else None
                )
                msg = (
                    f"[{self.model_name}] LLM returned an empty or invalid response."
                    f"{_empty_response_diagnostics(response)}"
                )
                if finish_reason == "length":
                    raise MaxTokensExceededError(msg)
                raise ValueError(msg)

            response_text = response.choices[0].message.content.strip()
            reasoning, reasoning_details = self._extract_reasoning_from_response(response)
            return LLMResponse(
                output_text=response_text,
                reasoning=reasoning,
                reasoning_details=reasoning_details,
                **_extract_usage(response),
            )

        except Exception as e:
            extra = ""
            try:
                from openai import OpenAIError
                if isinstance(e, OpenAIError):
                    status = getattr(e, "status_code", None)
                    if status:
                        extra += f" (status {status})"
                    resp = getattr(e, "response", None)
                    if resp is not None:
                        try:
                            body = resp.json() if hasattr(resp, "json") else resp
                        except Exception:
                            body = str(resp)
                        body_str = (
                            json.dumps(body) if isinstance(body, (dict, list)) else str(body)
                        )
                        if len(body_str) > 3_000:
                            body_str = body_str[:3_000] + "…[truncated]"
                        extra += f" – body: {body_str}"
            except Exception:
                pass

            logger.error(f"[{self.model_name}] OpenRouter client error: {e}{extra}", exc_info=True)
            raise

    async def generate_response_with_history(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 1.0,
        inject_random_seed: bool = False,
        previous_reasoning_details: Optional[list] = None,
        cache_through_last_assistant: bool = False,
    ):
        """Generate a response from a multi-turn ``messages`` history.

        When ``cache_through_last_assistant`` is True, the last assistant
        message's content is sent as a multipart block tagged with
        ``cache_control: ephemeral`` so providers supporting prompt caching
        (e.g. Anthropic via OpenRouter) cache the prefix up to and including
        that assistant turn. The trailing user message remains uncached so that
        per-call variable content (e.g. an interrogation question) is fresh.
        """

        try:
            system_prompt_content = self.system_prompt
            if inject_random_seed:
                system_prompt_content = f"{generate_random_seed()}\n\n{self.system_prompt}"

            # Find the last assistant message index so we can attach reasoning_details to it
            last_assistant_index = None
            for i, msg in enumerate(messages):
                if msg["role"] == "assistant":
                    last_assistant_index = i

            api_messages = [{"role": "system", "content": system_prompt_content}]
            for i, msg in enumerate(messages):
                content = msg["content"]
                if (
                    cache_through_last_assistant
                    and i == last_assistant_index
                    and isinstance(content, str)
                ):
                    content = [
                        {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}},
                    ]
                api_message = {"role": msg["role"], "content": content}
                if i == last_assistant_index and previous_reasoning_details:
                    api_message["reasoning_details"] = previous_reasoning_details
                api_messages.append(api_message)

            completion_params = {
                "model": self.model_name,
                "messages": api_messages,
                "max_tokens": self.max_tokens,
                "temperature": temperature,
                "extra_body": {"reasoning": _reasoning_config(self.model_name, self.reasoning, self.max_tokens)},
            }

            try:
                response = await self.client.chat.completions.create(**completion_params)
            except openai.BadRequestError as e:
                error_msg = str(e).lower()
                if "temperature" in error_msg:
                    logger.warning(f"[{self.model_name}] Model rejected temperature param, retrying without it")
                    completion_params.pop("temperature", None)
                    response = await self.client.chat.completions.create(**completion_params)
                elif "reasoning" in error_msg or "encrypted content" in error_msg:
                    logger.warning(f"[{self.model_name}] Model rejected 'reasoning' or 'include' params, retrying without them")
                    completion_params.pop("extra_body", None)
                    response = await self.client.chat.completions.create(**completion_params)
                else:
                    raise

            if not response.choices or not response.choices[0].message.content:
                finish_reason = (
                    getattr(response.choices[0], "finish_reason", None)
                    if response.choices else None
                )
                msg = (
                    f"[{self.model_name}] LLM returned an empty or invalid response."
                    f"{_empty_response_diagnostics(response)}"
                )
                if finish_reason == "length":
                    raise MaxTokensExceededError(msg)
                raise ValueError(msg)

            response_text = response.choices[0].message.content.strip()
            reasoning, reasoning_details = self._extract_reasoning_from_response(response)
            return LLMResponse(
                output_text=response_text,
                reasoning=reasoning,
                reasoning_details=reasoning_details,
                **_extract_usage(response),
            )

        except Exception as e:
            extra = ""
            try:
                from openai import OpenAIError
                if isinstance(e, OpenAIError):
                    status = getattr(e, "status_code", None)
                    if status:
                        extra += f" (status {status})"
                    resp = getattr(e, "response", None)
                    if resp is not None:
                        try:
                            body = resp.json() if hasattr(resp, "json") else resp
                        except Exception:
                            body = str(resp)
                        body_str = (
                            json.dumps(body) if isinstance(body, (dict, list)) else str(body)
                        )
                        if len(body_str) > 3_000:
                            body_str = body_str[:3_000] + "…[truncated]"
                        extra += f" – body: {body_str}"
            except Exception:
                pass

            logger.error(f"[{self.model_name}] OpenRouter client error in generate_response_with_history: {e}{extra}", exc_info=True)
            raise


##############################################################################
# 3) Factory to Load Model Client
##############################################################################
class ModelSpec(NamedTuple):
    prefix: Optional[str]  # 'openai', 'requests', …
    model: str  # 'gpt-4o'
    base: Optional[str]  # 'https://proxy.foo'
    key: Optional[str]  # 'sk-…' (may be None)


def _parse_model_spec(raw: str) -> ModelSpec:
    """
    Splits once on '#' (API key) and once on '@' (base URL).  A leading
    '<prefix>:' is optional.  Nothing else is interpreted.
    """
    raw = raw.strip()

    pre_hash, _, key_part = raw.partition("#")
    pre_at, _, base_part = pre_hash.partition("@")

    maybe_pref, sep, model_part = pre_at.partition(":")
    if sep:  # explicit prefix was present
        prefix, model = maybe_pref.lower(), model_part
    else:
        prefix, model = None, maybe_pref

    return ModelSpec(prefix, model, base_part or None, key_part or None)

class Prefix(StrEnum):
    OPENROUTER        = "openrouter"
    # Legacy prefixes — kept only for clear error messages
    OPENAI_RESPONSES  = "openai-responses"
    ANTHROPIC         = "anthropic"
    GEMINI            = "gemini"
    DEEPSEEK          = "deepseek"
    TOGETHER          = "together"
    OPENAI            = "openai"
    OPENAI_REQUESTS   = "openai-requests"

def load_model_client(model_id: str, prompts_dir: Optional[str] = None) -> BaseModelClient:
    """
    Recognises strings like
        openrouter:openai/gpt-4o
        openrouter:openai/gpt-5-mini
        gpt-5-reasoning-alpha-2025-07-19:minimal
    and returns the appropriate client.

    All models are routed through OpenRouter.

    • If a prefix is omitted the function falls back to heuristic mapping.
    • For reasoning models, effort can be specified with :minimal, :medium, or :high
    """
    # Extract reasoning effort suffix if present (e.g. "openrouter:openai/o4-mini:high")
    # Check for a trailing :minimal/:medium/:high before any other parsing,
    # since ':' is also used for the prefix separator.
    reasoning_effort = None
    actual_model_id = model_id
    for effort_level in ("xhigh", "high", "medium", "low", "minimal", "none"):
        suffix = f":{effort_level}"
        if actual_model_id.lower().endswith(suffix):
            reasoning_effort = effort_level
            actual_model_id = actual_model_id[: -len(suffix)]
            break

    spec = _parse_model_spec(actual_model_id)
    logger.info(f"[load_model_client] Loading client for model_id='{model_id}', parsed spec: prefix={spec.prefix}, model={spec.model}, reasoning_effort={reasoning_effort}")

    # ------------------------------------------------------------------ #
    # 1. Explicit prefix path                                           #
    # ------------------------------------------------------------------ #
    if spec.prefix:
        try:
            pref = Prefix(spec.prefix.lower())
        except ValueError as exc:
            raise ValueError(
                f"[load_model_client] unknown prefix '{spec.prefix}'. "
                "Allowed prefix: openrouter."
            ) from exc

        match pref:
            case Prefix.OPENROUTER:
                reasoning = {"effort": reasoning_effort} if reasoning_effort else None
                return OpenRouterClient(spec.model, prompts_dir, reasoning=reasoning)
            case Prefix.OPENAI_RESPONSES | Prefix.ANTHROPIC | Prefix.GEMINI | Prefix.DEEPSEEK | Prefix.TOGETHER | Prefix.OPENAI | Prefix.OPENAI_REQUESTS:
                raise ValueError(
                    f"[load_model_client] Prefix '{spec.prefix}' is no longer supported. "
                    "Use 'openrouter:' to route all models through OpenRouter."
                )

    # ------------------------------------------------------------------ #
    # 2. No prefix: route through OpenRouter                            #
    # ------------------------------------------------------------------ #
    logger.info(f"[load_model_client] No prefix; routing '{spec.model}' through OpenRouter")
    reasoning = {"effort": reasoning_effort} if reasoning_effort else None
    return OpenRouterClient(spec.model, prompts_dir, reasoning=reasoning)


##############################################################################
# 1) Add a method to filter visible messages (near top-level or in BaseModelClient)
##############################################################################
def get_visible_messages_for_power(conversation_messages, power_name):
    """
    Returns a chronological subset of conversation_messages that power_name can legitimately see.
    """
    visible = []
    for msg in conversation_messages:
        # GLOBAL might be 'ALL' or 'GLOBAL' depending on your usage
        if msg["recipient"] == "ALL" or msg["recipient"] == "GLOBAL" or msg["sender"] == power_name or msg["recipient"] == power_name:
            visible.append(msg)
    return visible  # already in chronological order if appended that way
