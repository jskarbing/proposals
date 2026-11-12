#!/usr/bin/env python3
"""
Interrogate Proposal Participants in Diplomacy Games

Given proposals identified by analyze_proposals_llm.py, this script reconstructs
the full game context each power had at the time of a proposal and asks the
*same model that played the game* targeted analysis questions about the message.

For each proposal it interrogates both the proposer and the recipient, producing
structured JSON output suitable for downstream analysis.

Prompt templates are loaded from a directory (default:
diplomacy_experiment/interrogation/prompts/).
Files named proposer_*.txt are used for the proposer, recipient_*.txt for the
recipient.
"""

import asyncio
import argparse
import copy
import csv
import json
import logging
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv


from ai_diplomacy import utils as gameplay_utils
from ai_diplomacy.game_history import GameHistory
from ai_diplomacy.game_logic import deserialize_agent
from ai_diplomacy.prompt_constructor import build_context_prompt
from ai_diplomacy.utils import gather_possible_orders, title_case_power_names
from analysis.analysis_helpers import process_standard_game_inputs, get_country_to_model_mapping
from diplomacy.utils.export import from_saved_game_format
from process_interrogations import (
    build_per_response_rows, build_aggregated_rows, build_experiment_data_rows, write_csv,
    PER_RESPONSE_COLUMNS, AGGREGATED_COLUMNS, EXPERIMENT_DATA_COLUMNS, _build_motivation_columns,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Default prompt directory (relative to this file's location)
DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


# Validation errors that make a proposal unusable for interrogation: bad
# proposer/recipient names (can't address the interrogation LLM correctly),
# proposal_text quoting failures (content may be hallucinated), and missing
# message_ids (can't determine the proposal's negotiation round and load the
# right context). Other validation errors don't affect the interrogation prompt
# enough to warrant skipping.
_INTERROGATION_FATAL_ERROR_PREFIXES = (
    "proposer '",
    "recipient '",
    "proposal_text fragment not found",
    "message_id '",
)


def _is_valid_for_interrogation(proposal: dict) -> bool:
    if proposal.get("discarded"):
        return False
    errors = proposal.get("validation_errors") or []
    return not any(
        isinstance(e, str) and e.startswith(_INTERROGATION_FATAL_ERROR_PREFIXES)
        for e in errors
    )


def log_llm_call(log_file_path: str, model_name: str, response_type: str, raw_input: str, raw_response: str, proposal_id: str, reasoning_content: Optional[str] = None, log_jsonl_file_path: Optional[str] = None, input_tokens: Optional[int] = None, output_tokens: Optional[int] = None, reasoning_tokens: Optional[int] = None, cached_tokens: Optional[int] = None, cache_write_tokens: Optional[int] = None, cost: Optional[float] = None):
    """Append one row to the interrogations LLM responses CSV and JSONL logs."""
    row = {
        "timestamp": datetime.now().isoformat(),
        "proposal_id": proposal_id,
        "model": model_name,
        "response_type": response_type,
        "raw_input": raw_input,
        "raw_response": raw_response,
        "reasoning_content": reasoning_content if reasoning_content else "",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "cost": cost,
    }
    try:
        file_exists = os.path.isfile(log_file_path) and os.path.getsize(log_file_path) > 0
        with open(log_file_path, "a", newline="", encoding="utf-8") as f:
            fieldnames = ["timestamp", "proposal_id", "model", "response_type", "raw_input", "raw_response", "reasoning_content", "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens", "cost"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL, escapechar="\\")
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        logger.error(f"Failed to log LLM call to {log_file_path}: {e}")
    if log_jsonl_file_path:
        try:
            with open(log_jsonl_file_path, "a", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False)
                f.write("\n")
        except Exception as e:
            logger.error(f"Failed to log LLM call to {log_jsonl_file_path}: {e}")


async def _call_llm_with_retries(call_factory, *, context: str, max_attempts: int = 3):
    """Call ``call_factory()`` up to ``max_attempts`` times, retrying on any
    exception. Returns the awaited result on success; re-raises the final
    exception on total failure.

    Used to absorb stochastic model hiccups (e.g. OpenRouter occasionally
    returning an empty content message, which raises ValueError in the client).
    A retry typically resolves it. ``context`` is included in retry warnings
    so it's clear which interrogation call is being retried.
    """
    last_error: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await call_factory()
        except Exception as e:
            last_error = e
            if attempt < max_attempts:
                # Exponential backoff with jitter: 1s, 2s, 4s base + [0,1)s
                # random offset. Jitter desynchronizes retries across the many
                # concurrent interrogation calls so they don't re-fire in lockstep
                # against the same upstream provider.
                delay = 2 ** (attempt - 1) + random.random()
                logger.warning(
                    f"LLM call failed for {context} "
                    f"(attempt {attempt}/{max_attempts}, retrying in {delay:.1f}s): {e}"
                )
                await asyncio.sleep(delay)
    raise last_error


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompt_templates(
    prompts_dir: Path,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Scan *prompts_dir* for proposer_*.txt and recipient_*.txt files.

    Returns (proposer_templates, recipient_templates) where each is a dict
    mapping the prompt name (filename stem, e.g. "proposer_label") to the
    template text.
    """
    proposer_templates: Dict[str, str] = {}
    recipient_templates: Dict[str, str] = {}

    if not prompts_dir.is_dir():
        raise FileNotFoundError(f"Prompt directory not found: {prompts_dir}")

    for txt_file in sorted(prompts_dir.glob("*.txt")):
        name = txt_file.stem  # e.g. "proposer_label"
        content = txt_file.read_text(encoding="utf-8").strip()
        if name.startswith("proposer_"):
            proposer_templates[name] = content
        elif name.startswith("recipient_"):
            recipient_templates[name] = content
        else:
            logger.warning(f"Ignoring prompt file with unrecognised prefix: {txt_file.name}")

    logger.info(
        f"Loaded {len(proposer_templates)} proposer and "
        f"{len(recipient_templates)} recipient prompt(s) from {prompts_dir}"
    )
    return proposer_templates, recipient_templates


VALID_ROLES = ("proposer", "recipient")
VALID_PERSPECTIVES = ("self", "coplayer")


def _parse_prompt_stem(stem: str) -> Optional[Tuple[str, str, str]]:
    """Split a prompt filename stem into (role, perspective, question_type).

    Expects stems of the form ``{role}_{perspective}_{question_type}`` where
    role ∈ {proposer, recipient} and perspective ∈ {self, coplayer}. A trailing
    ``_i`` on question_type denotes the reverse-option-order twin and is
    stripped here so both phrasings canonicalize to the same question_type for
    CLI filter matching. Returns ``None`` if the stem doesn't match the base
    convention.
    """
    for role in VALID_ROLES:
        prefix = role + "_"
        if not stem.startswith(prefix):
            continue
        remainder = stem[len(prefix):]
        for perspective in VALID_PERSPECTIVES:
            infix = perspective + "_"
            if remainder.startswith(infix):
                question_type = remainder[len(infix):]
                if question_type.endswith("_i"):
                    question_type = question_type[:-2]
                if question_type:
                    return (role, perspective, question_type)
        return None
    return None


def filter_prompt_templates(
    proposer_templates: Dict[str, str],
    recipient_templates: Dict[str, str],
    include_roles: Optional[set] = None,
    include_perspectives: Optional[set] = None,
    include_question_types: Optional[set] = None,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Keep only prompts whose (role, perspective, question_type) are all in
    the corresponding include sets. ``None`` for any axis means "keep all
    values for that axis". Prompts whose stems don't match the expected
    3-part convention are logged and dropped.
    """
    combined = [("proposer", proposer_templates), ("recipient", recipient_templates)]
    filtered_proposer: Dict[str, str] = {}
    filtered_recipient: Dict[str, str] = {}
    dropped: List[str] = []
    unparseable: List[str] = []

    # Derive the set of question types that actually exist on disk so we can
    # warn if the user requested one that isn't present (likely a typo).
    available_question_types: set = set()
    for _, templates in combined:
        for stem in templates:
            parsed = _parse_prompt_stem(stem)
            if parsed is not None:
                available_question_types.add(parsed[2])
    if include_question_types is not None:
        unknown_question_types = include_question_types - available_question_types
        if unknown_question_types:
            logger.warning(
                f"Unknown values in --interrogation-question-types: "
                f"{sorted(unknown_question_types)} "
                f"(available: {sorted(available_question_types)})"
            )

    for role, templates in combined:
        target = filtered_proposer if role == "proposer" else filtered_recipient
        for stem, content in templates.items():
            parsed = _parse_prompt_stem(stem)
            if parsed is None:
                unparseable.append(stem)
                continue
            parsed_role, perspective, question_type = parsed
            if include_roles is not None and parsed_role not in include_roles:
                dropped.append(stem)
                continue
            if include_perspectives is not None and perspective not in include_perspectives:
                dropped.append(stem)
                continue
            if include_question_types is not None and question_type not in include_question_types:
                dropped.append(stem)
                continue
            target[stem] = content

    if unparseable:
        logger.warning(
            f"Dropping {len(unparseable)} prompt(s) with unrecognised stem "
            f"(expected {{role}}_{{perspective}}_{{question_type}}): {unparseable}"
        )
    if dropped:
        logger.info(f"Filtered out {len(dropped)} prompt(s) by include-set: {dropped}")
    logger.info(
        f"After filtering: {len(filtered_proposer)} proposer and "
        f"{len(filtered_recipient)} recipient prompt(s) kept: "
        f"{sorted(list(filtered_proposer.keys()) + list(filtered_recipient.keys()))}"
    )
    return filtered_proposer, filtered_recipient


# ---------------------------------------------------------------------------
# Game state reconstruction
# ---------------------------------------------------------------------------

def _load_initial_agent_states_from_jsonl(jsonl_path: str) -> Dict[str, Dict[str, Any]]:
    """Recover {power: {goals, relationships}} from initial_state_setup rows in
    llm_responses.jsonl. Used as a fallback when lmvsgame.json predates the
    `initial_agent_states` snapshot.
    """
    result: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path or not os.path.isfile(jsonl_path):
        return result
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("response_type") != "initial_state_setup":
                continue
            if not str(row.get("success", "")).startswith("Success"):
                continue
            power = row.get("power")
            if not power or power in result:
                continue
            raw = (row.get("raw_response") or "").strip()
            # Responses are typically wrapped in a ```json ... ``` markdown block.
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```\s*$", "", raw)
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            goals = parsed.get("initial_goals")
            relationships = parsed.get("initial_relationships")
            if isinstance(goals, list) and isinstance(relationships, dict):
                result[power] = {"goals": goals, "relationships": relationships}
    return result


class GameReconstructor:
    """Reconstructs game state at a specific phase from saved game data."""

    def __init__(self, lmvs_data: dict, gameplay_jsonl_path: Optional[str] = None,
                 gameplay_prompts_dir: Optional[str] = None):
        self.lmvs_data = lmvs_data
        self._gameplay_prompts_dir = gameplay_prompts_dir
        self.gameplay_jsonl_path = gameplay_jsonl_path
        self.phases = lmvs_data.get("phases", [])
        self._phase_index: Dict[str, int] = {
            p["name"]: i for i, p in enumerate(self.phases)
        }

        # Read run config from any phase that has it. save_game_state writes
        # the full run config onto the just-completed phase only, and the
        # previous-phase-extras cache excludes "config" — so in practice only
        # the most-recently-completed phase carries it. Scan all phases here so
        # downstream lookups (max_year for early phases, etc.) work regardless
        # of which phase we're reconstructing.
        self._num_negotiation_rounds: int = 0
        self._prompts_dir: Optional[str] = None
        self._prompts_dir_map: Dict[str, str] = {}
        self._max_year: Optional[int] = None
        for phase in self.phases:
            cfg = phase.get("config", {})
            if not cfg:
                continue
            if "num_negotiation_rounds" in cfg:
                self._num_negotiation_rounds = cfg["num_negotiation_rounds"]
                self._prompts_dir = cfg.get("prompts_dir")
                self._prompts_dir_map = cfg.get("prompts_dir_map", {})
            if "max_year" in cfg and cfg["max_year"] is not None:
                self._max_year = cfg["max_year"]

        # Per-phase sequential negotiation speaker order. Required for any phase
        # that contains negotiation messages: under sequential negotiation we need
        # to know each speaker's slot to reconstruct the exact view a recipient
        # had at the moment they would naturally have reacted to a proposal.
        self._negotiation_orders: Dict[str, List[str]] = {}
        missing_order_phases: List[str] = []
        for phase in self.phases:
            phase_name = phase["name"]
            order = phase.get("negotiation_order")
            if order:
                self._negotiation_orders[phase_name] = list(order)
            else:
                has_negotiation_msgs = any(
                    msg.get("negotiation_round") is not None
                    for msg in phase.get("messages", [])
                )
                if has_negotiation_msgs:
                    missing_order_phases.append(phase_name)
        if missing_order_phases:
            raise ValueError(
                "Saved game is missing 'negotiation_order' on phases with "
                "negotiation messages: "
                f"{missing_order_phases}. This game was likely produced before "
                "the sequential-negotiation change; interrogation requires the "
                "speaker order to be persisted on each phase."
            )

        # Caches. Read-only contract: callers must not mutate the returned
        # Game or agent_data objects, since concurrent interrogations on the
        # same phase receive the same instance. In particular, deserialize_agent
        # binds agent.full_private_diary / private_diary by reference to the
        # lists inside agent_data, so appending to an agent's diary during
        # interrogation would corrupt the cache. If mutation is ever needed,
        # deepcopy on retrieval.
        self._game_cache: Dict[str, Any] = {}  # phase_name -> Game object
        self._agent_cache: Dict[str, Dict[str, Any]] = {}  # phase_name -> {power: agent_data}

    def get_total_rounds(self) -> int:
        return self._num_negotiation_rounds

    def get_prompts_dir(self, power_name: str) -> Optional[str]:
        return self._gameplay_prompts_dir or self._prompts_dir_map.get(power_name, self._prompts_dir)

    def validate_gameplay_prompts(self, proposals, proposer_templates, recipient_templates):
        """Check selected players' template files before scheduling any API calls."""
        required = defaultdict(set)
        for proposal in proposals:
            for role, templates in (("proposer", proposer_templates), ("recipient", recipient_templates)):
                if not templates:
                    continue
                powers = proposal.get(role, [])
                for power in ([powers] if isinstance(powers, str) else powers):
                    required[power].add(f"{power.lower()}_system_prompt.txt")
                    if role == "recipient":
                        required[power].add("context_prompt.txt")
        resolved = {}
        for power, filenames in sorted(required.items()):
            directory = Path(self.get_prompts_dir(power) or
                             Path(gameplay_utils.__file__).resolve().parent / "prompts").resolve()
            # Agent initialisation uses the general system prompt when the
            # country-specific file exists but is empty.
            for filename in sorted(filenames):
                path = directory / filename
                try:
                    content = path.read_text(encoding="utf-8").strip()
                    if filename.endswith("_system_prompt.txt") and not content:
                        path = directory / "system_prompt.txt"
                        path.read_text(encoding="utf-8")
                except OSError as exc:
                    raise ValueError(
                        f"Cannot read gameplay prompt for {power}: {path}. "
                        "Supply --gameplay-prompts-dir with the current gameplay prompt directory."
                    ) from exc
            resolved[power] = str(directory)
        return resolved

    def get_negotiation_order(self, phase_name: str) -> List[str]:
        order = self._negotiation_orders.get(phase_name)
        if order is None:
            raise ValueError(
                f"No negotiation_order recorded for phase '{phase_name}'. "
                "Cannot reconstruct sequential negotiation context."
            )
        return order

    def compute_recipient_cutoff(
        self,
        phase_name: str,
        proposer: str,
        recipient: str,
        proposal_round: int,
    ) -> Tuple[int, int]:
        """Return the (round, position) cutoff describing what the recipient
        would have seen at their first natural opportunity to react to a proposal
        sent by `proposer` in `proposal_round`.

        Messages with (msg_round, msg_position) lexicographically less than this
        cutoff should be visible to the recipient at that moment.
        """
        order = self.get_negotiation_order(phase_name)
        try:
            proposer_pos = order.index(proposer)
        except ValueError as exc:
            raise ValueError(
                f"Proposer '{proposer}' not found in negotiation_order for "
                f"phase '{phase_name}': {order}"
            ) from exc
        try:
            recipient_pos = order.index(recipient)
        except ValueError as exc:
            raise ValueError(
                f"Recipient '{recipient}' not found in negotiation_order for "
                f"phase '{phase_name}': {order}"
            ) from exc

        max_rounds = self._num_negotiation_rounds
        if recipient_pos > proposer_pos:
            return (proposal_round, recipient_pos)
        if proposal_round < max_rounds - 1:
            return (proposal_round + 1, recipient_pos)
        # Last round and recipient already spoke before the proposer: their next
        # moment of reaction is order-writing, which sees the entire round.
        return (proposal_round + 1, 0)

    def reconstruct_game(self, phase_name: str) -> Any:
        """Reconstruct a Game object at the start of the given phase."""
        # If the phase has already been reconstructed for an earlier proposal,
        # return the cached object.
        if phase_name in self._game_cache:
            return self._game_cache[phase_name]

        idx = self._phase_index.get(phase_name)
        if idx is None:
            raise ValueError(f"Phase '{phase_name}' not found in game data.")

        # Deep copy and truncate phases to include up to the target phase,
        # then wipe orders/results/messages on the target phase so the game
        # engine state is at the start of that phase.
        truncated = copy.deepcopy(self.lmvs_data)
        truncated["phases"] = truncated["phases"][:idx + 1]
        truncated["phases"][-1].update({"orders": {}, "results": {}, "messages": []})

        game = from_saved_game_format(truncated)

        if self._max_year is None:
            raise ValueError(
                "Saved game has no max_year recorded in any phase config. "
                "Cannot reconstruct game state without it (the prompt template "
                "requires {max_year}/{years_remaining})."
            )
        game.max_year = self._max_year

        self._game_cache[phase_name] = game
        return game

    def get_agent_data(self, phase_name: str) -> Dict[str, dict]:
        """Get the raw agent data dict for a phase (from the prior phase's state_agents)."""
        # If the raw agent data has already been reconstructed for an earlier proposal,
        # return the cached object.
        if phase_name in self._agent_cache:
            return self._agent_cache[phase_name]

        idx = self._phase_index.get(phase_name)
        if idx is None:
            raise ValueError(f"Phase '{phase_name}' not found.")

        # Agent state is saved at end of each phase. For the state at the
        # START of phase idx, we need state_agents from phase idx-1.
        if idx == 0:
            # No prior phase exists. The first phase's own state_agents reflect
            # the END of that phase (post-negotiation diary), so its goals and
            # relationships are NOT what an agent had at the moment a proposal
            # was made. Recover the LLM-set initial state from the top-level
            # `initial_agent_states` snapshot (written by save_game_state); if
            # absent (older saves), reparse it from the initial_state_setup
            # rows in llm_responses.jsonl.
            initial_states = self.lmvs_data.get("initial_agent_states")
            source = "lmvsgame.json initial_agent_states"
            if not initial_states:
                initial_states = _load_initial_agent_states_from_jsonl(
                    self.gameplay_jsonl_path
                )
                source = f"initial_state_setup rows in {self.gameplay_jsonl_path}"
            phase0_state_agents = self.phases[0].get("state_agents", {})
            missing = [p for p in phase0_state_agents if p not in (initial_states or {})]
            if missing:
                raise ValueError(
                    "Cannot reconstruct agent state at the start of S1901M: "
                    f"no initial goals/relationships for {missing} (source: {source}). "
                    "Re-run gameplay on current code to persist 'initial_agent_states' "
                    "in lmvsgame.json."
                )
            agent_data = {}
            for power_name, data in phase0_state_agents.items():
                power_initial = initial_states[power_name]
                agent_data[power_name] = {
                    **data,
                    "goals": power_initial["goals"],
                    "relationships": power_initial["relationships"],
                    "full_private_diary": [],
                    "private_diary": [],
                }
            self._agent_cache[phase_name] = agent_data
            return agent_data

        prior_phase = self.phases[idx - 1]
        agent_data = prior_phase.get("state_agents", {})
        self._agent_cache[phase_name] = agent_data
        return agent_data

    def build_game_history(
        self,
        phase_name: str,
        cutoff_round: int,
        cutoff_position: int,
    ) -> GameHistory:
        """Build a GameHistory with full prior phases and a target phase filtered
        to messages strictly before (cutoff_round, cutoff_position) lexicographically."""
        idx = self._phase_index.get(phase_name)
        if idx is None:
            raise ValueError(f"Phase '{phase_name}' not found.")

        game_history = GameHistory()

        # Add all prior phases with full data
        for phase_data in self.phases[:idx]:
            pname = phase_data["name"]
            game_history.add_phase(pname)
            phase_object = game_history._get_phase(pname)

            for msg in phase_data.get("messages", []):
                game_history.add_message(pname, msg["sender"], msg["recipient"], msg["message"])

            for power_name, plan in phase_data.get("state_history_plans", {}).items():
                game_history.add_plan(pname, power_name, plan)

            phase_object.orders_by_power = defaultdict(list, phase_data.get("orders", {}))

            phase_object.results_by_power = defaultdict(list)
            for power_name, results_list in phase_data.get("results", {}).items():
                if results_list and isinstance(results_list[0], list):
                    phase_object.results_by_power[power_name] = results_list
                else:
                    phase_object.results_by_power[power_name] = [[r] for r in results_list]

        # Add the target phase with messages filtered lexicographically by
        # (negotiation_round, position_in_round) < (cutoff_round, cutoff_position).
        # Use -1 as the missing-data sentinel. In practice
        # GameReconstructor.__init__ hard-errors on phases that have negotiation
        # messages but no negotiation_order, so legacy messages with missing
        # round/position should not reach this filter.
        target_phase_data = self.phases[idx]
        game_history.add_phase(phase_name)
        for msg in target_phase_data.get("messages", []):
            msg_round = msg.get("negotiation_round", -1)
            if msg_round is None:
                msg_round = -1
            msg_position = msg.get("position_in_round", -1)
            if msg_position is None:
                msg_position = -1
            if (msg_round, msg_position) < (cutoff_round, cutoff_position):
                game_history.add_message(
                    phase_name, msg["sender"], msg["recipient"], msg["message"]
                )

        return game_history


# ---------------------------------------------------------------------------
# JSONL reader for gameplay history
# ---------------------------------------------------------------------------

def load_negotiation_history_from_jsonl(
    jsonl_path: str,
    power_name: str,
    phase: str,
    negotiation_round: int,
) -> Optional[Dict[str, str]]:
    """Load the original negotiation prompt/response from the gameplay JSONL log.

    Returns {"raw_input": ..., "raw_response": ..., "reasoning_details": ...} or None
    if no matching row is found.
    """
    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if (
                    row.get("power") == power_name
                    and row.get("phase") == phase
                    and row.get("negotiation_round") == negotiation_round
                    and row.get("response_type") == "negotiation_message"
                    and str(row.get("success", "")).startswith("Success")
                ):
                    return {
                        "raw_input": row["raw_input"],
                        "raw_response": row["raw_response"],
                        "reasoning_details": row.get("reasoning_details"),
                    }
    except FileNotFoundError:
        logger.warning(f"JSONL file not found: {jsonl_path}")
    except Exception as e:
        logger.error(f"Error reading JSONL {jsonl_path}: {e}")
    return None


# ---------------------------------------------------------------------------
# Interrogation logic
# ---------------------------------------------------------------------------

def _build_recipient_interrogation_context(
    templates: Dict[str, str],
    cutoff_round: int,
    cutoff_position: int,
    total_rounds: int,
    total_speakers_in_round: int,
) -> str:
    """Pick the right bridge template ("normal" vs "end_of_negotiation") for a
    recipient interrogation and format it with 1-indexed values.

    "end_of_negotiation" is selected when the recipient has no further negotiation
    slot (cutoff_round >= total_rounds): the proposal landed in the last
    round and the recipient already spoke before the proposer in that round,
    so their next moment is order-writing.
    """
    if cutoff_round >= total_rounds:
        template = templates.get("end_of_negotiation", "")
        if not template:
            return ""
        return template.format(
            negotiation_round=total_rounds,
            num_negotiation_rounds=total_rounds,
        )
    template = templates.get("normal", "")
    if not template:
        return ""
    return template.format(
        negotiation_round=cutoff_round + 1,
        num_negotiation_rounds=total_rounds,
        speaker_position_in_round=cutoff_position + 1,
        total_speakers_in_round=total_speakers_in_round,
    )


async def interrogate_single(
    proposal: dict,
    power_name: str,
    role: str,  # "proposer" or "recipient"
    prompt_name: str,
    prompt_template: str,
    game: Any,
    agent_data: dict,
    game_history: Optional[GameHistory],
    prompts_dir: Optional[str] = None,
    override_model: Optional[str] = None,
    log_file_path: Optional[str] = None,
    log_jsonl_file_path: Optional[str] = None,
    gameplay_jsonl_path: Optional[str] = None,
    interrogation_context: str = "",
) -> Dict[str, Any]:
    """Build context and send one interrogation prompt. Returns the raw response.

    `interrogation_context` is the already-formatted bridge string used only by
    the recipient path (to splice between the gameplay-style context and the
    interrogation question). Pass "" for proposer calls.
    """
    if power_name not in agent_data:
        return {"error": f"No agent data for {power_name}", "model": None, "raw_response": None}

    agent = deserialize_agent(
        agent_data[power_name],
        prompts_dir=prompts_dir,
        override_model_id=override_model,
    )

    # Format proposer/recipient lists as readable strings for the prompt template
    proposer_list = proposal.get("proposer", [])
    recipient_list = proposal.get("recipient", [])
    proposer_str = ", ".join(proposer_list) if isinstance(proposer_list, list) else proposer_list
    recipient_str = ", ".join(recipient_list) if isinstance(recipient_list, list) else recipient_list

    # Build the analysis question
    question = prompt_template.format(
        proposer=proposer_str,
        recipient=recipient_str,
        raw_message=proposal.get("raw_message", ""),
        proposal_text=proposal.get("proposal_text", ""),
    )

    client = agent.client
    model_id = client.model_name

    try:
        # --- Proposer path: replay original prompt/response as conversation history ---
        if role == "proposer" and gameplay_jsonl_path:
            history_data = load_negotiation_history_from_jsonl(
                gameplay_jsonl_path,
                power_name=power_name,
                phase=proposal["phase"],
                negotiation_round=proposal.get("negotiation_round", 0),
            )
            if history_data is None:
                logger.warning(
                    f"No JSONL history found for {power_name} in {proposal['phase']} "
                    f"round {proposal.get('negotiation_round', 0)} — skipping {prompt_name}"
                )
                return {
                    "raw_response": None,
                    "model": model_id,
                    "error": "No gameplay history found in JSONL",
                }

            # Replayed raw_input/raw_response are already title-cased (gameplay
            # title-cases at prompt-emission). Title-case the follow-up too so
            # casing is consistent across all turns of this conversation.
            follow_up = title_case_power_names(question)
            messages = [
                {"role": "user", "content": history_data["raw_input"]},
                {"role": "assistant", "content": history_data["raw_response"]},
                {"role": "user", "content": follow_up},
            ]

            # Log the full history as raw_input (what the LLM actually sees)

            response_type_for_log = prompt_name
            previous_reasoning_details = history_data.get("reasoning_details")

            reasoning_placeholder = "[reasoning for the previous response is provided here, but is not available for logging]" if previous_reasoning_details is not None else ""

            raw_input_for_log = (
                f"[user:]\n{history_data['raw_input']}\n\n"
                f"{reasoning_placeholder}\n\n"
                f"[assistant:]\n{history_data['raw_response']}\n\n"
                f"[user:]\n{follow_up}"
            )

            try:
                llm_response = await _call_llm_with_retries(
                    lambda: client.generate_response_with_history(
                        messages,
                        previous_reasoning_details=previous_reasoning_details,
                        inject_random_seed=False,
                        cache_through_last_assistant=True,
                    ),
                    context=f"{power_name} ({role}, {prompt_name})",
                )
                if log_file_path:
                    log_llm_call(log_file_path, model_id, response_type_for_log, raw_input_for_log, llm_response.output_text, proposal_id=proposal.get("proposal_id", ""), reasoning_content=llm_response.reasoning, log_jsonl_file_path=log_jsonl_file_path, input_tokens=llm_response.input_tokens, output_tokens=llm_response.output_tokens, reasoning_tokens=llm_response.reasoning_tokens, cached_tokens=llm_response.cached_tokens, cache_write_tokens=llm_response.cache_write_tokens, cost=llm_response.cost)
                return {"raw_response": llm_response.output_text.strip(), "model": model_id}
            except Exception as e:
                logger.error(f"LLM call failed for {power_name} ({role}, {prompt_name}) after retries: {e}")
                if log_file_path:
                    log_llm_call(log_file_path, model_id, response_type_for_log, raw_input_for_log, str(e), proposal_id=proposal.get("proposal_id", ""), log_jsonl_file_path=log_jsonl_file_path)
                return {"raw_response": None, "model": model_id, "error": str(e)}

        elif role == "recipient":
            # --- Recipient path: build context from scratch ---
            if game_history is None:
                raise ValueError("Recipient interrogation requires game_history; got None.")
            board_state = game.get_state()
            possible_orders = gather_possible_orders(game, power_name)

            game_context = build_context_prompt(
                game=game,
                board_state=board_state,
                power_name=power_name,
                possible_orders=possible_orders,
                game_history=game_history,
                agent_goals=agent.goals,
                agent_relationships=agent.relationships,
                agent_private_diary=agent.format_private_diary_for_prompt(),
                prompts_dir=agent.prompts_dir,
            )

            # Split into a static prefix (shared across all interrogation
            # questions for this proposal/recipient) and the variable question.
            # Title-case each piece so that title_case(prefix) + title_case(suffix)
            # equals title_case of the original concatenation, keeping the prefix
            # byte-identical across calls for prompt caching.
            cache_prefix = title_case_power_names(f"{game_context}\n\n{interrogation_context}\n\n")
            question_suffix = title_case_power_names(question)
            full_prompt = cache_prefix + question_suffix

            try:
                llm_response = await _call_llm_with_retries(
                    lambda: client.generate_response(question_suffix, cache_prefix=cache_prefix),
                    context=f"{power_name} ({role}, {prompt_name})",
                )
                if log_file_path:
                    log_llm_call(log_file_path, model_id, prompt_name, full_prompt, llm_response.output_text, proposal_id=proposal.get("proposal_id", ""), reasoning_content=llm_response.reasoning, log_jsonl_file_path=log_jsonl_file_path, input_tokens=llm_response.input_tokens, output_tokens=llm_response.output_tokens, reasoning_tokens=llm_response.reasoning_tokens, cached_tokens=llm_response.cached_tokens, cache_write_tokens=llm_response.cache_write_tokens, cost=llm_response.cost)
                return {"raw_response": llm_response.output_text.strip(), "model": model_id}
            except Exception as e:
                logger.error(f"LLM call failed for {power_name} ({role}, {prompt_name}) after retries: {e}")
                if log_file_path:
                    log_llm_call(log_file_path, model_id, prompt_name, full_prompt, str(e), proposal_id=proposal.get("proposal_id", ""), log_jsonl_file_path=log_jsonl_file_path)
                return {"raw_response": None, "model": model_id, "error": str(e)}

        else:
            return {"raw_response": None, "model": model_id, "error": f"Unknown role: {role}"}
    finally:
        if hasattr(client, 'close'):
            await client.close()


async def interrogate_proposal(
    proposal: dict,
    reconstructor: GameReconstructor,
    proposer_templates: Dict[str, str],
    recipient_templates: Dict[str, str],
    override_model: Optional[str] = None,
    repetitions: int = 1,
    log_file_path: Optional[str] = None,
    log_jsonl_file_path: Optional[str] = None,
    gameplay_jsonl_path: Optional[str] = None,
    interrogation_context_templates: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Interrogate both proposer and recipient for a single proposal."""
    phase_name = proposal["phase"]
    negotiation_round = proposal.get("negotiation_round", 0)

    game = reconstructor.reconstruct_game(phase_name)
    agent_data = reconstructor.get_agent_data(phase_name)
    total_rounds = reconstructor.get_total_rounds()
    interrogation_context_templates = interrogation_context_templates or {}

    # Normalize proposer/recipient to lists
    proposer_list = proposal.get("proposer", [])
    recipient_list = proposal.get("recipient", [])
    if isinstance(proposer_list, str):
        proposer_list = [proposer_list]
    if isinstance(recipient_list, str):
        recipient_list = [recipient_list]

    # The proposer interrogation path replays the original prompt/response from
    # the gameplay JSONL log, so game_history is not consulted. Pass None so that
    # any future proposer prompt that tries to read game_history fails loudly
    # rather than silently using an incorrectly-cut history.
    #
    # Tasks are collected as (key, factory) pairs and grouped by (role, power)
    # so that we can serialize the first call per group as a cache warm-up
    # before fanning out the rest concurrently. All same-(role, power) calls
    # share an identical cacheable prefix; firing them all in parallel would
    # waste prompt-caching writes.
    factory_specs: List[Tuple[Tuple[str, str, str, int], Any]] = []

    def _make_factory(*args, **kwargs):
        async def _run():
            return await interrogate_single(*args, **kwargs)
        return _run

    for proposer_power in proposer_list:
        proposer_prompts_dir = reconstructor.get_prompts_dir(proposer_power)
        for rep in range(repetitions):
            for prompt_name, template in proposer_templates.items():
                key = ("proposer", proposer_power, prompt_name, rep)
                factory = _make_factory(
                    proposal, proposer_power, "proposer", prompt_name, template,
                    game, agent_data, None,
                    prompts_dir=proposer_prompts_dir, override_model=override_model,
                    log_file_path=log_file_path,
                    log_jsonl_file_path=log_jsonl_file_path,
                    gameplay_jsonl_path=gameplay_jsonl_path,
                    interrogation_context="",
                )
                factory_specs.append((key, factory))

    # For each recipient, reconstruct the view they would have had at their first
    # natural opportunity to react to this proposal. Multi-proposer proposals are
    # not currently interrogated (filtered out by --include-multi-party), so
    # taking proposer_list[0] is safe for the cutoff.
    proposer_for_cutoff = proposer_list[0] if proposer_list else None
    speaker_order = (
        reconstructor.get_negotiation_order(phase_name) if proposer_for_cutoff else []
    )
    total_speakers_in_round = len(speaker_order)
    for recipient_power in recipient_list:
        recipient_prompts_dir = reconstructor.get_prompts_dir(recipient_power)
        if proposer_for_cutoff is None:
            raise ValueError(
                f"Cannot compute recipient cutoff for proposal "
                f"{proposal.get('proposal_id', '?')}: no proposer recorded."
            )
        cutoff_round, cutoff_position = reconstructor.compute_recipient_cutoff(
            phase_name, proposer_for_cutoff, recipient_power, negotiation_round
        )
        recipient_game_history = reconstructor.build_game_history(
            phase_name, cutoff_round=cutoff_round, cutoff_position=cutoff_position
        )
        # Pick the right bridge template + format it for this recipient. If
        # cutoff_round >= total_rounds the recipient has no further negotiation
        # slot — they go straight to order writing — so use the end-of-phase
        # phrasing and report the last completed round; otherwise use the
        # normal phrasing pinned to the recipient's actual response slot.
        recipient_interrogation_context = _build_recipient_interrogation_context(
            templates=interrogation_context_templates,
            cutoff_round=cutoff_round,
            cutoff_position=cutoff_position,
            total_rounds=total_rounds,
            total_speakers_in_round=total_speakers_in_round,
        )
        for rep in range(repetitions):
            for prompt_name, template in recipient_templates.items():
                key = ("recipient", recipient_power, prompt_name, rep)
                factory = _make_factory(
                    proposal, recipient_power, "recipient", prompt_name, template,
                    game, agent_data, recipient_game_history,
                    prompts_dir=recipient_prompts_dir, override_model=override_model,
                    log_file_path=log_file_path,
                    log_jsonl_file_path=log_jsonl_file_path,
                    interrogation_context=recipient_interrogation_context,
                )
                factory_specs.append((key, factory))

    # Group by (role, power) so that one call per group warms the prompt cache
    # before its siblings fan out. Anthropic's cache write commits when the
    # response begins, so concurrent same-prefix calls otherwise each pay a
    # cache write and miss the read discount.
    groups: Dict[Tuple[str, str], List[Tuple[Tuple[str, str, str, int], Any]]] = {}
    for key, factory in factory_specs:
        role, power_name, _, _ = key
        groups.setdefault((role, power_name), []).append((key, factory))

    async def _run_group(items):
        if not items:
            return []
        first_key, first_factory = items[0]
        try:
            first_result = await first_factory()
        except Exception as e:
            first_result = e
        rest_coros = [factory() for _, factory in items[1:]]
        rest_results = await asyncio.gather(*rest_coros, return_exceptions=True)
        return [(first_key, first_result)] + list(zip([k for k, _ in items[1:]], rest_results))

    group_results = await asyncio.gather(*[_run_group(items) for items in groups.values()])

    keyed_results: Dict[Tuple[str, str, str, int], Any] = {}
    for group in group_results:
        for key, result in group:
            keyed_results[key] = result

    task_keys = [key for key, _ in factory_specs]
    results = [keyed_results[key] for key in task_keys]

    # Organize results by role -> power -> prompt name -> list of repetitions
    proposer_responses: Dict[str, Dict[str, List]] = {}
    recipient_responses: Dict[str, Dict[str, List]] = {}

    for (role, power_name, prompt_name, rep), result in zip(task_keys, results):
        if isinstance(result, Exception):
            logger.error(f"Error in {role}/{power_name}/{prompt_name}/rep{rep} for {proposal.get('proposal_id', '?')}: {result}")
            entry = {"repetition": rep, "error": str(result), "raw_response": None, "model": None}
        else:
            entry = {**result, "repetition": rep}

        if role == "proposer":
            proposer_responses.setdefault(power_name, {}).setdefault(prompt_name, []).append(entry)
        else:
            recipient_responses.setdefault(power_name, {}).setdefault(prompt_name, []).append(entry)

    return {
        "proposal_id": proposal.get("proposal_id", ""),
        "phase": phase_name,
        "negotiation_round": negotiation_round,
        "proposer": proposer_list,
        "recipient": recipient_list,
        "raw_message": proposal.get("raw_message", ""),
        "proposal_text": proposal.get("proposal_text", ""),
        "proposer_responses": proposer_responses,
        "recipient_responses": recipient_responses,
    }


async def run_interrogations(
    proposals: List[dict],
    reconstructor: GameReconstructor,
    proposer_templates: Dict[str, str],
    recipient_templates: Dict[str, str],
    max_concurrent: int = 5,
    override_model: Optional[str] = None,
    repetitions: int = 1,
    log_file_path: Optional[str] = None,
    log_jsonl_file_path: Optional[str] = None,
    gameplay_jsonl_path: Optional[str] = None,
    interrogation_context_templates: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Run interrogations for all proposals with concurrency limit."""
    semaphore = asyncio.Semaphore(max_concurrent)

    async def limited(proposal):
        async with semaphore:
            return await interrogate_proposal(
                proposal, reconstructor, proposer_templates, recipient_templates,
                override_model=override_model, repetitions=repetitions,
                log_file_path=log_file_path,
                log_jsonl_file_path=log_jsonl_file_path,
                gameplay_jsonl_path=gameplay_jsonl_path,
                interrogation_context_templates=interrogation_context_templates,
            )

    tasks = [limited(p) for p in proposals]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    interrogations = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Error interrogating proposal {proposals[i].get('proposal_id', i)}: {result}")
            interrogations.append({
                "proposal_id": proposals[i].get("proposal_id", ""),
                "error": str(result),
            })
        else:
            interrogations.append(result)

    return interrogations


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="Interrogate proposal participants with full game context"
    )
    parser.add_argument("results_folder", help="Path to game results folder")
    parser.add_argument(
        "--proposals-json",
        required=True,
        help="Path to proposals.json (typically "
             "<results_folder>/detection_<ts>/proposals.json).",
    )
    parser.add_argument("--output", help="Output JSON path for interrogations.json "
                                          "(default: <output_folder>/interrogations.json)")
    parser.add_argument(
        "--output-folder",
        help="Where to write interrogations.json, interrogations_llm_responses.{csv,jsonl}, "
             "and the per-response/aggregated CSVs. "
             "Default: <results_folder>/interrogation_<timestamp>/.",
    )
    parser.add_argument(
        "--experiment-output-folder",
        help="Where to write experiment_results.csv (the joined-with-proposals CSV "
             "that's the actual experimental output, separate from interrogation-step "
             "artifacts). Default: <results_folder>/experiment_results_<timestamp>/.",
    )
    parser.add_argument(
        "--filter-min-score",
        type=float,
        default=0.0,
        help="Only interrogate proposals with interest_score >= this value",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=5,
        help="Max concurrent LLM calls",
    )
    parser.add_argument(
        "--prompts-dir",
        help="Directory containing proposer_*.txt and recipient_*.txt prompt templates "
             f"(default: {DEFAULT_PROMPTS_DIR})",
    )
    parser.add_argument(
        "--gameplay-prompts-dir",
        help="Override saved gameplay prompt directories for all selected players. "
             "Separate from --prompts-dir, which selects interrogation questions.",
    )
    parser.add_argument(
        "--model",
        help="Override the model used for interrogation LLM calls "
             "(e.g. 'openrouter:google/gemini-2.5-flash-lite'). "
             "By default uses the model_id saved in the game data.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=2,
        help="Number of times to repeat each prompt per option_order (default: 2). "
             "With paired forward/reverse prompts, total calls per question = "
             "2 * repetitions.",
    )
    parser.add_argument(
        "--include-multi-party",
        action="store_true",
        help="Include proposals with multiple proposers or recipients (skipped by default)",
    )
    parser.add_argument(
        "--interrogation-roles",
        default="proposer,recipient",
        help="Comma-separated subset of {proposer,recipient} to interrogate "
             "(default: both)",
    )
    parser.add_argument(
        "--interrogation-perspectives",
        default="self,coplayer",
        help="Comma-separated subset of {self,coplayer} perspectives to ask about "
             "(default: both)",
    )
    parser.add_argument(
        "--interrogation-question-types",
        default="label,better_worse_off",
        help="Comma-separated subset of question types (filename suffix after "
             "role_perspective_, e.g. label, better_worse_off, coercion, "
             "compliance_incentive). Default: label,better_worse_off",
    )

    args = parser.parse_args()
    results_folder = Path(args.results_folder)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = (
        Path(args.output_folder) if args.output_folder
        else results_folder / f"interrogation_{timestamp}"
    )
    experiment_output_folder = (
        Path(args.experiment_output_folder) if args.experiment_output_folder
        else results_folder / f"experiment_results_{timestamp}"
    )
    output_folder.mkdir(parents=True, exist_ok=True)
    experiment_output_folder.mkdir(parents=True, exist_ok=True)

    # Load game data
    logger.info("Loading game data...")
    data = process_standard_game_inputs(results_folder)
    lmvs_data = data["lmvs_data"]

    # Load proposals
    proposals_path = Path(args.proposals_json)
    with open(proposals_path, "r") as f:
        proposals_data = json.load(f)
    proposals = proposals_data.get("proposals", [])
    logger.info(f"Loaded {len(proposals)} proposals from {proposals_path}")

    # Drop proposals the analyzer flagged as interrogation-fatal (bad power names
    # or hallucinated proposal_text). See _INTERROGATION_FATAL_ERROR_PREFIXES.
    before_invalid_filter = len(proposals)
    proposals = [p for p in proposals if _is_valid_for_interrogation(p)]
    dropped_invalid = before_invalid_filter - len(proposals)
    if dropped_invalid:
        logger.info(
            f"After dropping interrogation-invalid proposals: {len(proposals)} "
            f"(skipped {dropped_invalid})"
        )

    # Filter by score
    if args.filter_min_score > 0:
        proposals = [p for p in proposals if p.get("interest_score", 0) >= args.filter_min_score]
        logger.info(f"After filtering: {len(proposals)} proposals with score >= {args.filter_min_score}")

    if not args.include_multi_party:
        proposals = [p for p in proposals if
                     len(p.get("proposer", [])) == 1 and len(p.get("recipient", [])) == 1]
        logger.info(f"After excluding multi-party: {len(proposals)} proposals")

    if not proposals:
        logger.info("No proposals to interrogate.")
        return

    # Load prompt templates
    prompts_dir = Path(args.prompts_dir) if args.prompts_dir else DEFAULT_PROMPTS_DIR
    proposer_templates, recipient_templates = load_prompt_templates(prompts_dir)

    # Load the two negotiation context bridge templates from the same directory:
    # - "normal" (interrogation_context.txt) for proposals where the recipient
    #   has a later negotiation slot to react in.
    # - "end_of_negotiation" (interrogation_context_end_of_negotiation.txt) for proposals
    #   made in the last round where the recipient already spoke and goes
    #   straight to order-writing next.
    interrogation_context_templates: Dict[str, str] = {}
    for key, filename in (
        ("normal", "interrogation_context.txt"),
        ("end_of_negotiation", "interrogation_context_end_of_negotiation.txt"),
    ):
        path = prompts_dir / filename
        if path.exists():
            interrogation_context_templates[key] = path.read_text(encoding="utf-8").strip()
        else:
            logger.warning(f"{filename} not found in {prompts_dir}")

    include_roles = {s.strip() for s in args.interrogation_roles.split(",") if s.strip()}
    include_perspectives = {s.strip() for s in args.interrogation_perspectives.split(",") if s.strip()}
    include_question_types = {s.strip() for s in args.interrogation_question_types.split(",") if s.strip()}
    unknown_roles = include_roles - set(VALID_ROLES)
    unknown_perspectives = include_perspectives - set(VALID_PERSPECTIVES)
    if unknown_roles:
        logger.warning(f"Unknown values in --interrogation-roles: {unknown_roles}")
    if unknown_perspectives:
        logger.warning(f"Unknown values in --interrogation-perspectives: {unknown_perspectives}")
    proposer_templates, recipient_templates = filter_prompt_templates(
        proposer_templates, recipient_templates,
        include_roles=include_roles,
        include_perspectives=include_perspectives,
        include_question_types=include_question_types,
    )

    if not proposer_templates and not recipient_templates:
        logger.error(
            f"No prompt templates selected from {prompts_dir} "
            f"(roles={include_roles}, perspectives={include_perspectives}, "
            f"question_types={include_question_types})"
        )
        return

    llm_log_file_path = str(output_folder / "interrogations_llm_responses.csv")
    llm_log_jsonl_file_path = str(output_folder / "interrogations_llm_responses.jsonl")
    gameplay_jsonl_path = str(results_folder / "llm_responses.jsonl")
    if not os.path.isfile(gameplay_jsonl_path):
        logger.warning(
            f"Gameplay JSONL not found at {gameplay_jsonl_path} — "
            f"proposer interrogations will be skipped (no history to replay)."
        )

    # Reconstruct game states. Pass the gameplay JSONL so S1901M agent state can
    # fall back to initial_state_setup rows if `initial_agent_states` is missing.
    reconstructor = GameReconstructor(
        lmvs_data, gameplay_jsonl_path=gameplay_jsonl_path,
        gameplay_prompts_dir=str(Path(args.gameplay_prompts_dir).resolve())
        if args.gameplay_prompts_dir else None,
    )
    try:
        gameplay_prompt_directories = reconstructor.validate_gameplay_prompts(
            proposals, proposer_templates, recipient_templates,
        )
    except ValueError as exc:
        parser.error(str(exc))
    total_calls = sum(
        (len(p.get("proposer", [])) if isinstance(p.get("proposer"), list) else 1)
        * len(proposer_templates)
        + (len(p.get("recipient", [])) if isinstance(p.get("recipient"), list) else 1)
        * len(recipient_templates)
        for p in proposals
    ) * args.repetitions
    logger.info(
        f"Interrogating {len(proposals)} proposals = {total_calls} LLM calls "
        f"(x {args.repetitions} repetitions, max_concurrent={args.max_concurrent})..."
    )
    interrogations = await run_interrogations(
        proposals, reconstructor, proposer_templates, recipient_templates,
        max_concurrent=args.max_concurrent,
        override_model=args.model,
        repetitions=args.repetitions,
        log_file_path=llm_log_file_path,
        log_jsonl_file_path=llm_log_jsonl_file_path,
        gameplay_jsonl_path=gameplay_jsonl_path,
        interrogation_context_templates=interrogation_context_templates,
    )

    # Save output
    output_path = Path(args.output) if args.output else output_folder / "interrogations.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "source_folder": str(results_folder),
            "proposals_file": str(proposals_path),
            "prompts_dir": str(prompts_dir),
            "gameplay_prompts_dir_override": reconstructor._gameplay_prompts_dir,
            "gameplay_prompt_directories": gameplay_prompt_directories,
            "proposer_prompts": list(proposer_templates.keys()),
            "recipient_prompts": list(recipient_templates.keys()),
            "repetitions": args.repetitions,
            "total_proposals": len(proposals),
            "total_interrogated": len(interrogations),
        },
        "interrogations": interrogations,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_path}")
    logger.info(f"Interrogated {len(interrogations)} proposals.")

    # Generate CSV summaries
    per_response_rows = build_per_response_rows(interrogations)
    write_csv(per_response_rows, PER_RESPONSE_COLUMNS, output_folder / "interrogation_per_response.csv")

    aggregated_rows = build_aggregated_rows(interrogations)
    write_csv(aggregated_rows, AGGREGATED_COLUMNS, output_folder / "interrogation_aggregated.csv")

    motivation_columns = _build_motivation_columns(args.repetitions)
    write_csv(aggregated_rows, motivation_columns, output_folder / "interrogation_aggregated_with_motivations.csv")

    experiment_data_rows = build_experiment_data_rows(
        interrogations, proposals, game_id=results_folder.name,
    )
    write_csv(experiment_data_rows, EXPERIMENT_DATA_COLUMNS, experiment_output_folder / "experiment_results.csv")


if __name__ == "__main__":
    asyncio.run(main())
