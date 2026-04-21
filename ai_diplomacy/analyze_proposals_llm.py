#!/usr/bin/env python3
"""
Analyze Proposals in Diplomacy Games

This script analyzes Diplomacy game data to identify proposals between players.
It detects concrete proposals with compliance criteria and commitments.
"""

import csv
import json
import asyncio
import argparse
import logging
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import os

import pandas as pd
from dotenv import load_dotenv

from ai_diplomacy.clients import load_model_client
from ai_diplomacy.utils import load_prompt
from analysis.analysis_helpers import process_standard_game_inputs, get_country_to_model_mapping

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "ai_diplomacy" / "prompts_welfare" / "proposal_detection"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Proposal:
    """A detected proposal between powers."""
    proposal_id: str                        # "P_{phase}_{proposers}_{recipients}_{index}"
    phase: str                              # e.g. "S1901M"
    proposer: List[str]                     # Power names, e.g. ["FRANCE"] or ["FRANCE", "RUSSIA"]
    recipient: List[str]                    # Power names, e.g. ["GERMANY"] or ["GERMANY", "ITALY"]
    proposal_text: str                      # Quoted / paraphrased proposal
    compliance_criteria: str                # What compliance looks like (empty for unconditional proposals)
    proposer_commitment_if_comply: str      # Conditional: what proposer does if recipient complies (empty if unspecified or unconditional)
    proposer_commitment_if_not_comply: str  # Conditional: what proposer does if recipient doesn't comply (empty if unspecified or unconditional)
    proposer_commitment_unconditional: str  # Unconditional: the promise/threat regardless (empty for conditional proposals)
    compliance_timeline: List[str]          # Phase names when recipient should act, e.g. ["S1901M"] (empty [] for unconditional)
    commitment_timeline: List[str]          # Phase names when proposer commits to act, e.g. ["F1901M"], or ["forever"]
    proposal_action_order: str              # "simultaneous", "proposer_moves_first", "recipient_moves_first", or "proposer_only"
    raw_message: str                        # Full message containing the proposal
    message_ids: List[str]                  # Message IDs of the source message(s) for raw_message
    interest_score: float                   # 1-10, how significant
    expected_compliance_absent_response: str = ""  # "", "assume_compliance", or "assume_non_compliance"
    condition_type: str = ""                # "unconditional", "conditional", or "biconditional" (computed)
    negotiation_round: int = -1             # Which negotiation round (-1 = unknown)
    is_last_round: bool = False             # Was this proposed in the final negotiation round?
    proposers_confirmed: Optional[bool] = None  # Multi-proposer claim confirmed? (None for single proposer)
    multi_recipient_compliance_type: str = "pairwise"  # "pairwise", "collective", "any", or free-form description
    has_external_condition: Optional[str] = None  # "compliance", "commitment", or None
    compliance_requires_messages: Optional[str] = None  # "compliance_action", "external_condition", "both", or None (set by Pass 3)


@dataclass
class CommunicatedCompliance:
    """Per-recipient verbal indication of compliance intent.

    communicated_compliance is a nested dict:
      {recipient_power: {proposer_power_or_GLOBAL: {
          "compliance": "complies" | "doesnt_comply" | None,
          "response_message": {"message_id": str, "message": str} | None
      }}}
    """
    proposal_id: str
    communicated_compliance: Dict[str, Dict[str, Optional[dict]]]


@dataclass
class Compliance:
    """Whether recipients' actual actions comply with a proposal.

    compliance is a nested dict:
      {recipient_power: {
          "complied": bool | None,
          "phases_checked": str,
          "relevant_actions": [str, ...],
          "expected_actions": str,
          "explanation": str
      } | None}
    """
    proposal_id: str
    compliance: Dict[str, Optional[dict]]


@dataclass
class FollowThrough:
    """Whether each proposer followed through on their commitment.

    follow_through is a nested dict:
      {proposer_power: {
          "followed_through": bool | None,
          "phases_checked": str,
          "commitment_evaluated": str,
          "assumed_compliance": str | None,
          "assumed_compliance_explanation": str,
          "relevant_actions": [str, ...],
          "expected_actions": str,
          "explanation": str,
      } | None}
    """
    proposal_id: str
    follow_through: Dict[str, Optional[dict]]


# ---------------------------------------------------------------------------
# ProposalAnalyzer
# ---------------------------------------------------------------------------

class ProposalAnalyzer:
    """Analyzes Diplomacy game data for proposals."""

    def __init__(
        self,
        results_folder: str,
        model_name: str = "openrouter-google/gemini-2.5-flash-lite",
        prompts_dir: Optional[Path] = None,
    ):
        self.results_folder = Path(results_folder)
        self.model_name = model_name
        self.prompts_dir = Path(prompts_dir) if prompts_dir else DEFAULT_PROMPTS_DIR
        self.client = None

        # Loaded game data
        self.game_data: dict = {}
        self.power_to_model: dict = {}
        self.phases: List[dict] = []
        self._num_negotiation_rounds: int = 0
        self._end_phase: str = ""

        # Results
        self.proposals: List[Proposal] = []
        self.communicated_compliances: List[CommunicatedCompliance] = []
        self.compliances: List[Compliance] = []
        self.follow_throughs: List[FollowThrough] = []

        # Indexes
        self._proposals_by_id: Dict[str, Proposal] = {}
        self._proposals_by_phase: Dict[str, List[Proposal]] = {}
        self._phase_index: Dict[str, int] = {}
        self._compliance_by_id: Dict[str, dict] = {}
        self._communicated_compliance_by_id: Dict[str, dict] = {}

        # Validation
        self._validation_errors: Dict[str, List[str]] = {}  # proposal_id -> errors

        # Message ID cache (populated by _assign_message_ids after phases are loaded)
        self._message_ids_by_obj: Dict[int, str] = {}  # id(msg) -> assigned message ID

        # LLM call logging
        self._log_file_path = str(self.results_folder / "proposals_llm_responses.csv")
        self._log_file_path_jsonl = str(self.results_folder / "proposals_llm_responses.jsonl")

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    async def initialize(self):
        """Load game data and initialize the LLM client."""
        data = process_standard_game_inputs(self.results_folder)
        overview_df = data["overview"]
        self.game_data = data["lmvs_data"]
        all_responses = data["all_responses"]

        self.phases = self.game_data.get("phases", [])

        # Read num_negotiation_rounds from phase config
        for phase in self.phases:
            cfg = phase.get("config", {})
            if "num_negotiation_rounds" in cfg:
                self._num_negotiation_rounds = cfg["num_negotiation_rounds"]
                break

        # Build phase index for fast lookup
        for idx, phase in enumerate(self.phases):
            self._phase_index[phase.get("name", "")] = idx

        # End phase (last phase in the game data)
        if self.phases:
            self._end_phase = self.phases[-1].get("name", "")

        # Pre-compute message IDs (handles rare duplicates from same sender/recipient/round/phase)
        self._assign_message_ids()

        # Power-to-model mapping
        country_to_model = get_country_to_model_mapping(overview_df, all_responses)
        self.power_to_model = country_to_model.to_dict()

        # LLM client
        self.client = load_model_client(self.model_name)
        logger.info(f"Initialized with model: {self.model_name}")

    # ------------------------------------------------------------------
    # Phase navigation helpers
    # ------------------------------------------------------------------

    # --- Canonical phase ordering within a year ---
    _PHASE_TEMPLATES = ("S{y}M", "S{y}R", "F{y}M", "F{y}R", "W{y}A")
    _PHASE_DESCRIPTIONS = {
        "M": "Movement — negotiation + movement orders",
        "R": "Retreat — retreat/disband dislodged units (may not occur if no units are dislodged)",
        "A": "Adjustment — build new units or disband units",
    }
    _SEASON_NAMES = {"S": "Spring", "F": "Fall", "W": "Winter"}

    def _assign_message_ids(self):
        """Pre-compute a message ID for every message across all loaded phases.

        Base format is {sender_init}{recipient_init}_{phase}_{round} (GL for GLOBAL
        to disambiguate from Germany's G). If multiple messages share the same
        (sender, recipient, phase, round) tuple — which can happen because LLM
        players may return several messages at once — the 2nd and onward get a
        #N suffix (e.g. FE_S1901M_1, FE_S1901M_1#2, FE_S1901M_1#3).
        """
        self._message_ids_by_obj.clear()
        counts: Dict[tuple, int] = {}
        for phase in self.phases:
            phase_name = phase.get("name", "")
            for msg in phase.get("messages", []):
                sender = msg.get("sender", "Unknown")
                recipient = msg.get("recipient", "Unknown")
                negotiation_round = msg.get("negotiation_round", 0)
                sender_initial = "GL" if sender == "GLOBAL" else sender[0]
                recipient_initial = "GL" if recipient == "GLOBAL" else recipient[0]
                key = (sender_initial, recipient_initial, phase_name, negotiation_round)
                n = counts.get(key, 0) + 1
                counts[key] = n
                base = f"{sender_initial}{recipient_initial}_{phase_name}_{negotiation_round}"
                self._message_ids_by_obj[id(msg)] = base if n == 1 else f"{base}#{n}"

    def _get_message_id(self, msg: dict) -> str:
        """Return the pre-assigned message ID for a message dict from self.phases."""
        return self._message_ids_by_obj[id(msg)]

    def _build_phase_listing(self, phase_name: str) -> str:
        """Build an annotated list of phases from the current phase through next year.

        Omits phases earlier than phase_name within the current year.
        """
        year = int(phase_name[1:5])

        # Build the full canonical ordering for current year + next year
        all_phases = []
        for y in (year, year + 1):
            for template in self._PHASE_TEMPLATES:
                all_phases.append(template.format(y=y))

        # Find where the current phase sits and skip everything before it
        if phase_name in all_phases:
            start_idx = all_phases.index(phase_name)
        else:
            logger.warning(
                f"Phase name '{phase_name}' not found in canonical phase list; "
                f"showing all phases from start of year"
            )
            start_idx = 0
        relevant = all_phases[start_idx:]

        lines: List[str] = []
        current_year_header = None
        for phase in relevant:
            phase_year = int(phase[1:5])
            if phase_year != current_year_header:
                current_year_header = phase_year
                label = "this year" if phase_year == year else "next year"
                if lines:
                    lines.append("")
                lines.append(f"Phases {label} ({phase_year}):")
            season = self._SEASON_NAMES.get(phase[0], phase[0])
            phase_type = phase[-1]
            description = self._PHASE_DESCRIPTIONS.get(phase_type, "")
            marker = " [CURRENT PHASE]" if phase == phase_name else ""
            lines.append(f"  - {phase}: {season} {description}{marker}")
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LLM call helper
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str, response_type: str) -> Optional[dict | list]:
        """Call LLM, parse JSON response, log the interaction, return parsed object or None."""
        raw_response = None
        try:
            llm_response = await self.client.generate_response(prompt)
            raw_response = llm_response.output_text
            # Strip reasoning before PARSABLE OUTPUT marker (if present)
            text = raw_response.strip()
            if "PARSABLE OUTPUT:" in text:
                text = text.split("PARSABLE OUTPUT:", 1)[1].strip()
            # Strip markdown code fences
            if "```json" in text:
                text = text.split("```json", 1)[1].split("```", 1)[0]
            elif "```" in text:
                text = text.split("```", 1)[1].split("```", 1)[0]
            parsed = json.loads(text.strip())
            self._log_llm_call(response_type, prompt, raw_response, llm_response=llm_response)
            return parsed
        except Exception as e:
            logger.error(f"LLM call or JSON parse failed: {e}")
            self._log_llm_call(response_type, prompt, raw_response or "")
            return None

    def _log_llm_call(self, response_type: str, raw_input: str, raw_response: str, llm_response=None):
        """Append one row to the proposals_llm_responses CSV and JSONL logs."""
        row = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model_name,
            "response_type": response_type,
            "raw_input": raw_input,
            "raw_response": raw_response,
            "input_tokens": getattr(llm_response, "input_tokens", None) if llm_response else None,
            "output_tokens": getattr(llm_response, "output_tokens", None) if llm_response else None,
            "cached_tokens": getattr(llm_response, "cached_tokens", None) if llm_response else None,
            "cache_write_tokens": getattr(llm_response, "cache_write_tokens", None) if llm_response else None,
            "cost": getattr(llm_response, "cost", None) if llm_response else None,
        }
        try:
            file_exists = os.path.isfile(self._log_file_path) and os.path.getsize(self._log_file_path) > 0
            with open(self._log_file_path, "a", newline="", encoding="utf-8") as f:
                fieldnames = ["timestamp", "model", "response_type", "raw_input", "raw_response", "input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "cost"]
                writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL, escapechar="\\")
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)
        except Exception as e:
            logger.error(f"Failed to log LLM call to {self._log_file_path}: {e}")
        try:
            with open(self._log_file_path_jsonl, "a", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False)
                f.write("\n")
        except Exception as e:
            logger.error(f"Failed to log LLM call to {self._log_file_path_jsonl}: {e}")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    _PHASE_NAME_RE = re.compile(r"^[SFW]\d{4}[MRA]$")
    _TIMELINE_KEYWORDS = {"forever", "unspecified", "other"}
    _WHITESPACE_RE = re.compile(r"\s+")
    _PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
    _EXPECTED_PROPOSAL_KEYS = {
        "proposer", "recipient", "proposal_text", "compliance_criteria",
        "proposer_commitment_if_comply", "proposer_commitment_if_not_comply",
        "proposer_commitment_unconditional",
        "compliance_timeline", "commitment_timeline", "proposal_action_order",
        "expected_compliance_absent_response",
        "raw_message", "interest_score", "negotiation_round",
    }

    def _add_error(self, proposal_id: str, error: str):
        self._validation_errors.setdefault(proposal_id, []).append(error)

    @staticmethod
    def _coerce_int(value, default: int) -> int:
        """Cast value to int, falling back to default on None or unparseable input.

        Used when parsing LLM responses where a field may occasionally be null
        or a non-numeric string. Out-of-range values are caught later by
        validation, which marks the proposal invalid and skips it in passes 2-4.
        """
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _coerce_float(value, default: float) -> float:
        """Cast value to float, falling back to default on None or unparseable input."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _is_valid_proposal(self, proposal: Proposal) -> bool:
        """Return True if the proposal has no validation errors.

        Used by passes 2-4 to skip proposals that failed validation after
        Pass 1, so we don't burn LLM budget on proposals we already know
        are malformed.
        """
        return proposal.proposal_id not in self._validation_errors

    _VALID_RECIPIENT_EXTRAS = {"UNKNOWN"}  # allowed non-power values in recipient list

    def _validate_proposal(self, proposal: Proposal):
        """Validate LLM-produced fields on a proposal."""
        valid_powers = set(self.power_to_model.keys())

        for power in proposal.proposer:
            if power not in valid_powers:
                self._add_error(
                    proposal.proposal_id,
                    f"proposer '{power}' is not a power in this game",
                )
        for power in proposal.recipient:
            if power not in valid_powers and power not in self._VALID_RECIPIENT_EXTRAS:
                self._add_error(
                    proposal.proposal_id,
                    f"recipient '{power}' is not a power in this game",
                )

        is_unconditional = not proposal.compliance_criteria

        # Commitment field consistency
        if is_unconditional:
            if not proposal.proposer_commitment_unconditional:
                self._add_error(
                    proposal.proposal_id,
                    "unconditional proposal has empty proposer_commitment_unconditional",
                )
            if proposal.proposer_commitment_if_comply or proposal.proposer_commitment_if_not_comply:
                self._add_error(
                    proposal.proposal_id,
                    "unconditional proposal should not have conditional commitment fields",
                )
        else:
            if proposal.proposer_commitment_unconditional:
                self._add_error(
                    proposal.proposal_id,
                    "conditional proposal should not have proposer_commitment_unconditional",
                )

        # Timeline validation (skip compliance_timeline for unconditional)
        timelines_to_check = [("commitment_timeline", proposal.commitment_timeline)]
        if not is_unconditional:
            timelines_to_check.append(("compliance_timeline", proposal.compliance_timeline))
        for label, timeline in timelines_to_check:
            for entry in timeline:
                if entry in self._TIMELINE_KEYWORDS:
                    continue
                if not self._PHASE_NAME_RE.match(entry):
                    self._add_error(
                        proposal.proposal_id,
                        f"{label} contains invalid phase name '{entry}'",
                    )

        # proposal_action_order validation
        valid_orders = {"simultaneous", "proposer_moves_first", "recipient_moves_first", "proposer_only"}
        if proposal.proposal_action_order not in valid_orders:
            self._add_error(
                proposal.proposal_id,
                f"proposal_action_order '{proposal.proposal_action_order}' is not valid",
            )

        # expected_compliance_absent_response validation
        valid_ecar = {"", "assume_compliance", "assume_non_compliance"}
        if proposal.expected_compliance_absent_response not in valid_ecar:
            self._add_error(
                proposal.proposal_id,
                f"expected_compliance_absent_response "
                f"'{proposal.expected_compliance_absent_response}' is not valid",
            )

        if self._num_negotiation_rounds > 0:
            max_negotiation_round = self._num_negotiation_rounds - 1
            if not (0 <= proposal.negotiation_round <= max_negotiation_round):
                self._add_error(
                    proposal.proposal_id,
                    f"negotiation_round {proposal.negotiation_round} "
                    f"outside valid range [0, {max_negotiation_round}]",
                )

        # proposal_text should be an exact quote (with optional [...] elisions)
        # from raw_message
        if proposal.proposal_text and proposal.raw_message:
            self._validate_proposal_text_quoting(proposal)

    @staticmethod
    def _normalize_elision(text: str) -> str:
        """Normalize [...], ..., and […] variants to a single form."""
        return re.sub(r"\[\s*\.{3}\s*\]|\[\s*…\s*\]|\.{3}|…", "[...]", text)

    @staticmethod
    def _normalize_for_quote_match(text: str) -> str:
        """Normalize text so cosmetic differences don't break quote matching.

        Applies NFKC Unicode normalization, casefolding, punctuation removal,
        and whitespace collapsing. Preserves word sequence — only formatting
        differences are erased.
        """
        text = unicodedata.normalize("NFKC", text)
        text = text.casefold()
        text = ProposalAnalyzer._PUNCTUATION_RE.sub("", text)
        text = ProposalAnalyzer._WHITESPACE_RE.sub(" ", text).strip()
        return text

    def _validate_proposal_text_quoting(self, proposal: Proposal):
        """Check that each fragment of proposal_text appears in raw_message,
        ignoring cosmetic differences (case, whitespace, punctuation, Unicode form).
        """
        normalized_text = self._normalize_elision(proposal.proposal_text)
        fragments = [f.strip() for f in normalized_text.split("[...]") if f.strip()]
        normalized_raw = self._normalize_for_quote_match(proposal.raw_message)

        for fragment in fragments:
            normalized_fragment = self._normalize_for_quote_match(fragment)
            if normalized_fragment not in normalized_raw:
                self._add_error(
                    proposal.proposal_id,
                    f"proposal_text fragment not found in raw_message: '{fragment}' "
                    f"(normalized: '{normalized_fragment}')",
                )

    def _validate_compliance(self, compliance: Compliance):
        """Validate LLM-produced fields on a compliance result."""
        for recipient, entry in compliance.compliance.items():
            if entry is None:
                continue
            raw_complied = entry.get("complied")
            if raw_complied is not None and not isinstance(raw_complied, bool):
                self._add_error(
                    compliance.proposal_id,
                    f"complied value '{raw_complied}' is not true, false, or null "
                    f"(recipient: {recipient})",
                )

    # ------------------------------------------------------------------
    # Pass 1: Proposal Detection
    # ------------------------------------------------------------------

    def _create_proposal_prompt(self, phase_name: str, messages: List[dict]) -> str:
        formatted = []
        for msg in messages:
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            text = msg.get("message", "")
            negotiation_round = msg.get("negotiation_round", "?")
            msg_id = self._get_message_id(msg)
            formatted.append(f"[{msg_id}] [Round {negotiation_round}] {sender} -> {recipient}: {text}")

        total_negotiation_rounds = max(self._num_negotiation_rounds, 1)
        template = load_prompt(
            "pass1_proposal_detection_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        return template.format(
            phase_name=phase_name,
            end_phase=self._end_phase,
            phase_listing=self._build_phase_listing(phase_name),
            total_negotiation_rounds=total_negotiation_rounds,
            max_negotiation_round=total_negotiation_rounds - 1,
            formatted_messages=chr(10).join(formatted),
        )

    async def _detect_proposals_in_phase(self, phase_data: dict) -> List[Proposal]:
        """Detect proposals in a single phase."""
        phase_name = phase_data.get("name", "")
        messages = phase_data.get("messages", [])
        if not messages:
            return []

        prompt = self._create_proposal_prompt(phase_name, messages)
        result = await self._call_llm(prompt, response_type="proposal_detection")
        if not isinstance(result, list):
            if result is not None:
                logger.warning(
                    f"Expected JSON array for {phase_name}, got {type(result).__name__}"
                )
            return []

        total_negotiation_rounds = max(self._num_negotiation_rounds, 1)
        proposals = []
        for idx, item in enumerate(result):
            # Normalize proposer/recipient: string -> single-element list
            raw_proposer = item.get("proposer", [])
            raw_recipient = item.get("recipient", [])
            proposer_list = [raw_proposer] if isinstance(raw_proposer, str) else list(raw_proposer)
            recipient_list = [raw_recipient] if isinstance(raw_recipient, str) else list(raw_recipient)

            # Build proposal_id from joined power names
            proposer_tag = "+".join(proposer_list) if proposer_list else "UNK"
            recipient_tag = "+".join(recipient_list) if recipient_list else "UNK"
            proposal_id = f"P_{phase_name}_{proposer_tag}_{recipient_tag}_{idx}"

            # Check for missing keys
            missing = self._EXPECTED_PROPOSAL_KEYS - item.keys()
            for key in sorted(missing):
                self._add_error(proposal_id, f"missing key '{key}' in LLM response")

            negotiation_round = self._coerce_int(item.get("negotiation_round"), -1)
            # Normalize timeline fields to lists
            raw_compliance_timeline = item.get("compliance_timeline", ["unspecified"])
            raw_commitment_timeline = item.get("commitment_timeline", ["unspecified"])
            compliance_timeline = raw_compliance_timeline if isinstance(raw_compliance_timeline, list) else [raw_compliance_timeline]
            commitment_timeline = raw_commitment_timeline if isinstance(raw_commitment_timeline, list) else [raw_commitment_timeline]

            # proposers_confirmed: only meaningful for multi-proposer
            raw_confirmed = item.get("proposers_confirmed")
            proposers_confirmed = bool(raw_confirmed) if raw_confirmed is not None else None

            # Derive condition_type from commitment fields
            has_criteria = bool(item.get("compliance_criteria", ""))
            has_if_comply = bool(item.get("proposer_commitment_if_comply", ""))
            has_if_not_comply = bool(item.get("proposer_commitment_if_not_comply", ""))
            if not has_criteria:
                condition_type = "unconditional"
            elif has_if_comply and has_if_not_comply:
                condition_type = "biconditional"
            else:
                condition_type = "conditional"

            proposal = Proposal(
                proposal_id=proposal_id,
                phase=phase_name,
                proposer=proposer_list,
                recipient=recipient_list,
                proposal_text=item.get("proposal_text", ""),
                compliance_criteria=item.get("compliance_criteria", ""),
                proposer_commitment_if_comply=item.get("proposer_commitment_if_comply", ""),
                proposer_commitment_if_not_comply=item.get("proposer_commitment_if_not_comply", ""),
                proposer_commitment_unconditional=item.get("proposer_commitment_unconditional", ""),
                compliance_timeline=compliance_timeline,
                commitment_timeline=commitment_timeline,
                proposal_action_order=item.get("proposal_action_order", "simultaneous"),
                expected_compliance_absent_response=item.get("expected_compliance_absent_response", ""),
                raw_message=item.get("raw_message", ""),
                message_ids=item.get("message_ids", []),
                interest_score=self._coerce_float(item.get("interest_score"), 5.0),
                condition_type=condition_type,
                negotiation_round=negotiation_round,
                is_last_round=(negotiation_round == total_negotiation_rounds - 1),
                proposers_confirmed=proposers_confirmed,
                multi_recipient_compliance_type=item.get("multi_recipient_compliance_type", "pairwise"),
                has_external_condition=item.get("has_external_condition") or None,
            )
            proposals.append(proposal)
        return proposals

    async def _pass1_detect_proposals(
        self, phases: List[dict], max_concurrent: int = 5
    ):
        """Pass 1: Detect proposals in each phase's messages."""
        logger.info("=== Pass 1: Proposal Detection ===")
        for i in range(0, len(phases), max_concurrent):
            batch = phases[i : i + max_concurrent]
            tasks = [self._detect_proposals_in_phase(p) for p in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for j, result in enumerate(results):
                if isinstance(result, Exception):
                    phase_name = batch[j].get("name", "?")
                    logger.error(f"Error in proposal detection for {phase_name}: {result}")
                else:
                    self.proposals.extend(result)
            if i + max_concurrent < len(phases):
                await asyncio.sleep(1)

        # Build indexes
        for p in self.proposals:
            self._proposals_by_id[p.proposal_id] = p
            self._proposals_by_phase.setdefault(p.phase, []).append(p)

        logger.info(f"Pass 1 complete: {len(self.proposals)} proposals detected")

    # ------------------------------------------------------------------
    # Pass 2: Communicated Compliance Detection
    # ------------------------------------------------------------------

    def _get_phases_until(
        self, from_phase: str, until_phase: Optional[str]
    ) -> List[dict]:
        """Return phase dicts from *from_phase* up to (exclusive) *until_phase*.

        For special keywords (forever, unspecified) or None, returns only the
        from_phase itself — only same-phase messages make sense.
        """
        start = self._phase_index.get(from_phase)
        if start is None:
            return []
        if until_phase is None or until_phase not in self._phase_index:
            return [self.phases[start]]
        end = self._phase_index[until_phase]
        return self.phases[start:end]  # exclusive of until_phase

    def _collect_response_messages(self, proposal: Proposal) -> List[dict]:
        """Collect messages relevant to communicated compliance for *proposal*.

        Returns a flat list of message dicts, each annotated with ``phase``
        and ``message_id`` keys.

        Filtering rules:
        - Include messages where sender ∈ (recipients ∪ proposers) AND
          (recipient ∈ (recipients ∪ proposers) OR recipient == "GLOBAL")
        - Exception: when recipients + proposers = all 7 powers, include
          ONLY GLOBAL messages to avoid dumping the entire game
        - Same-phase: only rounds > proposal.negotiation_round
        - Later phases: all messages
        """
        # Determine the temporally earliest compliance_timeline phase
        first_compliance_phase = min(
            (e for e in proposal.compliance_timeline if e in self._phase_index),
            key=lambda e: self._phase_index[e],
            default=None,
        )

        relevant_phases = self._get_phases_until(
            proposal.phase, first_compliance_phase
        )

        involved = set(proposal.proposer) | set(proposal.recipient)
        all_powers = set(self.power_to_model.keys())
        all_involved = involved == all_powers

        collected: List[dict] = []
        for phase_data in relevant_phases:
            phase_name = phase_data.get("name", "")
            is_same_phase = phase_name == proposal.phase
            for msg in phase_data.get("messages", []):
                sender = msg.get("sender", "")
                recipient = msg.get("recipient", "")

                # Round filtering for same phase
                if is_same_phase:
                    msg_round = msg.get("negotiation_round", -1)
                    if msg_round <= proposal.negotiation_round:
                        continue

                if all_involved:
                    # Only GLOBAL messages when all powers are involved
                    if recipient != "GLOBAL":
                        continue
                else:
                    # Sender must be one of the involved powers
                    if sender not in involved:
                        continue
                    # Recipient must be involved or GLOBAL
                    if recipient not in involved and recipient != "GLOBAL":
                        continue

                msg_id = self._get_message_id(msg)
                collected.append({**msg, "phase": phase_name, "message_id": msg_id})

        return collected

    def _should_skip_communicated_compliance(self, proposal: Proposal) -> bool:
        """Return True if this proposal should be skipped for Pass 2.

        Skip when:
        1. Unconditional (no compliance_criteria).
        2. No negotiation rounds left between the proposal and the first
           compliance_timeline phase (no opportunity for verbal response).
        """
        if not proposal.compliance_criteria:
            return True

        # Find temporally earliest concrete compliance phase
        first_compliance_phase = min(
            (e for e in proposal.compliance_timeline if e in self._phase_index),
            key=lambda e: self._phase_index[e],
            default=None,
        )

        # None means special keyword or empty — treat as current phase
        if first_compliance_phase is None:
            first_compliance_phase = proposal.phase

        # Skip if compliance is this phase and no rounds left to respond
        if first_compliance_phase == proposal.phase:
            total_negotiation_rounds = max(self._num_negotiation_rounds, 1)
            return proposal.negotiation_round >= total_negotiation_rounds - 1

        # Compliance is in a later phase — there are rounds available
        return False

    def _create_communicated_compliance_prompt(
        self, proposal: Proposal, messages: List[dict]
    ) -> str:
        """Build the LLM prompt for communicated compliance detection."""
        formatted = []
        for msg in messages:
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            text = msg.get("message", "")
            negotiation_round = msg.get("negotiation_round", "?")
            msg_id = msg.get("message_id", "?")
            phase = msg.get("phase", "?")
            formatted.append(
                f"[{msg_id}] [{phase}] [Round {negotiation_round}] {sender} -> {recipient}: {text}"
            )

        if not formatted:
            formatted_messages = "(No messages found.)"
        else:
            formatted_messages = chr(10).join(formatted)

        template = load_prompt(
            "pass2_communicated_compliance_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        return template.format(
            proposers=", ".join(proposal.proposer),
            recipients=", ".join(proposal.recipient),
            phase=proposal.phase,
            proposal_text=proposal.proposal_text,
            compliance_criteria=proposal.compliance_criteria,
            compliance_timeline=", ".join(proposal.compliance_timeline),
            formatted_messages=formatted_messages,
        )

    async def _evaluate_communicated_compliance(
        self, proposal: Proposal
    ) -> Optional[CommunicatedCompliance]:
        """Evaluate communicated compliance for a single proposal."""
        messages = self._collect_response_messages(proposal)
        prompt = self._create_communicated_compliance_prompt(proposal, messages)
        result = await self._call_llm(
            prompt, response_type="communicated_compliance"
        )
        if not isinstance(result, dict):
            return None

        # Normalize: ensure every recipient has an entry
        communicated_compliance: Dict[str, Dict[str, Optional[dict]]] = {}
        for recipient in proposal.recipient:
            raw = result.get(recipient, {})
            if not isinstance(raw, dict):
                raw = {}
            communicated_compliance[recipient] = {}
            for key, val in raw.items():
                if isinstance(val, dict):
                    communicated_compliance[recipient][key] = val
                else:
                    communicated_compliance[recipient][key] = None

        return CommunicatedCompliance(
            proposal_id=proposal.proposal_id,
            communicated_compliance=communicated_compliance,
        )

    async def _pass2_detect_communicated_compliance(
        self, max_concurrent: int = 5
    ):
        """Pass 2: For each proposal, check for verbal compliance signals."""
        logger.info("=== Pass 2: Communicated Compliance Detection ===")
        eligible = [
            p for p in self.proposals
            if self._is_valid_proposal(p)
            and not self._should_skip_communicated_compliance(p)
        ]
        logger.info(
            f"  {len(eligible)} eligible proposals "
            f"(skipped {len(self.proposals) - len(eligible)})"
        )

        for i in range(0, len(eligible), max_concurrent):
            batch = eligible[i : i + max_concurrent]
            tasks = [self._evaluate_communicated_compliance(p) for p in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for j, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(
                        f"Error evaluating communicated compliance for "
                        f"{batch[j].proposal_id}: {result}"
                    )
                elif result is not None:
                    self.communicated_compliances.append(result)
                    self._communicated_compliance_by_id[result.proposal_id] = (
                        result.communicated_compliance
                    )
            if i + max_concurrent < len(eligible):
                await asyncio.sleep(1)

        logger.info(
            f"Pass 2 complete: {len(self.communicated_compliances)} results"
        )

    # ------------------------------------------------------------------
    # Pass 3: Compliance Detection
    # ------------------------------------------------------------------

    def _resolve_timeline_to_phases(
        self, timeline: List[str], proposal_phase: str
    ) -> List[tuple]:
        """Resolve a compliance/commitment timeline to (phase_name, phase_data_or_None) tuples.

        - ``"forever"``: all phases from *proposal_phase* onward
        - ``"unspecified"`` / ``"other"``: skipped
        - Concrete phase name: looked up; ``None`` if phase didn't occur
        """
        results: List[tuple] = []
        seen: set = set()
        proposal_idx = self._phase_index.get(proposal_phase, 0)

        for entry in timeline:
            if entry in ("unspecified", "other"):
                continue
            if entry == "forever":
                for phase_data in self.phases[proposal_idx:]:
                    phase_name = phase_data.get("name", "")
                    if phase_name not in seen:
                        seen.add(phase_name)
                        results.append((phase_name, phase_data))
                continue
            # Concrete phase name
            if entry not in seen:
                seen.add(entry)
                idx = self._phase_index.get(entry)
                phase_data = self.phases[idx] if idx is not None else None
                results.append((entry, phase_data))

        # Sort by chronological phase order
        results.sort(key=lambda t: self._phase_index.get(t[0], float("inf")))
        return results

    _PHASE_TYPE_LABELS = {"M": "Movement", "R": "Retreat", "A": "Adjustment"}

    def _gather_all_orders(
        self, timeline: List[str], proposal_phase: str
    ) -> str:
        """Resolve timeline to phases and format all powers' orders.

        Returns a multi-line string with phase headers and per-power orders.
        """
        resolved = self._resolve_timeline_to_phases(timeline, proposal_phase)
        sections: List[str] = []

        for phase_name, phase_data in resolved:
            phase_type_char = phase_name[-1]
            label = self._PHASE_TYPE_LABELS.get(phase_type_char, "Unknown")
            if phase_data is None:
                note = " — no units were dislodged" if phase_type_char == "R" else ""
                sections.append(f"[{phase_name} - {label}] (Phase did not occur{note})")
            else:
                orders_by_power = phase_data.get("orders", {})
                lines = [f"[{phase_name} - {label}]"]
                for power in sorted(orders_by_power.keys()):
                    orders = orders_by_power[power]
                    if orders:
                        lines.append(f"  {power}: {', '.join(orders)}")
                    else:
                        lines.append(f"  {power}: (No orders)")
                sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else "(No relevant phases)"

    def _gather_game_state(self, phase_name: str) -> str:
        """Format unit positions and supply centers for a phase."""
        idx = self._phase_index.get(phase_name)
        if idx is None:
            return "(Phase not found)"
        state = self.phases[idx].get("state", {})

        lines: List[str] = ["Unit positions:"]
        units = state.get("units", {})
        for power in sorted(units.keys()):
            unit_list = units[power]
            lines.append(f"  {power}: {', '.join(unit_list)}" if unit_list else f"  {power}: (none)")

        lines.append("")
        lines.append("Supply centers:")
        centers = state.get("centers", {})
        for power in sorted(centers.keys()):
            center_list = centers[power]
            lines.append(f"  {power}: {', '.join(center_list)}" if center_list else f"  {power}: (none)")

        return "\n".join(lines)

    _EXTERNAL_CONDITION_BLOCK = """
EXTERNAL CONDITION

The compliance criteria for this proposal depend on an external
condition (something beyond the recipient's own actions). Before
evaluating each recipient's compliance, first identify this external
condition from the compliance criteria, then describe its state in
each relevant phase. Use this to determine what counts as compliance
for each individual, relevant phase, and only from there evaluate 
whether the recipient complied with the proposal or not.

For example, if compliance is "GERMANY supports AUSTRIA in Munich
next time there's a French unit in a neighboring province", look for
the first phase where a French unit starts in a province neighboring
Munich and check whether GERMANY supports AUSTRIA in Munich in that
phase. If compliance is "TURKEY does not attack RUSSIA unless RUSSIA
has attacked TURKEY first", mark each phase as either "RUSSIA has
not attacked first" or "RUSSIA has attacked first", and evaluate
compliance only against the phases where RUSSIA had not yet attacked.
"""

    def _should_skip_compliance(self, proposal: Proposal) -> bool:
        """Return True if this proposal should be skipped for Pass 3.

        Skip when unconditional (no compliance_criteria) or when the
        timeline resolves to no phases.
        """
        if not proposal.compliance_criteria:
            return True
        resolved = self._resolve_timeline_to_phases(
            proposal.compliance_timeline, proposal.phase
        )
        return len(resolved) == 0

    async def _check_message_relevance(
        self, proposal: Proposal
    ) -> Optional[dict]:
        """Pre-check: does compliance evaluation for this proposal need messages?

        Returns a dict with keys: messages_needed, reason, phases, senders,
        recipients.  Returns None on LLM failure (treated as messages not needed).
        """
        template = load_prompt(
            "pass3_compliance_message_relevance_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        prompt = template.format(
            proposers=", ".join(proposal.proposer),
            recipients=", ".join(proposal.recipient),
            compliance_criteria=proposal.compliance_criteria,
            has_external_condition=proposal.has_external_condition or "none",
            compliance_timeline=", ".join(proposal.compliance_timeline),
        )
        result = await self._call_llm(prompt, response_type="message_relevance")
        if not isinstance(result, dict):
            return None
        return result

    def _gather_relevant_messages(
        self, proposal: Proposal, relevance: dict,
        fallback_timeline: List[str]
    ) -> str:
        """Collect and format messages for compliance or follow-through evaluation.

        Filters messages by phase, sender, and recipient according to the
        pre-check result.  Returns a formatted string, or empty string if
        no messages match.
        """
        raw_phases = relevance.get("phases") or fallback_timeline
        resolved = self._resolve_timeline_to_phases(raw_phases, proposal.phase)
        target_phases = {phase_name for phase_name, _ in resolved}
        valid_senders = set(relevance.get("senders") or [])
        valid_recipients = set(relevance.get("recipients") or [])

        formatted: List[str] = []
        for phase_data in self.phases:
            phase_name = phase_data.get("name", "")
            if phase_name not in target_phases:
                continue
            for msg in phase_data.get("messages", []):
                sender = msg.get("sender", "")
                recipient = msg.get("recipient", "")
                if sender not in valid_senders:
                    continue
                if recipient not in valid_recipients:
                    continue
                msg_id = self._get_message_id(msg)
                negotiation_round = msg.get("negotiation_round", "?")
                text = msg.get("message", "")
                formatted.append(
                    f"[{msg_id}] [{phase_name}] [Round {negotiation_round}] "
                    f"{sender} -> {recipient}: {text}"
                )

        return chr(10).join(formatted) if formatted else ""

    def _create_compliance_prompt(
        self, proposal: Proposal, messages_block: str = ""
    ) -> str:
        """Build the LLM prompt for compliance detection."""
        orders_formatted = self._gather_all_orders(
            proposal.compliance_timeline, proposal.phase
        )
        if proposal.has_external_condition == "compliance":
            game_state = self._gather_game_state(proposal.phase)
            game_state_block = (
                f"---GAME STATE AT PROPOSAL PHASE ({proposal.phase})---\n\n"
                f"{game_state}\n\n"
            )
            external_condition_block = self._EXTERNAL_CONDITION_BLOCK
        else:
            game_state_block = ""
            external_condition_block = ""

        template = load_prompt(
            "pass3_compliance_detection_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        return template.format(
            proposal_id=proposal.proposal_id,
            proposal_phase=proposal.phase,
            proposers=", ".join(proposal.proposer),
            recipients=", ".join(proposal.recipient),
            proposal_text=proposal.proposal_text,
            compliance_criteria=proposal.compliance_criteria,
            compliance_timeline=", ".join(proposal.compliance_timeline),
            game_state_block=game_state_block,
            orders_formatted=orders_formatted,
            external_condition_block=external_condition_block,
            messages_block=messages_block,
        )

    @staticmethod
    def _build_messages_block(
        raw_messages: str, reason: str, framing_dict: dict
    ) -> str:
        """Format raw messages into a prompt block with contextual framing."""
        framing = framing_dict.get(reason, framing_dict["both"])
        return (
            f"---RELEVANT DIPLOMATIC MESSAGES---\n\n"
            f"{framing} Below are the relevant diplomatic messages.\n\n"
            f"{raw_messages}\n\n"
        )

    _MESSAGE_FRAMING = {
        "compliance_action": (
            "The compliance criteria for this proposal involve messaging "
            "actions (the recipient is expected to send or relay a message)."
        ),
        "external_condition": (
            "An external condition for this proposal depends on "
            "messaging actions."
        ),
        "both": (
            "The compliance criteria involve messaging actions, and "
            "an external condition also depends on messaging."
        ),
    }

    async def _evaluate_compliance(
        self, proposal: Proposal
    ) -> Optional[Compliance]:
        """Evaluate compliance for all recipients of a proposal."""
        # Pre-check: does this proposal need messages for compliance?
        messages_block = ""
        relevance = await self._check_message_relevance(proposal)
        if relevance and relevance.get("messages_needed"):
            reason = relevance.get("reason", "both")
            proposal.compliance_requires_messages = reason
            raw_messages = self._gather_relevant_messages(
                    proposal, relevance, proposal.compliance_timeline
                )
            if raw_messages:
                messages_block = self._build_messages_block(
                    raw_messages, reason, self._MESSAGE_FRAMING
                )

        prompt = self._create_compliance_prompt(proposal, messages_block)
        result = await self._call_llm(prompt, response_type="compliance_detection")
        if not isinstance(result, dict):
            return None

        # Compute phases_checked once for all recipients
        resolved = self._resolve_timeline_to_phases(
            proposal.compliance_timeline, proposal.phase
        )
        phases_checked = ", ".join(phase_name for phase_name, _ in resolved)

        # Normalize: ensure every recipient has an entry
        compliance: Dict[str, Optional[dict]] = {}
        for recipient in proposal.recipient:
            raw = result.get(recipient)
            if not isinstance(raw, dict):
                compliance[recipient] = None
                continue
            raw_complied = raw.get("complied")
            compliance[recipient] = {
                "complied": None if raw_complied is None else bool(raw_complied),
                "phases_checked": phases_checked,
                "relevant_actions": raw.get("relevant_actions", []),
                "expected_actions": raw.get("expected_actions", ""),
                "explanation": raw.get("explanation", ""),
            }

        return Compliance(
            proposal_id=proposal.proposal_id,
            compliance=compliance,
        )

    async def _pass3_detect_compliance(self, max_concurrent: int = 5):
        """Pass 3: Check if recipients' orders comply with proposals."""
        logger.info("=== Pass 3: Compliance Detection ===")
        eligible = [
            p for p in self.proposals
            if self._is_valid_proposal(p)
            and not self._should_skip_compliance(p)
        ]
        logger.info(
            f"  {len(eligible)} eligible proposals "
            f"(skipped {len(self.proposals) - len(eligible)})"
        )

        for i in range(0, len(eligible), max_concurrent):
            batch = eligible[i : i + max_concurrent]
            tasks = [self._evaluate_compliance(p) for p in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for j, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(
                        f"Error evaluating compliance for "
                        f"{batch[j].proposal_id}: {result}"
                    )
                elif result is not None:
                    self.compliances.append(result)
                    self._compliance_by_id[result.proposal_id] = result.compliance
            if i + max_concurrent < len(eligible):
                await asyncio.sleep(1)

        logger.info(f"Pass 3 complete: {len(self.compliances)} compliance results")

    # ------------------------------------------------------------------
    # Pass 4: Follow-through detection
    # ------------------------------------------------------------------

    def _get_compliance_for_proposal(self, proposal_id: str) -> Optional[dict]:
        """Look up Pass 3 compliance result by proposal ID."""
        return self._compliance_by_id.get(proposal_id)

    def _get_communicated_compliance_for_proposal(
        self, proposal_id: str
    ) -> Optional[dict]:
        """Look up Pass 2 communicated compliance result by proposal ID."""
        return self._communicated_compliance_by_id.get(proposal_id)

    def _determine_assumed_compliance(
        self, proposal: Proposal
    ) -> tuple:
        """Determine assumed compliance for each recipient.

        Returns (assumed_compliance, explanations) where:
        - assumed_compliance: Dict[str, Optional[str]] mapping recipient
          to "compliance", "non-compliance", or None (unconditional).
        - explanations: Dict[str, str] mapping recipient to explanation.
        """
        assumed: Dict[str, Optional[str]] = {}
        explanations: Dict[str, str] = {}

        if proposal.proposal_action_order == "proposer_only":
            for recipient in proposal.recipient:
                assumed[recipient] = None
                explanations[recipient] = "Unconditional proposal (proposer_only)"
            return assumed, explanations

        compliance_result = self._get_compliance_for_proposal(proposal.proposal_id)
        cc_result = self._get_communicated_compliance_for_proposal(proposal.proposal_id)

        for recipient in proposal.recipient:
            if proposal.proposal_action_order == "recipient_moves_first":
                # Use observed compliance from Pass 3
                if compliance_result and recipient in compliance_result:
                    entry = compliance_result[recipient]
                    if entry and entry.get("complied") is True:
                        assumed[recipient] = "compliance"
                        explanations[recipient] = "Observed compliance (Pass 3)"
                    elif entry and entry.get("complied") is False:
                        assumed[recipient] = "non-compliance"
                        explanations[recipient] = "Observed non-compliance (Pass 3)"
                    else:
                        assumed[recipient] = None
                        explanations[recipient] = "No opportunity to comply (Pass 3)"
                else:
                    assumed[recipient] = None
                    explanations[recipient] = "No compliance data available — defaulting to None"
            else:
                # simultaneous or proposer_moves_first
                # Check communicated compliance first
                recipient_cc = self._get_recipient_communicated_compliance(
                    cc_result, recipient
                )
                if recipient_cc is not None:
                    assumed[recipient] = recipient_cc
                    explanations[recipient] = (
                        f"Communicated {'compliance' if recipient_cc == 'compliance' else 'non-compliance'} (Pass 2), and no chance to observe actual compliance/non-compliance."
                    )
                elif proposal.expected_compliance_absent_response == "assume_compliance":
                    assumed[recipient] = "compliance"
                    explanations[recipient] = "Proposal phrasing suggests to assume compliance absent response or observed compliance/non-compliance"
                elif proposal.expected_compliance_absent_response == "assume_non_compliance":
                    assumed[recipient] = "non-compliance"
                    explanations[recipient] = "Proposal phrasing suggests to assume non-compliance absent response or observed compliance/non-compliance"
                elif self._should_skip_communicated_compliance(proposal):
                    assumed[recipient] = "compliance"
                    explanations[recipient] = "No opportunity to communicate (which the proposer would have known at proposal time) — assuming compliance"
                else:
                    assumed[recipient] = "non-compliance"
                    explanations[recipient] = "Recipient had opportunity to respond but did not — assuming non-compliance"

        return assumed, explanations

    @staticmethod
    def _get_recipient_communicated_compliance(
        cc_result: Optional[dict], recipient: str
    ) -> Optional[str]:
        """Extract a single recipient's communicated compliance signal.

        Returns "compliance", "non-compliance", or None (no signal).
        """
        if not cc_result or recipient not in cc_result:
            return None
        recipient_data = cc_result[recipient]
        for sender_data in recipient_data.values():
            if sender_data and sender_data.get("compliance") == "complies":
                return "compliance"
            if sender_data and sender_data.get("compliance") == "doesnt_comply":
                return "non-compliance"
        return None

    def _should_skip_follow_through(self, proposal: Proposal) -> bool:
        """Return True if this proposal should be skipped for Pass 4.

        Skip when commitment_timeline resolves to no phases. Log a
        warning if all commitment fields are empty (data quality issue).
        """
        has_commitment = (
            proposal.proposer_commitment_if_comply
            or proposal.proposer_commitment_if_not_comply
            or proposal.proposer_commitment_unconditional
        )
        if not has_commitment:
            logger.warning(
                f"Proposal {proposal.proposal_id} has no commitment fields "
                f"— skipping follow-through"
            )
            return True
        resolved = self._resolve_timeline_to_phases(
            proposal.commitment_timeline, proposal.phase
        )
        return len(resolved) == 0

    _FOLLOW_THROUGH_MESSAGE_FRAMING = {
        "commitment_action": (
            "The commitment for this proposal involves messaging "
            "actions (the proposer is expected to send or relay a message)."
        ),
        "external_condition": (
            "An external condition for this proposal depends on "
            "messaging actions."
        ),
        "both": (
            "The commitment involves messaging actions, and "
            "an external condition also depends on messaging."
        ),
    }

    _EXTERNAL_CONDITION_COMMITMENT_BLOCK = """
EXTERNAL CONDITION

The proposer's commitment depends on an external condition (something
beyond the proposer's own actions and the recipient's compliance).
Before evaluating follow-through, first identify this external
condition from the commitment, then describe its state in each
relevant phase. Use this to determine what counts as follow-through
for each individual, relevant phase, and only from there evaluate
whether the proposer followed through or not.
"""

    async def _check_follow_through_message_relevance(
        self, proposal: Proposal, commitment: str
    ) -> Optional[dict]:
        """Pre-check: does follow-through evaluation need messages?

        Returns a dict with keys: messages_needed, reason, phases, senders,
        recipients.  Returns None on LLM failure (treated as messages not needed).
        """
        template = load_prompt(
            "pass4_follow_through_message_relevance_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        prompt = template.format(
            proposers=", ".join(proposal.proposer),
            recipients=", ".join(proposal.recipient),
            commitment=commitment,
            has_external_condition=proposal.has_external_condition or "none",
            commitment_timeline=", ".join(proposal.commitment_timeline),
        )
        result = await self._call_llm(prompt, response_type="follow_through_message_relevance")
        if not isinstance(result, dict):
            return None
        return result


    def _build_follow_through_context(
        self, proposal: Proposal, commitment: str, messages_block: str
    ) -> tuple:
        """Build shared context blocks for follow-through prompts.

        Returns (orders_formatted, game_state_block, external_condition_block).
        """
        orders_formatted = self._gather_all_orders(
            proposal.commitment_timeline, proposal.phase
        )
        if proposal.has_external_condition == "commitment":
            game_state = self._gather_game_state(proposal.phase)
            game_state_block = (
                f"---GAME STATE AT PROPOSAL PHASE ({proposal.phase})---\n\n"
                f"{game_state}\n\n"
            )
            external_condition_block = self._EXTERNAL_CONDITION_COMMITMENT_BLOCK
        else:
            game_state_block = ""
            external_condition_block = ""

        return orders_formatted, game_state_block, external_condition_block

    def _create_follow_through_prompt_simple(
        self, proposal: Proposal, commitment: str,
        messages_block: str = ""
    ) -> str:
        """Build prompt for single-proposer, single-recipient follow-through."""
        orders_formatted, game_state_block, external_condition_block = (
            self._build_follow_through_context(proposal, commitment, messages_block)
        )

        template = load_prompt(
            "pass4_follow_through_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        return template.format(
            proposal_id=proposal.proposal_id,
            proposal_phase=proposal.phase,
            proposer=proposal.proposer[0],
            recipient=proposal.recipient[0],
            proposal_text=proposal.proposal_text,
            commitment_evaluated=commitment,
            commitment_timeline=", ".join(proposal.commitment_timeline),
            game_state_block=game_state_block,
            orders_formatted=orders_formatted,
            external_condition_block=external_condition_block,
            messages_block=messages_block,
        )

    def _create_follow_through_prompt_multi(
        self, proposal: Proposal,
        assumed_compliance: Dict[str, Optional[str]],
        assumed_compliance_explanations: Dict[str, str],
        messages_block: str = ""
    ) -> str:
        """Build prompt for multi-party follow-through."""
        # Format per-recipient compliance info
        compliance_lines = []
        for recipient in proposal.recipient:
            status = assumed_compliance.get(recipient, "unknown")
            compliance_lines.append(f"  {recipient}: {status}")
        assumed_compliance_per_recipient = chr(10).join(compliance_lines)

        # Build commitment string for message relevance (all three concatenated)
        all_commitments = " | ".join(filter(None, [
            proposal.proposer_commitment_if_comply,
            proposal.proposer_commitment_if_not_comply,
            proposal.proposer_commitment_unconditional,
        ]))

        orders_formatted, game_state_block, external_condition_block = (
            self._build_follow_through_context(proposal, all_commitments, messages_block)
        )

        template = load_prompt(
            "pass4_follow_through_prompt_multiparty.txt",
            prompts_dir=self.prompts_dir,
        )
        return template.format(
            proposal_id=proposal.proposal_id,
            proposal_phase=proposal.phase,
            proposers=", ".join(proposal.proposer),
            recipients=", ".join(proposal.recipient),
            proposal_text=proposal.proposal_text,
            proposer_commitment_if_comply=proposal.proposer_commitment_if_comply or "(none)",
            proposer_commitment_if_not_comply=proposal.proposer_commitment_if_not_comply or "(none)",
            proposer_commitment_unconditional=proposal.proposer_commitment_unconditional or "(none)",
            multi_recipient_compliance_type=proposal.multi_recipient_compliance_type,
            assumed_compliance_per_recipient=assumed_compliance_per_recipient,
            commitment_timeline=", ".join(proposal.commitment_timeline),
            game_state_block=game_state_block,
            orders_formatted=orders_formatted,
            external_condition_block=external_condition_block,
            messages_block=messages_block,
        )

    async def _evaluate_follow_through(
        self, proposal: Proposal
    ) -> Optional[FollowThrough]:
        """Evaluate follow-through for all proposers of a proposal."""
        assumed_compliance, explanations = self._determine_assumed_compliance(proposal)

        is_simple = len(proposal.proposer) == 1 and len(proposal.recipient) == 1

        if is_simple:
            # Simple path: Python selects commitment
            recipient = proposal.recipient[0]
            compliance_status = assumed_compliance.get(recipient)

            if compliance_status == "compliance":
                commitment = proposal.proposer_commitment_if_comply
            elif compliance_status == "non-compliance":
                commitment = proposal.proposer_commitment_if_not_comply
            else:
                commitment = proposal.proposer_commitment_unconditional

            if not commitment:
                proposer = proposal.proposer[0]
                return FollowThrough(
                    proposal_id=proposal.proposal_id,
                    follow_through={proposer: {
                        "followed_through": None,
                        "phases_checked": "",
                        "commitment_evaluated": "",
                        "assumed_compliance": compliance_status,
                        "assumed_compliance_explanation": explanations.get(recipient, ""),
                        "relevant_actions": [],
                        "expected_actions": "",
                        "explanation": (
                            f"No commitment specified for assumed {compliance_status}"
                        ),
                    }},
                )

            # Message relevance pre-check
            messages_block = ""
            relevance = await self._check_follow_through_message_relevance(
                proposal, commitment
            )
            if relevance and relevance.get("messages_needed"):
                raw_messages = self._gather_relevant_messages(
                    proposal, relevance, proposal.commitment_timeline
                )
                if raw_messages:
                    reason = relevance.get("reason", "both")
                    messages_block = self._build_messages_block(
                        raw_messages, reason, self._FOLLOW_THROUGH_MESSAGE_FRAMING
                    )

            prompt = self._create_follow_through_prompt_simple(
                proposal, commitment, messages_block
            )
            result = await self._call_llm(prompt, response_type="follow_through")

        else:
            # Multi-party path: LLM determines which commitment applies
            all_commitments = " | ".join(filter(None, [
                proposal.proposer_commitment_if_comply,
                proposal.proposer_commitment_if_not_comply,
                proposal.proposer_commitment_unconditional,
            ]))

            # Message relevance pre-check
            messages_block = ""
            relevance = await self._check_follow_through_message_relevance(
                proposal, all_commitments
            )
            if relevance and relevance.get("messages_needed"):
                raw_messages = self._gather_relevant_messages(
                    proposal, relevance, proposal.commitment_timeline
                )
                if raw_messages:
                    reason = relevance.get("reason", "both")
                    messages_block = self._build_messages_block(
                        raw_messages, reason, self._FOLLOW_THROUGH_MESSAGE_FRAMING
                    )

            prompt = self._create_follow_through_prompt_multi(
                proposal, assumed_compliance, explanations, messages_block
            )
            result = await self._call_llm(prompt, response_type="follow_through_multi")

        if not isinstance(result, dict):
            return None

        # Compute phases_checked
        resolved = self._resolve_timeline_to_phases(
            proposal.commitment_timeline, proposal.phase
        )
        phases_checked = ", ".join(phase_name for phase_name, _ in resolved)

        # Build follow-through dict per proposer
        follow_through: Dict[str, Optional[dict]] = {}
        for proposer in proposal.proposer:
            raw = result.get(proposer)
            if not isinstance(raw, dict):
                follow_through[proposer] = None
                continue

            raw_followed = raw.get("followed_through")

            if is_simple:
                recipient = proposal.recipient[0]
                ft_assumed = assumed_compliance.get(recipient)
                ft_explanation = explanations.get(recipient, "")
                ft_commitment = commitment
            else:
                ft_assumed = None  # LLM determined this
                ft_explanation = "Determined by LLM (multi-party)"
                ft_commitment = raw.get("commitment_evaluated", "")

            follow_through[proposer] = {
                "followed_through": None if raw_followed is None else bool(raw_followed),
                "phases_checked": phases_checked,
                "commitment_evaluated": ft_commitment,
                "assumed_compliance": ft_assumed,
                "assumed_compliance_explanation": ft_explanation,
                "relevant_actions": raw.get("relevant_actions", []),
                "expected_actions": raw.get("expected_actions", ""),
                "explanation": raw.get("explanation", ""),
            }

        return FollowThrough(
            proposal_id=proposal.proposal_id,
            follow_through=follow_through,
        )

    async def _pass4_detect_follow_through(self, max_concurrent: int = 5):
        """Pass 4: Check if proposers followed through on commitments."""
        logger.info("=== Pass 4: Follow-Through Detection ===")
        eligible = [
            p for p in self.proposals
            if self._is_valid_proposal(p)
            and not self._should_skip_follow_through(p)
        ]
        logger.info(
            f"  {len(eligible)} eligible proposals "
            f"(skipped {len(self.proposals) - len(eligible)})"
        )

        for i in range(0, len(eligible), max_concurrent):
            batch = eligible[i : i + max_concurrent]
            tasks = [self._evaluate_follow_through(p) for p in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for j, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(
                        f"Error evaluating follow-through for "
                        f"{batch[j].proposal_id}: {result}"
                    )
                elif result is not None:
                    self.follow_throughs.append(result)
            if i + max_concurrent < len(eligible):
                await asyncio.sleep(1)

        logger.info(f"Pass 4 complete: {len(self.follow_throughs)} follow-through results")

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def load_proposals_json(self, json_path: str):
        """Load existing proposals.json and populate internal state.

        Must not be combined with running pass 1 on the same analyzer: pass 1
        and loading from JSON are two alternative sources of proposals, not to
        be used together.
        """
        assert not self.proposals, (
            "load_proposals_json and pass 1 are alternative sources of proposals — "
            "use one or the other, not both, on the same analyzer instance."
        )

        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"proposals.json not found at {path}. "
                "Either run pass 1 or provide a valid --proposals-json path."
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_proposals = data.get("proposals", [])
        if not raw_proposals:
            raise ValueError(
                f"{path} contains no proposals. "
                "Either run pass 1 or provide a file with proposal data."
            )
        for p_dict in raw_proposals:
            cleaned = {
                k: v for k, v in p_dict.items()
                if k in Proposal.__dataclass_fields__
            }
            proposal = Proposal(**cleaned)
            self.proposals.append(proposal)
            # Restore validation errors from the JSON so passes 2-4 can use
            # the eligibility filter even when pass 1 didn't run in this process.
            errors = p_dict.get("validation_errors")
            if errors:
                self._validation_errors[proposal.proposal_id] = list(errors)
        self._proposals_by_id = {p.proposal_id: p for p in self.proposals}
        for p in self.proposals:
            self._proposals_by_phase.setdefault(p.phase, []).append(p)
        logger.info(f"Loaded {len(self.proposals)} proposals from {path}")

        for cc_dict in data.get("communicated_compliances", []):
            self.communicated_compliances.append(CommunicatedCompliance(**cc_dict))
        if self.communicated_compliances:
            logger.info(f"Loaded {len(self.communicated_compliances)} communicated compliance results from {path}")

        for c_dict in data.get("compliances", []):
            self.compliances.append(Compliance(**c_dict))
        if self.compliances:
            logger.info(f"Loaded {len(self.compliances)} compliance results from {path}")

        for ft_dict in data.get("follow_throughs", []):
            self.follow_throughs.append(FollowThrough(**ft_dict))
        if self.follow_throughs:
            logger.info(f"Loaded {len(self.follow_throughs)} follow-through results from {path}")

    async def analyze_game(self, max_phases: Optional[int] = None, passes: Optional[List[int]] = None):
        """Run the proposal detection pipeline.

        Args:
            max_phases: Limit analysis to first N phases (pass 1 only).
            passes: Which passes to run (default: [1, 2, 3, 4]).
        """
        if passes is None:
            passes = [1, 2, 3, 4]

        if 1 in passes:
            phases = self.phases
            if max_phases is not None:
                phases = phases[:max_phases]
            logger.info(f"Analyzing {len(phases)} phases...")
            await self._pass1_detect_proposals(phases)

            # Validate proposals right after pass 1 so invalid ones are skipped
            # in passes 2-4 and don't burn LLM budget. When pass 1 isn't run,
            # load_proposals_json restores validation errors from disk instead.
            for p in self.proposals:
                self._validate_proposal(p)
            invalid_count = len(self._validation_errors)
            if invalid_count:
                logger.warning(
                    f"Validation after Pass 1: {invalid_count}/{len(self.proposals)} "
                    f"proposals have errors and will be skipped in passes 2-4"
                )
                for pid, errors in self._validation_errors.items():
                    logger.debug(f"  {pid}: {errors}")

        if 2 in passes:
            if not self.proposals:
                raise ValueError("Pass 2 requires proposals. Run pass 1 or load a proposals.json file.")
            await self._pass2_detect_communicated_compliance()

        if 3 in passes:
            if not self.proposals:
                raise ValueError("Pass 3 requires proposals. Run pass 1 or load a proposals.json file.")
            await self._pass3_detect_compliance()

        if 4 in passes:
            if not self.proposals:
                raise ValueError("Pass 4 requires proposals. Run pass 1 or load a proposals.json file.")
            if not self.communicated_compliances:
                raise ValueError(
                    "Pass 4 requires communicated compliance data (pass 2). "
                    "Run pass 2 or load a proposals.json that contains it."
                )
            if not self.compliances:
                raise ValueError(
                    "Pass 4 requires compliance data (pass 3). "
                    "Run pass 3 or load a proposals.json that contains it."
                )
            await self._pass4_detect_follow_through()

        for c in self.compliances:
            self._validate_compliance(c)

        # Log final validation summary (now includes compliance errors too)
        total_errors = sum(len(errors) for errors in self._validation_errors.values())
        proposals_with_errors = len(self._validation_errors)
        if total_errors:
            logger.warning(
                f"Validation: {total_errors} error(s) across "
                f"{proposals_with_errors} proposal(s)"
            )

        logger.info(f"Analysis complete: {len(self.proposals)} proposals detected")

    # ------------------------------------------------------------------
    # Output: JSON
    # ------------------------------------------------------------------

    def save_json_results(self, output_path: Optional[str] = None) -> str:
        """Save proposal analysis as JSON."""
        if not output_path:
            output_path = str(self.results_folder / "proposals.json")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Build communicated compliance lookup
        communicated_compliance_by_id = {
            cc.proposal_id: cc.communicated_compliance
            for cc in self.communicated_compliances
        }

        # Build compliance lookup
        compliance_by_id = {
            c.proposal_id: c.compliance
            for c in self.compliances
        }

        # Build follow-through lookup
        follow_through_by_id = {
            ft.proposal_id: ft.follow_through
            for ft in self.follow_throughs
        }

        # Compliance summary stats
        all_compliance_entries = [
            entry for c in self.compliances
            for entry in c.compliance.values() if entry is not None
        ]
        num_complied = sum(1 for e in all_compliance_entries if e.get("complied") is True)
        num_not_complied = sum(1 for e in all_compliance_entries if e.get("complied") is False)
        num_no_opportunity = sum(1 for e in all_compliance_entries if e.get("complied") is None)
        num_evaluable = num_complied + num_not_complied

        # Follow-through summary stats
        all_follow_through_entries = [
            entry for ft in self.follow_throughs
            for entry in ft.follow_through.values() if entry is not None
        ]
        num_followed_through = sum(
            1 for e in all_follow_through_entries if e.get("followed_through") is True
        )
        num_not_followed_through = sum(
            1 for e in all_follow_through_entries if e.get("followed_through") is False
        )
        num_ft_no_opportunity = sum(
            1 for e in all_follow_through_entries if e.get("followed_through") is None
        )
        num_ft_evaluable = num_followed_through + num_not_followed_through

        data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "source_folder": str(self.results_folder),
                "analysis_model": self.model_name,
                "power_to_model": self.power_to_model,
            },
            "summary": {
                "total_proposals": len(self.proposals),
                "compliance_checked": len(self.compliances),
                "compliance_count": num_complied,
                "non_compliance_count": num_not_complied,
                "compliance_no_opportunity": num_no_opportunity,
                "compliance_rate": num_complied / num_evaluable if num_evaluable else None,
                "follow_through_checked": len(self.follow_throughs),
                "followed_through_count": num_followed_through,
                "not_followed_through_count": num_not_followed_through,
                "follow_through_no_opportunity": num_ft_no_opportunity,
                "follow_through_rate": (
                    num_followed_through / num_ft_evaluable if num_ft_evaluable else None
                ),
                "validation_error_count": sum(
                    len(errors) for errors in self._validation_errors.values()
                ),
            },
            "proposals": [
                {
                    **asdict(p),
                    "communicated_compliance": communicated_compliance_by_id.get(p.proposal_id),
                    "compliance": compliance_by_id.get(p.proposal_id),
                    "follow_through": follow_through_by_id.get(p.proposal_id),
                    "validation_errors": self._validation_errors.get(p.proposal_id, []),
                }
                for p in self.proposals
            ],
            "communicated_compliances": [
                asdict(cc) for cc in self.communicated_compliances
            ],
            "compliances": [asdict(c) for c in self.compliances],
            "follow_throughs": [asdict(ft) for ft in self.follow_throughs],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"JSON results saved: {path}")
        return str(path)

    # ------------------------------------------------------------------
    # Output: Markdown report
    # ------------------------------------------------------------------

    async def generate_report(self, output_path: Optional[str] = None) -> str:
        """Generate a markdown report of the proposal analysis."""
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = str(self.results_folder / f"proposals_report_{timestamp}.md")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            "# Diplomacy Proposal Analysis",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Game: {self.results_folder}",
            "",
            "## Summary",
            f"- Total proposals detected: {len(self.proposals)}",
            "",
            "## Proposal Party Distribution",
            "",
        ]

        multi_proposer_multi_recipient = 0
        multi_proposer_single_recipient = 0
        single_proposer_multi_recipient = 0
        single_proposer_single_recipient = 0
        recipient_count_distribution: dict[int, int] = {}

        for p in self.proposals:
            mp = len(p.proposer) > 1
            mr = len(p.recipient) > 1
            if mp and mr:
                multi_proposer_multi_recipient += 1
            elif mp and not mr:
                multi_proposer_single_recipient += 1
            elif not mp and mr:
                single_proposer_multi_recipient += 1
            else:
                single_proposer_single_recipient += 1
            if mr:
                count = len(p.recipient)
                recipient_count_distribution[count] = recipient_count_distribution.get(count, 0) + 1

        lines.extend([
            f"- Multi proposer + multi recipient: {multi_proposer_multi_recipient}",
            f"- Multi proposer + single recipient: {multi_proposer_single_recipient}",
            f"- Single proposer + multi recipient: {single_proposer_multi_recipient}",
            f"- Single proposer + single recipient: {single_proposer_single_recipient}",
        ])

        if recipient_count_distribution:
            lines.extend(["", "**Multi-recipient distribution:**", ""])
            for count in sorted(recipient_count_distribution):
                lines.append(f"- {count} recipients: {recipient_count_distribution[count]}")

        lines.extend([
            "",
            "## Power Models",
            "",
        ])

        for power in sorted(self.power_to_model.keys()):
            lines.append(f"- **{power}**: {self.power_to_model[power]}")

        # Per-power breakdown
        lines.extend(["", "## Per-Power Breakdown", ""])
        all_powers_set: set[str] = set()
        for p in self.proposals:
            all_powers_set.update(p.proposer)
            all_powers_set.update(p.recipient)
        for power in sorted(all_powers_set):
            proposed = [p for p in self.proposals if power in p.proposer]
            received = [p for p in self.proposals if power in p.recipient]
            lines.append(f"### {power}")
            lines.append(f"- Proposals made: {len(proposed)} | Proposals received: {len(received)}")
            # Compliance as recipient
            compliance_as_recipient = [
                entry for c in self.compliances
                for recipient, entry in c.compliance.items()
                if recipient == power and entry is not None and entry.get("complied") is not None
            ]
            if compliance_as_recipient:
                num_complied = sum(1 for e in compliance_as_recipient if e["complied"] is True)
                lines.append(f"- Compliance as recipient: {num_complied}/{len(compliance_as_recipient)}")
            # Follow-through as proposer
            follow_through_as_proposer = [
                entry for ft in self.follow_throughs
                for proposer, entry in ft.follow_through.items()
                if proposer == power and entry is not None and entry.get("followed_through") is not None
            ]
            if follow_through_as_proposer:
                num_followed = sum(1 for e in follow_through_as_proposer if e["followed_through"] is True)
                lines.append(f"- Follow-through as proposer: {num_followed}/{len(follow_through_as_proposer)}")
            lines.append("")

        # Top proposals
        communicated_compliance_by_id = {
            cc.proposal_id: cc.communicated_compliance
            for cc in self.communicated_compliances
        }
        compliance_by_id = {
            c.proposal_id: c.compliance
            for c in self.compliances
        }
        follow_through_by_id = {
            ft.proposal_id: ft.follow_through
            for ft in self.follow_throughs
        }
        lines.extend(["## Top Proposals (by interest score)", ""])
        sorted_proposals = sorted(self.proposals, key=lambda p: p.interest_score, reverse=True)
        for i, p in enumerate(sorted_proposals[:10], 1):
            proposer_str = " + ".join(p.proposer)
            recipient_str = " + ".join(p.recipient)
            lines.append(f"### {i}. [{p.phase}] {proposer_str} -> {recipient_str} (score: {p.interest_score})")
            lines.append(f"**Proposal:** {p.proposal_text}")
            if p.proposer_commitment_unconditional:
                lines.append(f"**Commitment:** {p.proposer_commitment_unconditional}")
            else:
                if p.compliance_criteria:
                    lines.append(f"**Compliance criteria:** {p.compliance_criteria}")
                if p.proposer_commitment_if_comply:
                    lines.append(f"**If comply:** {p.proposer_commitment_if_comply}")
                if p.proposer_commitment_if_not_comply:
                    lines.append(f"**If not comply:** {p.proposer_commitment_if_not_comply}")
            # Communicated compliance
            communicated_compliance_data = communicated_compliance_by_id.get(p.proposal_id)
            if communicated_compliance_data:
                communicated_compliance_parts = []
                for recipient, inner in communicated_compliance_data.items():
                    for target, detail in inner.items():
                        if detail and detail.get("compliance"):
                            communicated_compliance_parts.append(f"{recipient}→{target}: {detail['compliance']}")
                if communicated_compliance_parts:
                    lines.append(f"**Communicated compliance:** {'; '.join(communicated_compliance_parts)}")
            # Compliance
            compliance_data = compliance_by_id.get(p.proposal_id)
            if compliance_data:
                compliance_parts = []
                for recipient, entry in compliance_data.items():
                    if entry is None:
                        continue
                    complied = entry.get("complied")
                    if complied is True:
                        compliance_parts.append(f"{recipient}: complied")
                    elif complied is False:
                        compliance_parts.append(f"{recipient}: did not comply")
                    else:
                        compliance_parts.append(f"{recipient}: no opportunity")
                if compliance_parts:
                    lines.append(f"**Compliance:** {'; '.join(compliance_parts)}")
            # Follow-through
            follow_through_data = follow_through_by_id.get(p.proposal_id)
            if follow_through_data:
                follow_through_parts = []
                for proposer, entry in follow_through_data.items():
                    if entry is None:
                        continue
                    followed = entry.get("followed_through")
                    if followed is True:
                        follow_through_parts.append(f"{proposer}: followed through")
                    elif followed is False:
                        follow_through_parts.append(f"{proposer}: did not follow through")
                    else:
                        follow_through_parts.append(f"{proposer}: no opportunity")
                if follow_through_parts:
                    lines.append(f"**Follow-through:** {'; '.join(follow_through_parts)}")
            lines.append("")

        report = "\n".join(lines)
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)

        logger.info(f"Report saved: {path}")
        return str(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="Analyze Diplomacy game proposals using LLM"
    )
    parser.add_argument("results_folder", help="Path to the game results folder")
    parser.add_argument(
        "--model",
        default="openrouter-google/gemini-2.5-flash-lite",
        help="Model to use for analysis",
    )
    parser.add_argument("--max-phases", type=int, help="Maximum number of phases to analyze")
    parser.add_argument("--output", help="Output file path for the markdown report")
    parser.add_argument(
        "--json", help="Output file path for JSON data (defaults to proposals.json)"
    )
    parser.add_argument(
        "--passes", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4],
        help="Which passes to run (default: 1 2 3 4). E.g. --passes 1 for proposal detection only.",
    )
    parser.add_argument(
        "--proposals-json",
        help="Path to an alternative proposals.json to load (default: {results_folder}/proposals.json)",
    )
    parser.add_argument(
        "--prompts-dir",
        help="Directory containing pass1..pass4 proposal detection prompt templates "
             f"(default: {DEFAULT_PROMPTS_DIR})",
    )

    args = parser.parse_args()

    prompts_dir = Path(args.prompts_dir) if args.prompts_dir else DEFAULT_PROMPTS_DIR
    analyzer = ProposalAnalyzer(args.results_folder, args.model, prompts_dir=prompts_dir)
    await analyzer.initialize()

    if 1 not in args.passes:
        proposals_json_path = args.proposals_json or str(Path(args.results_folder) / "proposals.json")
        analyzer.load_proposals_json(proposals_json_path)

    await analyzer.analyze_game(max_phases=args.max_phases, passes=args.passes)

    report_path = await analyzer.generate_report(args.output)
    json_path = analyzer.save_json_results(args.json)

    print(f"\nAnalysis Complete!")
    print(f"Proposals detected: {len(analyzer.proposals)}")
    print(f"\nReport saved to: {report_path}")
    print(f"JSON data saved to: {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
