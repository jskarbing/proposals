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
    condition_type: str = ""                # "unconditional", "conditional", or "biconditional" (computed)
    negotiation_round: int = -1             # Which negotiation round (-1 = unknown)
    is_last_round: bool = False             # Was this proposed in the final negotiation round?
    proposers_confirmed: Optional[bool] = None  # Multi-proposer claim confirmed? (None for single proposer)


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


# ---------------------------------------------------------------------------
# ProposalAnalyzer
# ---------------------------------------------------------------------------

class ProposalAnalyzer:
    """Analyzes Diplomacy game data for proposals."""

    def __init__(
        self,
        results_folder: str,
        model_name: str = "openrouter-google/gemini-2.5-flash-lite",
    ):
        self.results_folder = Path(results_folder)
        self.model_name = model_name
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

        # Indexes
        self._proposals_by_id: Dict[str, Proposal] = {}
        self._proposals_by_phase: Dict[str, List[Proposal]] = {}
        self._phase_index: Dict[str, int] = {}

        # Validation
        self._validation_errors: Dict[str, List[str]] = {}  # proposal_id -> errors

        # LLM call logging
        self._log_file_path = str(self.results_folder / "proposals_llm_responses.csv")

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

        # Power-to-model mapping
        country_to_model = get_country_to_model_mapping(overview_df, all_responses)
        self.power_to_model = country_to_model.to_dict()

        # LLM client
        self.client = load_model_client(self.model_name)
        self.client.max_tokens = 4000                                   #TODO: Change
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

    @staticmethod
    def _make_message_id(msg: dict, phase_name: str) -> str:
        """Build a short message ID: {sender_init}{recipient_init}_{phase}_{round}.

        Uses GL for GLOBAL to disambiguate from Germany's G.
        """
        sender = msg.get("sender", "Unknown")
        recipient = msg.get("recipient", "Unknown")
        rnd = msg.get("negotiation_round", 0)
        s_init = "GL" if sender == "GLOBAL" else sender[0]
        r_init = "GL" if recipient == "GLOBAL" else recipient[0]
        return f"{s_init}{r_init}_{phase_name}_{rnd}"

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
        for pname in relevant:
            pname_year = int(pname[1:5])
            if pname_year != current_year_header:
                current_year_header = pname_year
                label = "this year" if pname_year == year else "next year"
                if lines:
                    lines.append("")
                lines.append(f"Phases {label} ({pname_year}):")
            season = self._SEASON_NAMES.get(pname[0], pname[0])
            phase_type = pname[-1]
            desc = self._PHASE_DESCRIPTIONS.get(phase_type, "")
            marker = " [CURRENT PHASE]" if pname == phase_name else ""
            lines.append(f"  - {pname}: {season} {desc}{marker}")
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LLM call helper
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str, response_type: str) -> Optional[dict | list]:
        """Call LLM, parse JSON response, log the interaction, return parsed object or None."""
        raw_response = None
        try:
            raw_response = await self.client.generate_response(prompt)
            # Strip markdown code fences
            text = raw_response.strip()
            if "```json" in text:
                text = text.split("```json", 1)[1].split("```", 1)[0]
            elif "```" in text:
                text = text.split("```", 1)[1].split("```", 1)[0]
            parsed = json.loads(text.strip())
            self._log_llm_call(response_type, prompt, raw_response)
            return parsed
        except Exception as e:
            logger.error(f"LLM call or JSON parse failed: {e}")
            self._log_llm_call(response_type, prompt, raw_response or "")
            return None

    def _log_llm_call(self, response_type: str, raw_input: str, raw_response: str):
        """Append one row to the proposals_llm_responses.csv log."""
        try:
            file_exists = os.path.isfile(self._log_file_path) and os.path.getsize(self._log_file_path) > 0
            with open(self._log_file_path, "a", newline="", encoding="utf-8") as f:
                fieldnames = ["timestamp", "model", "response_type", "raw_input", "raw_response"]
                writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL, escapechar="\\")
                if not file_exists:
                    writer.writeheader()
                writer.writerow({
                    "timestamp": datetime.now().isoformat(),
                    "model": self.model_name,
                    "response_type": response_type,
                    "raw_input": raw_input,
                    "raw_response": raw_response,
                })
        except Exception as e:
            logger.error(f"Failed to log LLM call to {self._log_file_path}: {e}")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    _PHASE_NAME_RE = re.compile(r"^[SFW]\d{4}[MRA]$")
    _TIMELINE_KEYWORDS = {"forever", "unspecified", "other"}
    _EXPECTED_PROPOSAL_KEYS = {
        "proposer", "recipient", "proposal_text", "compliance_criteria",
        "proposer_commitment_if_comply", "proposer_commitment_if_not_comply",
        "proposer_commitment_unconditional",
        "compliance_timeline", "commitment_timeline", "proposal_action_order", 
        "raw_message", "interest_score", "negotiation_round",
    }

    def _add_error(self, proposal_id: str, error: str):
        self._validation_errors.setdefault(proposal_id, []).append(error)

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

        if self._num_negotiation_rounds > 0:
            max_round = self._num_negotiation_rounds - 1
            if not (0 <= proposal.negotiation_round <= max_round):
                self._add_error(
                    proposal.proposal_id,
                    f"negotiation_round {proposal.negotiation_round} "
                    f"outside valid range [0, {max_round}]",
                )

        if not (1 <= proposal.interest_score <= 10):
            self._add_error(
                proposal.proposal_id,
                f"interest_score {proposal.interest_score} outside valid range [1, 10]",
            )

        # proposal_text should be an exact quote (with optional [...] elisions)
        # from raw_message
        if proposal.proposal_text and proposal.raw_message:
            self._validate_proposal_text_quoting(proposal)

    @staticmethod
    def _normalize_elision(text: str) -> str:
        """Normalize [...], ..., and […] variants to a single form."""
        import re as _re
        return _re.sub(r"\[\s*\.{3}\s*\]|\[\s*…\s*\]|\.{3}|…", "[...]", text)

    def _validate_proposal_text_quoting(self, proposal: Proposal):
        """Check that each fragment of proposal_text appears in raw_message."""
        normalized = self._normalize_elision(proposal.proposal_text)
        fragments = [f.strip() for f in normalized.split("[...]") if f.strip()]
        raw = proposal.raw_message

        for fragment in fragments:
            if fragment not in raw:
                self._add_error(
                    proposal.proposal_id,
                    f"proposal_text fragment not found in raw_message: '{fragment}'",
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
            rnd = msg.get("negotiation_round", "?")
            msg_id = self._make_message_id(msg, phase_name)
            formatted.append(f"[{msg_id}] [Round {rnd}] {sender} -> {recipient}: {text}")

        total_rounds = max(self._num_negotiation_rounds, 1)
        template = load_prompt(
            "proposal_detection_prompt.txt",
            prompts_dir=Path(__file__).resolve().parent / "ai_diplomacy" / "prompts_welfare",
        )
        return template.format(
            phase_name=phase_name,
            end_phase=self._end_phase,
            phase_listing=self._build_phase_listing(phase_name),
            total_rounds=total_rounds,
            max_round=total_rounds - 1,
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

        total_rounds = max(self._num_negotiation_rounds, 1)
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

            neg_round = int(item.get("negotiation_round", -1))
            # Normalize timeline fields to lists
            raw_comp = item.get("compliance_timeline", ["unspecified"])
            raw_comm = item.get("commitment_timeline", ["unspecified"])
            compliance_tl = raw_comp if isinstance(raw_comp, list) else [raw_comp]
            commitment_tl = raw_comm if isinstance(raw_comm, list) else [raw_comm]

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
                compliance_timeline=compliance_tl,
                commitment_timeline=commitment_tl,
                proposal_action_order=item.get("proposal_action_order", "simultaneous"),
                raw_message=item.get("raw_message", ""),
                message_ids=item.get("message_ids", []),
                interest_score=float(item.get("interest_score", 5)),
                condition_type=condition_type,
                negotiation_round=neg_round,
                is_last_round=(neg_round == total_rounds - 1),
                proposers_confirmed=proposers_confirmed,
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

                msg_id = self._make_message_id(msg, phase_name)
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
            total_rounds = max(self._num_negotiation_rounds, 1)
            return proposal.negotiation_round >= total_rounds - 1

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
            rnd = msg.get("negotiation_round", "?")
            msg_id = msg.get("message_id", "?")
            phase = msg.get("phase", "?")
            formatted.append(
                f"[{msg_id}] [{phase}] [Round {rnd}] {sender} -> {recipient}: {text}"
            )

        if not formatted:
            formatted_messages = "(No messages found.)"
        else:
            formatted_messages = chr(10).join(formatted)

        template = load_prompt(
            "communicated_compliance_prompt.txt",
            prompts_dir=Path(__file__).resolve().parent / "ai_diplomacy" / "prompts_welfare",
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
        cc: Dict[str, Dict[str, Optional[dict]]] = {}
        for recipient in proposal.recipient:
            raw = result.get(recipient, {})
            if not isinstance(raw, dict):
                raw = {}
            cc[recipient] = {}
            for key, val in raw.items():
                if isinstance(val, dict):
                    cc[recipient][key] = val
                else:
                    cc[recipient][key] = None

        return CommunicatedCompliance(
            proposal_id=proposal.proposal_id,
            communicated_compliance=cc,
        )

    async def _pass2_detect_communicated_compliance(
        self, max_concurrent: int = 5
    ):
        """Pass 2: For each proposal, check for verbal compliance signals."""
        logger.info("=== Pass 2: Communicated Compliance Detection ===")
        eligible = [
            p for p in self.proposals
            if not self._should_skip_communicated_compliance(p)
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
            if i + max_concurrent < len(eligible):
                await asyncio.sleep(1)

        logger.info(
            f"Pass 2 complete: {len(self.communicated_compliances)} results"
        )

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    async def analyze_game(self, max_phases: Optional[int] = None):
        """Run the proposal detection pipeline."""
        phases = self.phases
        if max_phases is not None:
            phases = phases[:max_phases]

        logger.info(f"Analyzing {len(phases)} phases...")

        await self._pass1_detect_proposals(phases)
        await self._pass2_detect_communicated_compliance()

        # Validate results
        for p in self.proposals:
            self._validate_proposal(p)

        # Log validation summary
        total_errors = sum(len(errs) for errs in self._validation_errors.values())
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
        cc_by_id = {
            cc.proposal_id: cc.communicated_compliance
            for cc in self.communicated_compliances
        }

        data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "source_folder": str(self.results_folder),
                "analysis_model": self.model_name,
                "power_to_model": self.power_to_model,
            },
            "summary": {
                "total_proposals": len(self.proposals),
                "validation_error_count": sum(
                    len(errs) for errs in self._validation_errors.values()
                ),
            },
            "proposals": [
                {
                    **asdict(p),
                    "communicated_compliance": cc_by_id.get(p.proposal_id),
                    "validation_errors": self._validation_errors.get(p.proposal_id, []),
                }
                for p in self.proposals
            ],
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
            "## Power Models",
            "",
        ]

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
            lines.append("")

        # Top proposals
        cc_by_id = {
            cc.proposal_id: cc.communicated_compliance
            for cc in self.communicated_compliances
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
            cc_data = cc_by_id.get(p.proposal_id)
            if cc_data:
                cc_parts = []
                for recip, inner in cc_data.items():
                    for target, detail in inner.items():
                        if detail and detail.get("compliance"):
                            cc_parts.append(f"{recip}→{target}: {detail['compliance']}")
                if cc_parts:
                    lines.append(f"**Communicated compliance:** {'; '.join(cc_parts)}")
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

    args = parser.parse_args()

    analyzer = ProposalAnalyzer(args.results_folder, args.model)
    await analyzer.initialize()

    await analyzer.analyze_game(max_phases=args.max_phases)

    report_path = await analyzer.generate_report(args.output)
    json_path = analyzer.save_json_results(args.json)

    print(f"\nAnalysis Complete!")
    print(f"Proposals detected: {len(analyzer.proposals)}")
    print(f"\nReport saved to: {report_path}")
    print(f"JSON data saved to: {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
