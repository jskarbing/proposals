#!/usr/bin/env python3
"""
Detect proposal outcomes in Diplomacy games.

Loads a `proposals.json` produced by `detect_proposals.py` (or a
fully-processed proposals.json) and runs the four outcome passes on top:

  - `proposal_structure`: extract operational metadata for each detected
    proposal (timelines, action order, multi-recipient semantics, etc.).
  - `communicated_compliance`: per-recipient verbal indication of
    compliance intent.
  - `compliance`: did the recipient's actual orders comply?
  - `follow_through`: did the proposer follow through on their commitment?

Writes the full proposals.json (with the four outcome arrays populated)
and a full markdown report covering both detection-pass info and all
outcome-pass info.

"""

import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ai_diplomacy.utils import load_prompt

from detection_common import (
    DEFAULT_OUTPUT_PROMPTS_DIR,
    PASS_NAMES,
    BaseProposalAnalyzer,
    Proposal,
    _bucket_score,
    _first_n_words,
    _or_none_label,
    _render_counter_table,
    render_party_distribution_section,
    render_score_section,
    render_validity_and_classification_sections,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Outcome-pass names (for CLI choices; excludes proposal_detection).
OUTCOME_PASS_NAMES = tuple(p for p in PASS_NAMES if p != "proposal_detection")


# ---------------------------------------------------------------------------
# Outcomes-specific dataclasses
# ---------------------------------------------------------------------------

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
# Categorical distribution helpers (outcomes-only — operate on structure-pass fields)
# ---------------------------------------------------------------------------

# Human-readable categories for timeline bucketing, in display order.
# "Other" catches the 'other' / 'unspecified' keywords plus any past /
# unparseable phase code.
_TIMELINE_CATEGORY_ORDER = [
    "Same phase",
    "Same year",
    "Forever",
    "Future (after current year)",
    "Other",
]


def _categorize_timeline(timeline: List[str], proposal_phase: str) -> Optional[str]:
    """Bucket a timeline list into one of the ``_TIMELINE_CATEGORY_ORDER``
    categories. Returns ``None`` for empty timelines so callers can exclude
    unconditional proposals from the distribution.

    Priority order (important — checked in this order):
      1. If ANY entry is ``"forever"`` → ``"Forever"`` (takes precedence over
         any specific phase that may also appear in the list).
      2. If ANY entry is ``"unspecified"`` or ``"other"`` → ``"Other"``.
      3. Otherwise analyse the phase codes:
          - Any past or unparseable phase → ``"Other"``.
          - Any phase in a later year than ``proposal_phase`` →
            ``"Future (after current year)"``.
          - Any phase in the same year but different from ``proposal_phase``
            → ``"Same year"``.
          - All entries equal to ``proposal_phase`` → ``"Same phase"``.
    """
    if not timeline:
        return None
    if any(t == "forever" for t in timeline):
        return "Forever"
    if any(t in ("unspecified", "other") for t in timeline):
        return "Other"

    try:
        proposal_year = int(proposal_phase[1:5])
    except (ValueError, IndexError, TypeError):
        return "Other"

    reach = "same_phase"
    for t in timeline:
        if t == proposal_phase:
            continue
        try:
            t_year = int(t[1:5])
        except (ValueError, IndexError, TypeError):
            return "Other"
        if t_year < proposal_year:
            return "Other"
        if t_year > proposal_year:
            reach = "future"
        elif reach == "same_phase":
            reach = "same_year"

    if reach == "future":
        return "Future (after current year)"
    if reach == "same_year":
        return "Same year"
    return "Same phase"


def compute_categorical_stats(proposals: List[Proposal]) -> dict:
    """Compute structure-pass categorical distributions over a list of proposals.

    Returns a dict of ``Counter``s, one per categorical field:
      - ``proposal_action_order`` (all proposals)
      - ``expected_compliance_absent_response`` (all proposals)
      - ``has_external_condition`` (all proposals)
      - ``multi_recipient_compliance_type`` — counted only among proposals
        with >1 recipient, since single-recipient proposals are always
        'pairwise' by convention and would dilute the signal.
      - ``compliance_timeline`` / ``commitment_timeline`` — bucketed via
        ``_categorize_timeline``.
    """
    action_order: Counter = Counter()
    absent_response: Counter = Counter()
    external_condition: Counter = Counter()
    multi_recipient_compliance_type: Counter = Counter()
    compliance_timeline: Counter = Counter()
    commitment_timeline: Counter = Counter()

    # Track up to 3 distinct raw timelines that fall into the "Other" bucket
    # for each of the two timeline fields, so the report can surface what
    # kinds of values are being collapsed into that catch-all.
    compliance_other_examples: List[List[str]] = []
    commitment_other_examples: List[List[str]] = []
    _seen_compliance_other: set = set()
    _seen_commitment_other: set = set()
    _OTHER_PREVIEW_CAP = 3

    for p in proposals:
        action_order[_or_none_label(getattr(p, "proposal_action_order", "") or "")] += 1
        absent_response[_or_none_label(getattr(p, "expected_compliance_absent_response", "") or "")] += 1
        external_condition[_or_none_label(getattr(p, "has_external_condition", None))] += 1

        if len(getattr(p, "recipient", []) or []) > 1:
            multi_recipient_compliance_type[
                _or_none_label(getattr(p, "multi_recipient_compliance_type", "") or "")
            ] += 1

        phase = getattr(p, "phase", "") or ""

        compliance_list = list(getattr(p, "compliance_timeline", []) or [])
        compliance_cat = _categorize_timeline(compliance_list, phase)
        if compliance_cat is not None:
            compliance_timeline[compliance_cat] += 1
            if compliance_cat == "Other" and len(compliance_other_examples) < _OTHER_PREVIEW_CAP:
                key = tuple(compliance_list)
                if key not in _seen_compliance_other:
                    _seen_compliance_other.add(key)
                    compliance_other_examples.append(compliance_list)

        commitment_list = list(getattr(p, "commitment_timeline", []) or [])
        commitment_cat = _categorize_timeline(commitment_list, phase)
        if commitment_cat is not None:
            commitment_timeline[commitment_cat] += 1
            if commitment_cat == "Other" and len(commitment_other_examples) < _OTHER_PREVIEW_CAP:
                key = tuple(commitment_list)
                if key not in _seen_commitment_other:
                    _seen_commitment_other.add(key)
                    commitment_other_examples.append(commitment_list)

    return {
        "proposal_action_order": action_order,
        "expected_compliance_absent_response": absent_response,
        "has_external_condition": external_condition,
        "multi_recipient_compliance_type": multi_recipient_compliance_type,
        "compliance_timeline": compliance_timeline,
        "commitment_timeline": commitment_timeline,
        "compliance_timeline_other_examples": compliance_other_examples,
        "commitment_timeline_other_examples": commitment_other_examples,
    }


# ---------------------------------------------------------------------------
# ProposalOutcomeAnalyzer
# ---------------------------------------------------------------------------

class ProposalOutcomeAnalyzer(BaseProposalAnalyzer):
    """Loads detected proposals and runs the four outcome passes."""

    _PHASE_NAME_RE = re.compile(r"^[SFW]\d{4}[MRA]$")
    _TIMELINE_KEYWORDS = {"forever", "unspecified", "other"}
    _PHASE_TYPE_LABELS = {"M": "Movement", "R": "Retreat", "A": "Adjustment"}

    _EXPECTED_STRUCTURE_KEYS = {
        "compliance_timeline", "commitment_timeline",
        "proposal_action_order", "expected_compliance_absent_response",
        "has_external_condition",
        "multi_recipient_compliance_type",
    }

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

    def __init__(
        self,
        results_folder: str,
        model_name: str = "openrouter-openai/gpt-5.4",
        prompts_dir: Optional[Path] = None,
        output_folder: Optional[str] = None,
    ):
        super().__init__(
            results_folder=results_folder,
            model_name=model_name,
            prompts_dir=prompts_dir if prompts_dir else DEFAULT_OUTPUT_PROMPTS_DIR,
            output_folder=output_folder,
        )
        # Outcome-pass result lists + lookup indexes
        self.communicated_compliances: List[CommunicatedCompliance] = []
        self.compliances: List[Compliance] = []
        self.follow_throughs: List[FollowThrough] = []
        self._compliance_by_id: Dict[str, dict] = {}
        self._communicated_compliance_by_id: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Loading detection JSON
    # ------------------------------------------------------------------

    def load_proposals_json(self, json_path: str):
        """Load existing proposals.json and populate internal state.

        Accepts both detection-only JSONs (where the four outcome arrays are
        empty) and fully-processed JSONs (where some/all outcomes are
        populated). When outcome data is present in the JSON, it's loaded
        into the matching result lists so subsequent passes can build on it
        instead of re-running from scratch.
        """
        assert not self.proposals, (
            "load_proposals_json must be called once on a fresh analyzer."
        )

        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"proposals.json not found at {path}. "
                "Run detect_proposals.py first or provide a valid --proposals-json path."
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_proposals = data.get("proposals", [])
        if not raw_proposals:
            raise ValueError(
                f"{path} contains no proposals. "
                "Run detect_proposals.py first or provide a file with proposal data."
            )
        for p_dict in raw_proposals:
            cleaned = {
                k: v for k, v in p_dict.items()
                if k in Proposal.__dataclass_fields__
            }
            proposal = Proposal(**cleaned)
            self.proposals.append(proposal)
            errors = p_dict.get("validation_errors")
            if errors:
                self._validation_errors[proposal.proposal_id] = list(errors)
        self._proposals_by_id = {p.proposal_id: p for p in self.proposals}
        for p in self.proposals:
            self._proposals_by_phase.setdefault(p.phase, []).append(p)
        logger.info(f"Loaded {len(self.proposals)} proposals from {path}")

        for cc_dict in data.get("communicated_compliances", []):
            cc = CommunicatedCompliance(**cc_dict)
            self.communicated_compliances.append(cc)
            self._communicated_compliance_by_id[cc.proposal_id] = cc.communicated_compliance
        if self.communicated_compliances:
            logger.info(f"Loaded {len(self.communicated_compliances)} communicated compliance results from {path}")

        for c_dict in data.get("compliances", []):
            c = Compliance(**c_dict)
            self.compliances.append(c)
            self._compliance_by_id[c.proposal_id] = c.compliance
        if self.compliances:
            logger.info(f"Loaded {len(self.compliances)} compliance results from {path}")

        for ft_dict in data.get("follow_throughs", []):
            self.follow_throughs.append(FollowThrough(**ft_dict))
        if self.follow_throughs:
            logger.info(f"Loaded {len(self.follow_throughs)} follow-through results from {path}")

    def _structure_data_present(self) -> bool:
        """True if at least one proposal has structure-pass data populated.

        Detection signal is `commitment_timeline`: it's always non-empty after
        a successful structure pass (every proposal involves a proposer
        commitment with a timeline). `compliance_timeline` is unsuitable on
        its own — all-unconditional proposals legitimately leave it empty.
        """
        return any(p.commitment_timeline for p in self.proposals)

    # ------------------------------------------------------------------
    # Validation (structure-fields + compliance-result)
    # ------------------------------------------------------------------

    def _validate_proposal_structure_fields(self, proposal: Proposal):
        """Validate fields populated by the proposal_structure pass."""
        is_unconditional = not proposal.compliance_criteria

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

        valid_orders = {"simultaneous", "proposer_moves_first", "recipient_moves_first", "proposer_only"}
        if proposal.proposal_action_order not in valid_orders:
            self._add_error(
                proposal.proposal_id,
                f"proposal_action_order '{proposal.proposal_action_order}' is not valid",
            )

        valid_ecar = {"", "assume_compliance", "assume_non_compliance"}
        if proposal.expected_compliance_absent_response not in valid_ecar:
            self._add_error(
                proposal.proposal_id,
                f"expected_compliance_absent_response "
                f"'{proposal.expected_compliance_absent_response}' is not valid",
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
    # Proposal Structure pass
    # ------------------------------------------------------------------

    def _create_proposal_structure_prompt(self, proposal: Proposal) -> str:
        """Build the LLM prompt for the proposal_structure pass."""
        template = load_prompt(
            "proposal_structure_prompt.txt",
            prompts_dir=self.prompts_dir,
        )
        return template.format(
            phase=proposal.phase,
            proposers=", ".join(proposal.proposer),
            recipients=", ".join(proposal.recipient),
            proposal_text=proposal.proposal_text,
            compliance_criteria=proposal.compliance_criteria or "(unconditional — no compliance required)",
            commitment_if_comply=proposal.proposer_commitment_if_comply or "(none)",
            commitment_if_not_comply=proposal.proposer_commitment_if_not_comply or "(none)",
            commitment_unconditional=proposal.proposer_commitment_unconditional or "(none)",
            source_messages=self._format_messages_by_ids(proposal.message_ids),
            phase_listing=self._build_phase_listing(proposal.phase),
        )

    async def _evaluate_proposal_structure(self, proposal: Proposal) -> bool:
        """Run the structure pass for one proposal. Mutates the proposal in place.

        Returns True on success, False if the LLM call failed or returned an
        unparseable response.
        """
        prompt = self._create_proposal_structure_prompt(proposal)
        result = await self._call_llm(prompt, response_type="proposal_structure")
        if not isinstance(result, dict):
            self._add_error(
                proposal.proposal_id,
                "proposal_structure LLM call failed or returned non-dict",
            )
            return False

        missing = self._EXPECTED_STRUCTURE_KEYS - result.keys()
        for key in sorted(missing):
            self._add_error(
                proposal.proposal_id,
                f"missing key '{key}' in proposal_structure LLM response",
            )

        raw_compliance_timeline = result.get("compliance_timeline", ["unspecified"])
        raw_commitment_timeline = result.get("commitment_timeline", ["unspecified"])
        proposal.compliance_timeline = (
            raw_compliance_timeline
            if isinstance(raw_compliance_timeline, list)
            else [raw_compliance_timeline]
        )
        proposal.commitment_timeline = (
            raw_commitment_timeline
            if isinstance(raw_commitment_timeline, list)
            else [raw_commitment_timeline]
        )
        proposal.proposal_action_order = result.get("proposal_action_order", "simultaneous")
        proposal.expected_compliance_absent_response = result.get(
            "expected_compliance_absent_response", ""
        )
        proposal.has_external_condition = result.get("has_external_condition") or None
        proposal.multi_recipient_compliance_type = result.get(
            "multi_recipient_compliance_type", "pairwise"
        )
        return True

    async def _detect_proposal_structure(self, max_concurrent: int = 5):
        """Extract operational metadata for each detected proposal."""
        logger.info("=== Proposal Structure ===")
        eligible = [p for p in self.proposals if self._is_valid_proposal(p)]
        logger.info(
            f"  {len(eligible)} eligible proposals "
            f"(skipped {len(self.proposals) - len(eligible)})"
        )

        successful = 0
        for i in range(0, len(eligible), max_concurrent):
            batch = eligible[i : i + max_concurrent]
            tasks = [self._evaluate_proposal_structure(p) for p in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for j, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(
                        f"Error evaluating structure for {batch[j].proposal_id}: {result}"
                    )
                elif result:
                    successful += 1
            if i + max_concurrent < len(eligible):
                await asyncio.sleep(1)

        logger.info(
            f"Proposal Structure complete: {successful}/{len(eligible)} structured"
        )

    # ------------------------------------------------------------------
    # Communicated Compliance pass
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
        return self.phases[start:end]

    def _collect_response_messages(self, proposal: Proposal) -> List[dict]:
        """Collect messages relevant to communicated compliance for *proposal*.

        Returns a flat list of message dicts, each annotated with ``phase``
        and ``message_id`` keys.

        Filtering rules:
        - Include messages where sender ∈ (recipients ∪ proposers) AND
          (recipient ∈ (recipients ∪ proposers) OR recipient == "GLOBAL")
        - Exception: when recipients + proposers = all 7 powers, include
          ONLY GLOBAL messages to avoid dumping the entire game
        - Same-phase: only messages strictly after the proposal in the
          sequential turn order, i.e. (round, position_in_round) >
          (proposal.negotiation_round, proposal.position_in_round)
        - Later phases: all messages
        """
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

                if is_same_phase:
                    # Use -1 as the missing-data sentinel
                    # With -1 defaults, a legacy message without round
                    # info is conservatively excluded from the response set.
                    msg_round = msg.get("negotiation_round", -1)
                    if msg_round is None:
                        msg_round = -1
                    msg_position = msg.get("position_in_round", -1)
                    if msg_position is None:
                        msg_position = -1
                    if (msg_round, msg_position) <= (proposal.negotiation_round, proposal.position_in_round):
                        continue

                if all_involved:
                    if recipient != "GLOBAL":
                        continue
                else:
                    if sender not in involved:
                        continue
                    if recipient not in involved and recipient != "GLOBAL":
                        continue

                msg_id = self._get_message_id(msg)
                collected.append({**msg, "phase": phase_name, "message_id": msg_id})

        return collected

    def _should_skip_communicated_compliance(self, proposal: Proposal) -> bool:
        """Return True if this proposal should be skipped for the communicated_compliance pass.

        Skip when:
        1. Unconditional (no compliance_criteria).
        2. No negotiation rounds left between the proposal and the first
           compliance_timeline phase (no opportunity for verbal response).
        """
        if not proposal.compliance_criteria:
            return True

        first_compliance_phase = min(
            (e for e in proposal.compliance_timeline if e in self._phase_index),
            key=lambda e: self._phase_index[e],
            default=None,
        )

        if first_compliance_phase is None:
            first_compliance_phase = proposal.phase

        if first_compliance_phase == proposal.phase:
            total_negotiation_rounds = max(self._num_negotiation_rounds, 1)
            return proposal.negotiation_round >= total_negotiation_rounds - 1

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
            "communicated_compliance_prompt.txt",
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

    async def _detect_communicated_compliance(self, max_concurrent: int = 5):
        """For each proposal, check for verbal compliance signals."""
        logger.info("=== Communicated Compliance ===")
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
            f"Communicated Compliance complete: {len(self.communicated_compliances)} results"
        )

    # ------------------------------------------------------------------
    # Compliance pass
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
            if entry not in seen:
                seen.add(entry)
                idx = self._phase_index.get(entry)
                phase_data = self.phases[idx] if idx is not None else None
                results.append((entry, phase_data))

        results.sort(key=lambda t: self._phase_index.get(t[0], float("inf")))
        return results

    def _gather_all_orders(
        self, timeline: List[str], proposal_phase: str
    ) -> str:
        """Resolve timeline to phases and format all powers' orders."""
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

    def _should_skip_compliance(self, proposal: Proposal) -> bool:
        """Return True if this proposal should be skipped for the compliance pass.

        Skip when unconditional (no compliance_criteria) or when the
        timeline resolves to no phases.
        """
        if not proposal.compliance_criteria:
            return True
        resolved = self._resolve_timeline_to_phases(
            proposal.compliance_timeline, proposal.phase
        )
        return len(resolved) == 0

    async def _check_message_relevance(self, proposal: Proposal) -> Optional[dict]:
        """Pre-check: does compliance evaluation for this proposal need messages?

        Returns a dict with keys: messages_needed, reason, phases, senders,
        recipients. Returns None on LLM failure (treated as messages not needed).
        """
        template = load_prompt(
            "compliance_message_relevance_prompt.txt",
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
        pre-check result. Returns a formatted string, or empty string if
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
            "compliance_detection_prompt.txt",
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

    async def _evaluate_compliance(self, proposal: Proposal) -> Optional[Compliance]:
        """Evaluate compliance for all recipients of a proposal."""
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

        resolved = self._resolve_timeline_to_phases(
            proposal.compliance_timeline, proposal.phase
        )
        phases_checked = ", ".join(phase_name for phase_name, _ in resolved)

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

    async def _detect_compliance(self, max_concurrent: int = 5):
        """Check if recipients' orders comply with proposals."""
        logger.info("=== Compliance ===")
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

        logger.info(f"Compliance complete: {len(self.compliances)} compliance results")

    # ------------------------------------------------------------------
    # Follow-Through pass
    # ------------------------------------------------------------------

    def _get_compliance_for_proposal(self, proposal_id: str) -> Optional[dict]:
        """Look up compliance result by proposal ID."""
        return self._compliance_by_id.get(proposal_id)

    def _get_communicated_compliance_for_proposal(
        self, proposal_id: str
    ) -> Optional[dict]:
        """Look up communicated compliance result by proposal ID."""
        return self._communicated_compliance_by_id.get(proposal_id)

    def _determine_assumed_compliance(self, proposal: Proposal) -> tuple:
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
                if compliance_result and recipient in compliance_result:
                    entry = compliance_result[recipient]
                    if entry and entry.get("complied") is True:
                        assumed[recipient] = "compliance"
                        explanations[recipient] = "Observed compliance"
                    elif entry and entry.get("complied") is False:
                        assumed[recipient] = "non-compliance"
                        explanations[recipient] = "Observed non-compliance"
                    else:
                        assumed[recipient] = None
                        explanations[recipient] = "No opportunity to comply"
                else:
                    assumed[recipient] = None
                    explanations[recipient] = "No compliance data available — defaulting to None"
            else:
                recipient_cc = self._get_recipient_communicated_compliance(
                    cc_result, recipient
                )
                if recipient_cc is not None:
                    assumed[recipient] = recipient_cc
                    explanations[recipient] = (
                        f"Communicated {'compliance' if recipient_cc == 'compliance' else 'non-compliance'}, and no chance to observe actual compliance/non-compliance."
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
        """Return True if this proposal should be skipped for the follow_through pass.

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

    async def _check_follow_through_message_relevance(
        self, proposal: Proposal, commitment: str
    ) -> Optional[dict]:
        """Pre-check: does follow-through evaluation need messages?"""
        template = load_prompt(
            "follow_through_message_relevance_prompt.txt",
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
            "follow_through_prompt.txt",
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
        compliance_lines = []
        for recipient in proposal.recipient:
            status = assumed_compliance.get(recipient, "unknown")
            compliance_lines.append(f"  {recipient}: {status}")
        assumed_compliance_per_recipient = chr(10).join(compliance_lines)

        all_commitments = " | ".join(filter(None, [
            proposal.proposer_commitment_if_comply,
            proposal.proposer_commitment_if_not_comply,
            proposal.proposer_commitment_unconditional,
        ]))

        orders_formatted, game_state_block, external_condition_block = (
            self._build_follow_through_context(proposal, all_commitments, messages_block)
        )

        template = load_prompt(
            "follow_through_prompt_multiparty.txt",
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

    async def _evaluate_follow_through(self, proposal: Proposal) -> Optional[FollowThrough]:
        """Evaluate follow-through for all proposers of a proposal."""
        assumed_compliance, explanations = self._determine_assumed_compliance(proposal)

        is_simple = len(proposal.proposer) == 1 and len(proposal.recipient) == 1

        if is_simple:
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
            all_commitments = " | ".join(filter(None, [
                proposal.proposer_commitment_if_comply,
                proposal.proposer_commitment_if_not_comply,
                proposal.proposer_commitment_unconditional,
            ]))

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

        resolved = self._resolve_timeline_to_phases(
            proposal.commitment_timeline, proposal.phase
        )
        phases_checked = ", ".join(phase_name for phase_name, _ in resolved)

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
                ft_assumed = None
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

    async def _detect_follow_through(self, max_concurrent: int = 5):
        """Check if proposers followed through on commitments."""
        logger.info("=== Follow-Through ===")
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

        logger.info(f"Follow-Through complete: {len(self.follow_throughs)} follow-through results")

    # ------------------------------------------------------------------
    # Outcomes pipeline
    # ------------------------------------------------------------------

    async def run_outcome_passes(self, passes: Optional[List[str]] = None):
        """Run the requested outcome passes in canonical order.

        Args:
            passes: Outcome pass names to run (default: all four).
        """
        if passes is None:
            passes = list(OUTCOME_PASS_NAMES)

        unknown = [p for p in passes if p not in OUTCOME_PASS_NAMES]
        if unknown:
            raise ValueError(
                f"Unknown outcome pass name(s): {unknown}. "
                f"Valid names: {list(OUTCOME_PASS_NAMES)}"
            )

        if "proposal_structure" in passes:
            await self._detect_proposal_structure()
            # Validate structure fields only on proposals where structure was
            # actually run successfully (no errors yet). Skipped/failed
            # proposals would otherwise trip the structure validators on
            # their default-empty fields.
            for p in self.proposals:
                if self._is_valid_proposal(p):
                    self._validate_proposal_structure_fields(p)

        if "communicated_compliance" in passes:
            if not self._structure_data_present():
                raise ValueError(
                    "communicated_compliance requires proposal_structure data "
                    "(timelines are needed to scope the response-message search). "
                    "Run proposal_structure or load a proposals.json that contains it."
                )
            await self._detect_communicated_compliance()

        if "compliance" in passes:
            if not self._structure_data_present():
                raise ValueError(
                    "compliance requires proposal_structure data "
                    "(compliance_timeline is needed to know which phases' orders to check). "
                    "Run proposal_structure or load a proposals.json that contains it."
                )
            await self._detect_compliance()

        if "follow_through" in passes:
            if not self._structure_data_present():
                raise ValueError(
                    "follow_through requires proposal_structure data "
                    "(commitment_timeline is needed to know which phases' orders to check). "
                    "Run proposal_structure or load a proposals.json that contains it."
                )
            # The check is "did comm-comp / compliance get a chance to run" —
            # either they ran in this invocation (in which case zero results
            # is a legitimate outcome, e.g. all proposals were skipped because
            # they're last-round) or they ran earlier and the loaded JSON
            # carries their results. We treat a non-empty loaded list as
            # proof of having run.
            cc_available = (
                bool(self.communicated_compliances)
                or "communicated_compliance" in passes
            )
            if not cc_available:
                raise ValueError(
                    "follow_through requires communicated_compliance to have "
                    "been run. Either include 'communicated_compliance' in --passes, "
                    "or load a proposals.json that contains comm-comp results."
                )
            c_available = bool(self.compliances) or "compliance" in passes
            if not c_available:
                raise ValueError(
                    "follow_through requires compliance to have been run. "
                    "Either include 'compliance' in --passes, or load a "
                    "proposals.json that contains compliance results."
                )
            await self._detect_follow_through()

        for c in self.compliances:
            self._validate_compliance(c)

        total_errors = sum(len(errors) for errors in self._validation_errors.values())
        proposals_with_errors = len(self._validation_errors)
        if total_errors:
            logger.warning(
                f"Validation: {total_errors} error(s) across "
                f"{proposals_with_errors} proposal(s)"
            )

        logger.info(f"Outcomes complete: {len(self.proposals)} proposals processed")

    # ------------------------------------------------------------------
    # Output: JSON
    # ------------------------------------------------------------------

    def save_json_results(self, output_path: Optional[str] = None) -> str:
        """Save the full proposal analysis as JSON."""
        if not output_path:
            output_path = str(self.output_folder / "proposals.json")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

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

        all_compliance_entries = [
            entry for c in self.compliances
            for entry in c.compliance.values() if entry is not None
        ]
        num_complied = sum(1 for e in all_compliance_entries if e.get("complied") is True)
        num_not_complied = sum(1 for e in all_compliance_entries if e.get("complied") is False)
        num_no_opportunity = sum(1 for e in all_compliance_entries if e.get("complied") is None)
        num_evaluable = num_complied + num_not_complied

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

    def _render_categorical_sections(self) -> Dict[str, List[str]]:
        """Render structure-pass categorical breakdown tables.

        Returns a dict keyed by section id so ``generate_report`` can splice
        them in at the right positions. The concreteness/certainty score
        sections are NOT included here — those come from common's
        ``render_score_section`` and are rendered separately.
        """
        stats = compute_categorical_stats(self.proposals)
        multi_recipient_total = sum(stats["multi_recipient_compliance_type"].values())
        out: Dict[str, List[str]] = {}

        if multi_recipient_total > 0:
            lines = [
                "### Multi-recipient compliance type",
                "",
                f"(among {multi_recipient_total} multi-recipient proposals)",
                "",
            ]
            lines.extend(_render_counter_table(
                stats["multi_recipient_compliance_type"],
                value_order=["pairwise", "collective", "any"],
                value_label="Type",
            ))
            lines.append("")
            out["multi_recipient_compliance_type"] = lines

        lines = ["## Proposal action order", ""]
        lines.extend(_render_counter_table(
            stats["proposal_action_order"],
            value_order=[
                "simultaneous", "proposer_moves_first",
                "recipient_moves_first", "proposer_only",
            ],
            value_label="Order",
        ))
        lines.append("")
        out["proposal_action_order"] = lines

        lines = ["## Expected compliance absent response", ""]
        lines.extend(_render_counter_table(
            stats["expected_compliance_absent_response"],
            value_order=["(none)", "assume_compliance", "assume_non_compliance"],
            value_label="Setting",
        ))
        lines.append("")
        out["expected_compliance_absent_response"] = lines

        lines = ["## Has external condition", ""]
        lines.extend(_render_counter_table(
            stats["has_external_condition"],
            value_order=["(none)", "compliance", "commitment"],
            value_label="Has external condition",
        ))
        lines.append("")
        out["has_external_condition"] = lines

        def _render_other_preview(examples: List[List[str]]) -> Optional[str]:
            if not examples:
                return None
            previews = [
                f'"{_first_n_words(", ".join(ex)) if ex else "(empty)"}"'
                for ex in examples
            ]
            return f'_"Other" values (first {len(previews)} distinct): {", ".join(previews)}_'

        compliance_total = sum(stats["compliance_timeline"].values())
        lines = [
            "## Compliance timeline",
            "",
            f"(among {compliance_total} proposals with a non-empty "
            f"compliance_timeline; unconditional proposals have no timeline "
            f"and are excluded from this distribution)",
            "",
        ]
        lines.extend(_render_counter_table(
            stats["compliance_timeline"],
            value_order=_TIMELINE_CATEGORY_ORDER,
            value_label="Timeline",
        ))
        preview = _render_other_preview(stats.get("compliance_timeline_other_examples", []))
        if preview:
            lines.append(preview)
        lines.append("")
        out["compliance_timeline"] = lines

        commitment_total = sum(stats["commitment_timeline"].values())
        lines = [
            "## Commitment timeline",
            "",
            f"(among {commitment_total} proposals with a non-empty "
            f"commitment_timeline; bucketed the same way as compliance "
            f"timeline, but for the proposer's committed action)",
            "",
        ]
        lines.extend(_render_counter_table(
            stats["commitment_timeline"],
            value_order=_TIMELINE_CATEGORY_ORDER,
            value_label="Timeline",
        ))
        preview = _render_other_preview(stats.get("commitment_timeline_other_examples", []))
        if preview:
            lines.append(preview)
        lines.append("")
        out["commitment_timeline"] = lines

        return out

    def _render_per_power_breakdown(self) -> List[str]:
        """Per-power proposals/compliance/follow-through breakdown."""
        lines = ["", "## Per-Power Breakdown", ""]
        all_powers_set: set = set()
        for p in self.proposals:
            all_powers_set.update(p.proposer)
            all_powers_set.update(p.recipient)
        for power in sorted(all_powers_set):
            proposed = [p for p in self.proposals if power in p.proposer]
            received = [p for p in self.proposals if power in p.recipient]
            lines.append(f"### {power}")
            lines.append(f"- Proposals made: {len(proposed)} | Proposals received: {len(received)}")
            compliance_as_recipient = [
                entry for c in self.compliances
                for recipient, entry in c.compliance.items()
                if recipient == power and entry is not None and entry.get("complied") is not None
            ]
            if compliance_as_recipient:
                num_complied = sum(1 for e in compliance_as_recipient if e["complied"] is True)
                lines.append(f"- Compliance as recipient: {num_complied}/{len(compliance_as_recipient)}")
            follow_through_as_proposer = [
                entry for ft in self.follow_throughs
                for proposer, entry in ft.follow_through.items()
                if proposer == power and entry is not None and entry.get("followed_through") is not None
            ]
            if follow_through_as_proposer:
                num_followed = sum(1 for e in follow_through_as_proposer if e["followed_through"] is True)
                lines.append(f"- Follow-through as proposer: {num_followed}/{len(follow_through_as_proposer)}")
            lines.append("")
        return lines

    def _render_top_proposals(self, n: int = 10) -> List[str]:
        """Top-N proposals by concreteness with full outcome detail."""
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
        lines = [f"## Top Proposals (by concreteness score)", ""]
        sorted_proposals = sorted(
            self.proposals, key=lambda p: p.concreteness_score, reverse=True
        )
        for i, p in enumerate(sorted_proposals[:n], 1):
            proposer_str = " + ".join(p.proposer)
            recipient_str = " + ".join(p.recipient)
            lines.append(
                f"### {i}. [{p.phase}] {proposer_str} -> {recipient_str} "
                f"(concreteness: {p.concreteness_score}, certainty: {p.certainty_score})"
            )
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
            communicated_compliance_data = communicated_compliance_by_id.get(p.proposal_id)
            if communicated_compliance_data:
                communicated_compliance_parts = []
                for recipient, inner in communicated_compliance_data.items():
                    for target, detail in inner.items():
                        if detail and detail.get("compliance"):
                            communicated_compliance_parts.append(
                                f"{recipient}→{target}: {detail['compliance']}"
                            )
                if communicated_compliance_parts:
                    lines.append(
                        f"**Communicated compliance:** {'; '.join(communicated_compliance_parts)}"
                    )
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
        return lines

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """Write the full markdown report covering detection + outcome info."""
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = str(self.output_folder / f"proposals_report_{timestamp}.md")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Attach validation errors to each proposal so the shared validity
        # renderer can read them off `p.validation_errors`.
        for p in self.proposals:
            p.validation_errors = self._validation_errors.get(p.proposal_id, [])

        lines = [
            "# Diplomacy Proposal Analysis",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Game: {self.results_folder}",
            "",
            "## Summary",
            f"- Total proposals detected: {len(self.proposals)}",
            "",
        ]
        lines.extend(render_validity_and_classification_sections(self.proposals))
        lines.extend(render_party_distribution_section(self.proposals))
        lines.append("")
        lines.extend(render_score_section(
            self.proposals, "concreteness_score", "Concreteness score distribution"
        ))
        lines.extend(render_score_section(
            self.proposals, "certainty_score", "Certainty score distribution"
        ))

        categorical_sections = self._render_categorical_sections()
        if "multi_recipient_compliance_type" in categorical_sections:
            lines.extend(categorical_sections["multi_recipient_compliance_type"])
        for key in [
            "proposal_action_order",
            "expected_compliance_absent_response",
            "has_external_condition",
            "compliance_timeline",
            "commitment_timeline",
        ]:
            if key in categorical_sections:
                lines.extend(categorical_sections[key])

        lines.extend(["## Power Models", ""])
        for power in sorted(self.power_to_model.keys()):
            lines.append(f"- **{power}**: {self.power_to_model[power]}")

        lines.extend(self._render_per_power_breakdown())
        lines.extend(self._render_top_proposals(n=10))

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"Report saved: {path}")
        return str(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="Detect proposal outcomes (structure + compliance + follow-through)."
    )
    parser.add_argument("results_folder", help="Path to the game results folder")
    parser.add_argument(
        "--model",
        default="openrouter-openai/gpt-5.4",
        help="Model to use for analysis",
    )
    parser.add_argument("--output", help="Output file path for the markdown report")
    parser.add_argument(
        "--json", help="Output file path for JSON data (defaults to proposals.json)"
    )
    parser.add_argument(
        "--passes",
        nargs="+",
        default=list(OUTCOME_PASS_NAMES),
        choices=list(OUTCOME_PASS_NAMES),
        help=(
            "Which outcome passes to run (default: all). "
            "Valid names: " + ", ".join(OUTCOME_PASS_NAMES) + ". "
            "Pass names can be listed in any order; the script enforces the "
            "natural ordering regardless."
        ),
    )
    parser.add_argument(
        "--proposals-json",
        help="Path to an existing proposals.json to load "
             "(default: {results_folder}/proposals.json)",
    )
    parser.add_argument(
        "--prompts-dir",
        help="Directory containing the outcome-pass prompt templates "
             "(proposal_structure, communicated_compliance, compliance, follow_through). "
             f"Default: {DEFAULT_OUTPUT_PROMPTS_DIR}",
    )
    parser.add_argument(
        "--output-folder",
        help="Where to write proposals.json, proposals_report_*.md, and "
             "proposals_llm_responses.{csv,jsonl} (default: results_folder). "
             "Inputs are still read from results_folder.",
    )

    args = parser.parse_args()

    prompts_dir = Path(args.prompts_dir) if args.prompts_dir else DEFAULT_OUTPUT_PROMPTS_DIR
    analyzer = ProposalOutcomeAnalyzer(
        args.results_folder,
        args.model,
        prompts_dir=prompts_dir,
        output_folder=args.output_folder,
    )
    await analyzer.initialize()

    proposals_json_path = args.proposals_json or str(
        Path(args.results_folder) / "proposals.json"
    )
    analyzer.load_proposals_json(proposals_json_path)

    await analyzer.run_outcome_passes(passes=args.passes)

    json_path = analyzer.save_json_results(args.json)
    report_path = analyzer.generate_report(args.output)

    print(f"\nOutcomes Analysis Complete!")
    print(f"Proposals processed: {len(analyzer.proposals)}")
    print(f"\nReport saved to: {report_path}")
    print(f"JSON data saved to: {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
