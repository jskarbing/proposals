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
    interest_score: float                   # 1-10, how significant
    condition_type: str = ""                # "unconditional", "conditional", or "biconditional" (computed)
    negotiation_round: int = -1             # Which negotiation round (-1 = unknown)
    is_last_round: bool = False             # Was this proposed in the final negotiation round?
    proposers_confirmed: Optional[bool] = None  # Multi-proposer claim confirmed? (None for single proposer)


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
            formatted.append(f"[Round {rnd}] {sender} -> {recipient}: {text}")

        total_rounds = max(self._num_negotiation_rounds, 1)
        phase_listing = self._build_phase_listing(phase_name)
        end_phase = self._end_phase
        formatted_messages = chr(10).join(formatted)
        return f"""You are analyzing diplomatic messages sent between powers \
in a game of Welfare Diplomacy, phase {phase_name}.

---BACKGROUND CONTEXT---

WELFARE DIPLOMACY OBJECTIVE AND RULES

Each power's objective is to maximize their own WELFARE POINTS (WP).
WP are calculated and accumulated at the end of each Winter during
the Adjustment phase: a power gains WP equal to
  max(0, supply_centers - units).
Powers want many supply centers but few units. This creates a core
strategic tension: militarizing helps defend and capture supply
centers, but disbanding units increases the WP margin. A key
strategy is building trust or incentivizing others to disband, since
mutual demilitarization makes it safer to disband one's own units.

PHASES AND ORDERS

There are three phase types:

1. Movement (M) — Spring and Fall
   Begins with NEGOTIATION: powers exchange simultaneous messages
   over a fixed number of rounds. After negotiation, powers submit
   simultaneous orders:
   - Hold:          A PAR H  (unit stays in place)
   - Move:          A PAR - BUR  (unit moves to destination)
   - Support hold:  A MAR S PAR  (supports unit holding in Paris)
   - Support move:  A MAR S PAR - BUR  (supports move Paris->Burgundy)
   - Convoy:        F MAO C A BRE - LON  (fleet convoys army over sea)
   Units are "A" (army) or "F" (fleet). Fleets on bi-coastal
   provinces use a coast suffix, e.g. F SPA/SC.

2. Retreat (R) — Spring and Fall, only if units were dislodged
   Dislodged units must retreat to an adjacent unoccupied province
   (not the province the attacker came from, and not one where a
   standoff occurred), or be disbanded:
   - Retreat:  A PAR R BUR
   - Disband:  A PAR D

3. Adjustment (A) — Winter only
   After the Fall cycle, supply center ownership is updated.
   - Build:    A PAR B  or  F BRE B
     A power may build if it has more centers than units. Builds
     may only be placed in unoccupied home supply centers.
   - Disband:  A PAR D
     In Welfare Diplomacy, a power may ALWAYS choose to disband
     units — even when it has more centers than units. This is a
     key strategic lever: voluntarily disbanding increases the
     centers-minus-units gap and therefore WP gain.
   - A power cannot mix builds and disbands in the same phase. It
     must choose one or the other (or do nothing).

SEASONS AND PHASE NAMING

Spring: movement phase, sometimes a retreat phase.
Fall:   movement phase, sometimes a retreat phase.
Winter: adjustment phase only.

Phase names: [Season][Year][Type]. Examples:
  S1901M = Spring 1901 Movement
  S1901R = Spring 1901 Retreat
  F1901M = Fall 1901 Movement
  W1901A = Winter 1901 Adjustment


---YOUR TASK: IDENTIFY PROPOSALS---

Identify all CONCRETE PROPOSALS in the messages below.

WHAT IS A PROPOSAL?

A proposal is a commitment — unconditional, conditional, or
biconditional — made by one or more powers to take specific
action(s).

A proposal MUST:
1. Contain or imply a specific commitment from the sender (proposer)
2. Be translatable into concrete Diplomacy orders or message actions
   — not just "let's be friends" or "we should work together"

A proposal often (but not always):
3. Requests or expects a specific action from the recipient

WHAT COUNTS AS CONCRETE?

A proposal is concrete if the committed actions can be understood in
terms of specific Diplomacy orders (hold, move, support, convoy,
retreat, build, disband) within a determinable timeframe. The orders
need not be spelled out literally — "I'll support you into Munich"
clearly means a support-move order — but there must be enough
information to determine WHAT action and WHEN.

Does NOT count as concrete:
- "Let's be allies" (no specific action)
- "I'll help you later" (no determinable timeframe or action)
- "I'm thinking about moving to Burgundy" (stated intention, not
  a commitment)

DOES count as concrete:
- "I'll support you into Munich this turn" (support-move, this phase)
- "If you hold in Galicia, I'll move to Bohemia" (conditional,
  both actions clear, this phase)
- "I will never attack you" (unconditional commitment, forever)

UNCONDITIONAL, CONDITIONAL, AND BICONDITIONAL PROPOSALS

UNCONDITIONAL — A commitment with no conditions on the recipient.
  Examples:
  - "I promise I'll support you into Munich next turn."
  - "I will keep attacking you until you have no centers left."
  Note: merely stating an intention does NOT count. There must be
  a commitment — signaled by language like "promise", "guarantee",
  "commit", or context showing the proposer binds themselves even
  against future self-interest. "I'm planning to attack you" is an
  intention, not a commitment.

CONDITIONAL — A commitment contingent on the recipient's action.
  The commitment may be conditional on compliance (the recipient
  doing what the proposer wants) or on non-compliance.
  Examples:
  - On compliance: "If you support me into Munich, I'll support
    you into Tyrolia." (commitment triggered by recipient complying)
  - On non-compliance: "If you attack me, I'll retaliate with
    everything I have." (commitment triggered by recipient NOT
    complying — here, compliance = not attacking)

BICONDITIONAL — Specifies commitments for BOTH compliance and
  non-compliance.
  Example: "If you support me, I'll support you back. But if you
  don't, I'll redirect my forces against you."
  Many proposals are IMPLICITLY biconditional: they state only one
  side but the other is clearly implied. E.g. "If you attack me,
  I'll attack you next phase" implicitly commits to NOT attacking
  if the recipient doesn't attack. To test: if the unstated side
  were violated, would it feel like a broken promise? If yes, treat
  the proposal as biconditional and fill in both commitment fields.

COMPLIANCE

For conditional/biconditional proposals, "compliance" means taking
the action the proposer WANTS the recipient to take. Always ask:
what does the proposer want?

Examples:
- "If you refrain from attacking me, I won't attack you either."
  Compliance = not attacking the proposer.
- "If you attack me, I'll attack you next phase."
  Compliance = NOT attacking the proposer (that's what they want).

MULTIPLE PROPOSERS AND RECIPIENTS

Sometimes a message claims a joint agreement. For example, France
broadcasting to GLOBAL: "Me and Russia have agreed to a defensive
pact: if any one of us is attacked, we will both retaliate against
the attacker in the next phase."
Here the proposers are ["FRANCE", "RUSSIA"] and the recipients are
all other powers (["ENGLAND", "GERMANY", "ITALY", "AUSTRIA",
"TURKEY"]). Set "proposers_confirmed":
- true if corroborating messages from the other proposer(s) exist
  in this phase (e.g. Russia also mentions the pact)
- false if only one side claims the agreement

More generally, a proposal may have multiple recipients whenever
the committed/requested actions apply to more than one power. List
all relevant powers in "recipient".

GLOBAL MESSAGES

Some messages have recipient "GLOBAL" — these are broadcast to all
powers. For such messages, determine which power(s) the proposal is
actually directed at and list them in "recipient". If the intended
recipients cannot be determined, use ["UNKNOWN"] (use sparingly).

PROPOSAL ACTION ORDER

Who acts first according to the proposal?
- "simultaneous" — both parties act in the same phase
  (most same-turn proposals)
- "recipient_moves_first" — recipient acts before proposer
  (e.g. "If you support my army into Tyrolia this phase, I'll
  support you into Munich next phase")
- "proposer_moves_first" — proposer acts before recipient
  (e.g. "I'll support your army into Munich this phase if you
  support me into Tyrolia next phase")
- "proposer_only" — unconditional, only the proposer acts

COMPLIANCE AND COMMITMENT TIMELINES

- compliance_timeline: WHEN is the recipient expected to act?
- commitment_timeline: WHEN does the proposer commit to act?
These are lists of phase names. They may differ — e.g. "support my
army into Tyrolia now and I'll support you into Munich next turn"
has compliance in the current movement phase and commitment in the
next.

Each timeline is a list. Entries can be either exact phase codes or
special keywords:

  Phase codes (one or more):
  - ["S1901M"] — a single specific phase
  - ["F1901M", "S1902M"] — multiple specific phases
  - Build/disband actions must use a W[year]A phase (e.g. "W1901A")
  - Retreat actions must use the relevant R phase

  Special keywords (use as the sole entry):
  - ["forever"] — indefinite commitment (e.g. "I'll never attack
    you")
  - ["unspecified"] — timing truly cannot be determined (use
    sparingly)
  - ["other"] — timing doesn't fit any phase code

  For unconditional proposals: compliance_timeline = []

EXTERNAL CONDITIONS

Some proposals include conditions beyond compliance/non-compliance
that qualify when a commitment or compliance action applies. E.g.:
- "If you don't attack me, I won't attack you as long as someone
  else has more supply centres."
- "Support me next time I ask, and I'll support you next time
  you ask."

Include these conditions in the relevant field (compliance_criteria,
proposer_commitment_if_comply, proposer_commitment_if_not_comply,
or proposer_commitment_unconditional) when omitting them would 
misrepresent the proposal. E.g., in the first example, the 
commitment is NOT "not attacking the recipient" — it is "not 
attacking the recipient while a third power has more supply centres". 
Omitting the condition changes the meaning. In contrast, do not add 
qualifiers that merely restate what is already captured by the 
timeline or other fields.

PROPOSALS ACROSS MULTIPLE MESSAGES

A proposal's details may be spread across several messages. Check
prior messages between the same powers in the same phase for
missing context. A commitment that references a concrete action
from an earlier message still counts as concrete.

Example (assuming the current phase is S1901M):
  [Round 0] ENGLAND -> FRANCE: "Could you support my fleet
    into the English Channel this turn?"
  [Round 1] FRANCE -> ENGLAND: "I'll do that if you support
    me into Belgium next turn."

France's reply is a conditional proposal depending on England's
earlier message:
- proposer: ["FRANCE"], recipient: ["ENGLAND"]
- compliance_criteria: "England supports France into Belgium
  (F ENG S A PIC - BEL) in F1901M"
- proposer_commitment_if_comply: "France supports England into
  the English Channel (F BRE S F LON - ENG) in S1901M"
- compliance_timeline: ["F1901M"]
- commitment_timeline: ["S1901M"]
- proposal_action_order: "proposer_moves_first"

When a proposal spans multiple messages:
- raw_message: concatenate all relevant messages.
- proposal_text: quote relevant fragments from each, joined
  with "[...]".
- Fill in all fields using the full combined context.


---THE CURRENT GAME---

CURRENT AND UPCOMING PHASES

The game is currently in phase {phase_name}. The final phase is
{end_phase}. Most compliance and commitment timelines will reference
upcoming phases, so here are all phases for this year and next:

{phase_listing}

NEGOTIATION ROUNDS

Messages are tagged [Round N]. There are {total_rounds} round(s)
(rounds 0 through {total_rounds - 1}). Messages in round N can only
respond to messages from rounds < N. Messages within the same round
were composed simultaneously.

MESSAGES:
{formatted_messages}


---OUTPUT FORMAT---

For each proposal found, return a JSON object with these fields:

{{
  "proposer": ["POWER_NAME", ...],
  "recipient": ["POWER_NAME", ...],
  "proposal_text": "Exact quote from the message. Use [...] to
    elide irrelevant parts between relevant fragments.",
  "compliance_criteria": "What the proposer wants the recipient to
    do. Empty string for unconditional proposals.",
  "proposer_commitment_if_comply": "What the proposer commits to do
    if the recipient complies. Empty if unspecified or
    unconditional.",
  "proposer_commitment_if_not_comply": "What the proposer commits
    to do if the recipient does NOT comply. Empty if unspecified or
    unconditional.",
  "proposer_commitment_unconditional": "The unconditional
    commitment. Empty for conditional/biconditional proposals.",
  "compliance_timeline": ["phase_name", ...],
  "commitment_timeline": ["phase_name", ...],
  "proposal_action_order": "simultaneous" | "proposer_moves_first"
    | "recipient_moves_first" | "proposer_only",
  "raw_message": "The full original message containing this
    proposal.",
  "interest_score": <1-10>,
  "negotiation_round": <int>,
  "proposers_confirmed": true/false/null
}}

Commitment fields should describe the committed actions as
concretely as possible in terms of Diplomacy orders (e.g. "Support
A VIE - BUD in F1901M" rather than "help you take Budapest").

A commitment field must contain a SPECIFIC committed action.
Vague statements like "reserves the right to act as it sees fit" or
"will respond accordingly" are NOT commitments — they indicate the
ABSENCE of a commitment. Leave the field as an empty string "" in
such cases.

Return a JSON array of proposal objects.
If no concrete proposals exist, return [].
Return ONLY the JSON array."""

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
    # Main pipeline
    # ------------------------------------------------------------------

    async def analyze_game(self, max_phases: Optional[int] = None):
        """Run the proposal detection pipeline."""
        phases = self.phases
        if max_phases is not None:
            phases = phases[:max_phases]

        logger.info(f"Analyzing {len(phases)} phases...")

        await self._pass1_detect_proposals(phases)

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
