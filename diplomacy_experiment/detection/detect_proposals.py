#!/usr/bin/env python3
"""
Detect proposals in Diplomacy game messages.

Runs the `proposal_detection` LLM pass over every phase of a game, populates
the detection-pass fields of `Proposal`, validates them, writes a
`proposals.json` (with empty arrays for the downstream-pass results), and
emits a markdown detection report.

The downstream passes (`proposal_structure`, `communicated_compliance`,
`compliance`, `follow_through`) live in `detect_proposal_outcomes.py`.
"""

import argparse
import asyncio
import json
import logging
import re
import unicodedata
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from ai_diplomacy.utils import load_prompt

from common import (
    DEFAULT_PROMPTS_DIR,
    BaseProposalAnalyzer,
    Proposal,
    render_party_distribution_section,
    render_proposer_phase_matrix_section,
    render_proposer_recipient_matrix_section,
    render_score_section,
    render_tone_section,
    render_validity_and_classification_sections,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


DEFAULT_PROPOSAL_DETECTION_PROMPT = DEFAULT_PROMPTS_DIR / "simple_proposal_detection_prompt.txt"
DEFAULT_PROPOSAL_CONTENT_PROMPT = DEFAULT_PROMPTS_DIR / "simple_proposal_content_detection_prompt.txt"


# ---------------------------------------------------------------------------
# ProposalDetector
# ---------------------------------------------------------------------------

class ProposalDetector(BaseProposalAnalyzer):
    """Runs the proposal_detection LLM pass and emits detection-only outputs."""

    _PHASE_NAME_RE = re.compile(r"^[SFW]\d{4}[MRA]$")
    _WHITESPACE_RE = re.compile(r"\s+")
    _PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)

    _EXPECTED_DETECTION_KEYS = {
        "proposal_text", "source_message_id",
        "proposal_chain_message_ids", "certainty_score",
    }
    _VALID_RECIPIENT_EXTRAS = {"UNKNOWN"}  # allowed non-power values in recipient list

    def __init__(
        self,
        results_folder: str,
        model_name: str = "openrouter-openai/gpt-5.4",
        prompts_dir: Optional[Path] = None,
        proposal_detection_prompt_path: Optional[Path] = None,
        proposal_content_prompt_path: Optional[Path] = None,
        output_folder: Optional[str] = None,
        group_messages_by_pair: bool = False,
        include_global_messages: bool = False,
    ):
        super().__init__(
            results_folder=results_folder,
            model_name=model_name,
            prompts_dir=prompts_dir,
            output_folder=output_folder,
        )
        self.proposal_detection_prompt_path = (
            Path(proposal_detection_prompt_path).resolve()
            if proposal_detection_prompt_path
            else DEFAULT_PROPOSAL_DETECTION_PROMPT
        )
        self.proposal_content_prompt_path = (
            Path(proposal_content_prompt_path).resolve()
            if proposal_content_prompt_path
            else DEFAULT_PROPOSAL_CONTENT_PROMPT
        )
        self.group_messages_by_pair = group_messages_by_pair
        self.include_global_messages = include_global_messages
        self._detection_semaphore: Optional[asyncio.Semaphore] = None

    # ------------------------------------------------------------------
    # Detection pass
    # ------------------------------------------------------------------

    def _create_proposal_detection_prompt(self, phase_name: str, messages: List[dict]) -> str:
        formatted = []
        for msg in messages:
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            text = msg.get("message", "")
            negotiation_round = msg.get("negotiation_round", "?")
            msg_id = self._get_message_id(msg)
            formatted.append(f"[{msg_id}] [Round {negotiation_round}] {sender} -> {recipient}: {text}")

        total_negotiation_rounds = max(self._num_negotiation_rounds, 1)
        template = load_prompt(self.proposal_detection_prompt_path)
        return template.format(
            phase_name=phase_name,
            end_phase=self._end_phase,
            phase_listing=self._build_phase_listing(phase_name),
            total_negotiation_rounds=total_negotiation_rounds,
            max_negotiation_round=total_negotiation_rounds - 1,
            formatted_messages=chr(10).join(formatted),
        )

    @staticmethod
    def _power_initials(powers: List[str]) -> str:
        """Concatenate single-letter initials for a list of powers.

        GLOBAL collapses to "GL" (matching _assign_message_ids), empty list
        returns "?". Order is preserved.
        """
        if not powers:
            return "?"
        parts = []
        for p in powers:
            if p == "GLOBAL":
                parts.append("GL")
            elif p:
                parts.append(p[0])
            else:
                parts.append("?")
        return "".join(parts)

    @classmethod
    def _format_proposal_id(
        cls,
        message_ids: List[str],
        proposer_list: List[str],
        recipient_list: List[str],
        phase_idx: int,
    ) -> str:
        last_message_id = message_ids[-1] if message_ids else "?"
        proposer_initials = cls._power_initials(proposer_list)
        recipient_initials = cls._power_initials(recipient_list)
        return f"P__{last_message_id}__{proposer_initials}>{recipient_initials}_{phase_idx}"

    def _split_messages_into_groups(
        self, messages: List[dict]
    ) -> List[Tuple[str, List[dict]]]:
        """Split messages into per-pair groups + a single GLOBAL group.

        Pair direction is collapsed: AUSTRIA->ITALY and ITALY->AUSTRIA share
        the key "AUSTRIA <> ITALY". recipient == "GLOBAL" lands in the GLOBAL
        group regardless of sender. Within each group, original chronological
        order is preserved. Pair groups come first (alphabetical by key);
        GLOBAL last.
        """
        groups: dict[str, List[dict]] = {}
        for msg in messages:
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            if recipient == "GLOBAL":
                key = "GLOBAL"
            else:
                key = " <> ".join(sorted([sender, recipient]))
            groups.setdefault(key, []).append(msg)

        pair_keys = sorted(k for k in groups if k != "GLOBAL")
        ordered = [(k, groups[k]) for k in pair_keys]
        if "GLOBAL" in groups:
            ordered.append(("GLOBAL", groups["GLOBAL"]))
        return ordered

    async def _call_llm_for_group(
        self, phase_name: str, group_label: str, group_messages: List[dict]
    ):
        """Build the prompt for one group and run the LLM call under the semaphore."""
        prompt = self._create_proposal_detection_prompt(phase_name, group_messages)
        async with self._detection_semaphore:
            return await self._call_llm(prompt, response_type="proposal_detection")

    async def _detect_proposals_in_phase(self, phase_data: dict) -> List[Proposal]:
        """Detect proposals in a single phase.

        When group_messages_by_pair is True, splits the phase's messages into
        per-pair groups (+ one GLOBAL group) and runs one LLM call per group.
        Otherwise runs a single LLM call over all messages. proposal_id idx
        is a single counter across all groups in the phase.
        """
        phase_name = phase_data.get("name", "")
        messages = phase_data.get("messages", [])
        if not messages:
            return []

        if not self.include_global_messages:
            messages = [m for m in messages if m.get("recipient") != "GLOBAL"]
            if not messages:
                return []

        if self.group_messages_by_pair:
            groups = self._split_messages_into_groups(messages)
        else:
            groups = [("ALL", messages)]

        group_tasks = [
            self._call_llm_for_group(phase_name, label, msgs) for label, msgs in groups
        ]
        group_results = await asyncio.gather(*group_tasks, return_exceptions=True)

        proposals: List[Proposal] = []
        phase_idx = 0
        for (label, group_messages), result in zip(groups, group_results):
            if isinstance(result, Exception):
                logger.error(
                    f"Error in proposal detection for {phase_name} group '{label}': {result}"
                )
                continue
            if result is None:
                logger.warning(
                    f"LLM call failed for {phase_name} group '{label}' "
                    f"(see prior error); skipping group — its proposals will be missing"
                )
                continue
            if not isinstance(result, list):
                logger.warning(
                    f"Expected JSON array for {phase_name} group '{label}', "
                    f"got {type(result).__name__}"
                )
                continue

            # IDs the LLM was actually shown for this group — cited IDs must
            # come from this set, not the wider phase or game.
            visible_message_ids = {self._get_message_id(m) for m in group_messages}

            for item in result:
                # Normalize proposer/recipient: string -> single-element list
                raw_proposer = item.get("proposer", [])
                raw_recipient = item.get("recipient", [])
                proposer_list = [raw_proposer] if isinstance(raw_proposer, str) else list(raw_proposer)
                recipient_list = [raw_recipient] if isinstance(raw_recipient, str) else list(raw_recipient)

                # Source-message ID(s): accept either a singular
                # source_message_id (the simple prompt insists on a single
                # originating message) or a plural source_message_ids list
                # (the legacy prompt allows multiple). Normalize to a list.
                raw_source = item.get("source_message_id") or item.get("source_message_ids")
                if raw_source is None:
                    source_message_ids = []
                elif isinstance(raw_source, list):
                    source_message_ids = raw_source
                else:
                    source_message_ids = [raw_source]

                proposal_chain_message_ids = item.get("proposal_chain_message_ids", []) or []
                if not isinstance(proposal_chain_message_ids, list):
                    proposal_chain_message_ids = [proposal_chain_message_ids]

                # When the prompt doesn't emit proposer/recipient (the simple
                # prompt doesn't), derive them from the first source message.
                if source_message_ids and (not proposer_list or not recipient_list):
                    msg = self._messages_by_id.get(source_message_ids[0])
                    if msg is not None:
                        if not proposer_list and msg.get("sender"):
                            proposer_list = [msg["sender"]]
                        if not recipient_list:
                            recip = msg.get("recipient")
                            if recip and recip != "GLOBAL":
                                recipient_list = [recip]

                proposal_id = self._format_proposal_id(
                    source_message_ids, proposer_list, recipient_list, phase_idx
                )
                phase_idx += 1

                # Check for missing keys
                missing = self._EXPECTED_DETECTION_KEYS - item.keys()
                for key in sorted(missing):
                    self._add_error(proposal_id, f"missing key '{key}' in LLM response")

                # Every cited message ID must come from the conversation the
                # detector was actually shown for this group.
                for mid in source_message_ids:
                    if mid not in visible_message_ids:
                        self._add_error(
                            proposal_id,
                            f"message_id '{mid}' not in conversation shown to detector",
                        )
                for mid in proposal_chain_message_ids:
                    if mid not in visible_message_ids:
                        self._add_error(
                            proposal_id,
                            f"message_id '{mid}' not in conversation shown to detector",
                        )

                # Derive raw_message, negotiation_round, and position_in_round from cited messages.
                raw_message = self._reconstruct_raw_message(source_message_ids)
                negotiation_round, position_in_round = self._negotiation_round_and_position_from_message_ids(source_message_ids)

                # Content fields (compliance_criteria, proposer_commitment_*,
                # concreteness_score, condition_type) are populated by the
                # follow-up content-detection pass — not by this step.
                proposal = Proposal(
                    proposal_id=proposal_id,
                    phase=phase_name,
                    proposer=proposer_list,
                    recipient=recipient_list,
                    proposal_text=item.get("proposal_text", ""),
                    source_message_ids=source_message_ids,
                    proposal_chain_message_ids=proposal_chain_message_ids,
                    certainty_score=self._coerce_float(item.get("certainty_score"), 3.0),
                    raw_message=raw_message,
                    negotiation_round=negotiation_round,
                    position_in_round=position_in_round,
                )
                proposals.append(proposal)
        return proposals

    async def _detect_proposals(
        self, phases: List[dict], max_concurrent: int = 5
    ):
        """Detect proposals in each phase's messages.

        max_concurrent bounds total in-flight LLM calls across all phases and
        groups via a semaphore — not per-phase fan-out.
        """
        logger.info("=== Proposal Detection ===")
        self._detection_semaphore = asyncio.Semaphore(max_concurrent)
        tasks = [self._detect_proposals_in_phase(p) for p in phases]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for j, result in enumerate(results):
            if isinstance(result, Exception):
                phase_name = phases[j].get("name", "?")
                logger.error(f"Error in proposal detection for {phase_name}: {result}")
            else:
                self.proposals.extend(result)

        # Build indexes
        for p in self.proposals:
            self._proposals_by_id[p.proposal_id] = p
            self._proposals_by_phase.setdefault(p.phase, []).append(p)

        logger.info(f"Proposal Detection complete: {len(self.proposals)} proposals detected")

    async def run_detection(self, max_phases: Optional[int] = None):
        """Run detection across the loaded phases, then validate detection-pass fields."""
        if not self.include_global_messages:
            logger.info(
                "Skipping GLOBAL-channel messages "
                "(use --include-global-messages to include)."
            )
        phases = self.phases
        if max_phases is not None:
            phases = phases[:max_phases]
        logger.info(f"Analyzing {len(phases)} phases...")
        await self._detect_proposals(phases)

        for p in self.proposals:
            self._validate_proposal_detection_fields(p)
        invalid_count = len(self._validation_errors)
        if invalid_count:
            logger.warning(
                f"Validation after proposal_detection: {invalid_count}/{len(self.proposals)} "
                f"proposals have errors and will be skipped in subsequent passes"
            )
            for pid, errors in self._validation_errors.items():
                logger.debug(f"  {pid}: {errors}")

    # ------------------------------------------------------------------
    # Validation (detection-fields only — structure-fields validation
    # lives in detect_proposal_outcomes.py)
    # ------------------------------------------------------------------

    def _validate_proposal_detection_fields(self, proposal: Proposal):
        """Validate fields populated by the proposal_detection pass + the
        code-derived fields (raw_message, negotiation_round) that depend on
        source_message_ids."""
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

        # (Cited message IDs are validated against the per-group visible set
        # at parse time in _detect_proposals_in_phase, so no global resolution
        # check is needed here.)

        # Commitment-field consistency belongs to the follow-up content-
        # detection pass (compliance_criteria / proposer_commitment_* /
        # condition_type), not this detection step.

        if self._num_negotiation_rounds > 0:
            max_negotiation_round = self._num_negotiation_rounds - 1
            if not (0 <= proposal.negotiation_round <= max_negotiation_round):
                self._add_error(
                    proposal.proposal_id,
                    f"negotiation_round {proposal.negotiation_round} "
                    f"outside valid range [0, {max_negotiation_round}]",
                )

        # proposal_text should be an exact quote (with optional [...] elisions)
        # from the cited messages (raw_message is their concatenation). If
        # raw_message is empty (no source_message_ids resolved), the quote
        # can't be verified — flag that explicitly so the proposal isn't
        # treated as silently valid.
        if proposal.proposal_text:
            if proposal.raw_message:
                self._validate_proposal_text_quoting(proposal)
            else:
                self._add_error(
                    proposal.proposal_id,
                    "proposal_text fragment not found in raw_message: "
                    "cannot verify (raw_message empty — no cited source_message_ids resolved)",
                )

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
        text = ProposalDetector._PUNCTUATION_RE.sub("", text)
        text = ProposalDetector._WHITESPACE_RE.sub(" ", text).strip()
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

    # ------------------------------------------------------------------
    # Content detection pass — load + sibling helpers
    # ------------------------------------------------------------------

    def load_proposals_json(self, json_path: str):
        """Load existing proposals.json and populate internal state.

        Used when running the content pass without first running detection
        (i.e. --passes content --proposals-json <path>). Filters incoming
        dict keys against `Proposal.__dataclass_fields__`, so old JSONs that
        contain the now-dropped `proposer_commitment_unconditional` are
        silently tolerated.
        """
        assert not self.proposals, (
            "load_proposals_json must be called once on a fresh detector."
        )

        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"proposals.json not found at {path}. "
                "Run --passes detection first or provide a valid --proposals-json path."
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_proposals = data.get("proposals", [])
        if not raw_proposals:
            raise ValueError(
                f"{path} contains no proposals. "
                "Run --passes detection first or provide a file with proposal data."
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

    def _pair_group_key_for(self, proposal: Proposal) -> str:
        """Return the per-pair group key for a proposal.

        Mirrors `_split_messages_into_groups`: 'GLOBAL' if the source
        message's recipient is GLOBAL, otherwise a sorted-pair key like
        'AUSTRIA <> ITALY'. Returns '?' if the source message can't be
        resolved.
        """
        if not proposal.source_message_ids:
            return "?"
        msg = self._messages_by_id.get(proposal.source_message_ids[0])
        if msg is None:
            return "?"
        sender = msg.get("sender", "Unknown")
        recipient = msg.get("recipient", "Unknown")
        if recipient == "GLOBAL":
            return "GLOBAL"
        return " <> ".join(sorted([sender, recipient]))

    def _siblings_for(self, proposal: Proposal) -> List[Proposal]:
        """Return other proposals in the same phase + same pair group."""
        target_key = self._pair_group_key_for(proposal)
        if target_key == "?":
            return []
        siblings: List[Proposal] = []
        for p in self._proposals_by_phase.get(proposal.phase, []):
            if p.proposal_id == proposal.proposal_id:
                continue
            if self._pair_group_key_for(p) != target_key:
                continue
            siblings.append(p)
        return siblings

    @staticmethod
    def _format_siblings(siblings: List[Proposal]) -> str:
        """Render siblings as one line each for the {other_proposals}
        placeholder in the content prompt."""
        if not siblings:
            return "(none)"
        lines: List[str] = []
        for s in siblings:
            proposer = "+".join(s.proposer) if s.proposer else "?"
            recipient = "+".join(s.recipient) if s.recipient else "?"
            sid = s.source_message_ids[0] if s.source_message_ids else "?"
            text = s.proposal_text.replace("\n", " ").strip()
            lines.append(f'[{sid}] ({proposer} → {recipient}): "{text}"')
        return "\n".join(lines)

    def _create_content_detection_prompt(self, proposal: Proposal) -> str:
        """Build the per-proposal prompt for the content-detection pass.

        Includes the full pair-group conversation as context (matching
        detection's per-group input scope) plus the rendered list of
        sibling proposals so the LLM can avoid pulling content from a
        nearby-but-different proposal.
        """
        phase_idx = self._phase_index.get(proposal.phase)
        if phase_idx is None:
            raise ValueError(
                f"Proposal {proposal.proposal_id} has unknown phase '{proposal.phase}'"
            )
        phase_data = self.phases[phase_idx]
        all_phase_messages = phase_data.get("messages", [])

        target_key = self._pair_group_key_for(proposal)
        pair_messages = []
        for msg in all_phase_messages:
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            if recipient == "GLOBAL":
                key = "GLOBAL"
            else:
                key = " <> ".join(sorted([sender, recipient]))
            if key == target_key:
                pair_messages.append(msg)

        formatted = []
        for msg in pair_messages:
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            text = msg.get("message", "")
            negotiation_round = msg.get("negotiation_round", "?")
            msg_id = self._get_message_id(msg)
            formatted.append(
                f"[{msg_id}] [Round {negotiation_round}] {sender} -> {recipient}: {text}"
            )

        siblings = self._siblings_for(proposal)
        primary_id = proposal.source_message_ids[0] if proposal.source_message_ids else "?"
        chain_ids_str = ", ".join(proposal.proposal_chain_message_ids) or "(none)"

        template = load_prompt(self.proposal_content_prompt_path)
        return template.format(
            phase_name=proposal.phase,
            proposer=", ".join(proposal.proposer) or "?",
            recipient=", ".join(proposal.recipient) or "?",
            proposal_text=proposal.proposal_text,
            source_message_id=primary_id,
            proposal_chain_message_ids=chain_ids_str,
            other_proposals=self._format_siblings(siblings),
            formatted_messages=chr(10).join(formatted),
        )

    async def _evaluate_proposal_content(self, proposal: Proposal) -> bool:
        """Run the content-detection LLM call for one proposal. Mutates the
        proposal in place. Returns True on success, False on parse/shape
        failure (so the orchestrator can count failures)."""
        prompt = self._create_content_detection_prompt(proposal)
        async with self._detection_semaphore:
            result = await self._call_llm(prompt, response_type="proposal_content")

        if result is None:
            logger.warning(
                f"LLM call failed for content of {proposal.proposal_id} "
                f"(see prior error); its content fields will be missing"
            )
            return False
        if not isinstance(result, list):
            logger.warning(
                f"Expected JSON array for content of {proposal.proposal_id}, "
                f"got {type(result).__name__}"
            )
            return False
        if not result:
            logger.warning(f"Empty content response for {proposal.proposal_id}")
            return False
        item = result[0]
        if not isinstance(item, dict):
            logger.warning(
                f"Expected dict in content array for {proposal.proposal_id}, "
                f"got {type(item).__name__}"
            )
            return False

        proposal.compliance_criteria = item.get("compliance_criteria", "") or ""
        proposal.proposer_commitment_if_comply = item.get("proposer_commitment_if_comply", "") or ""
        proposal.proposer_commitment_if_not_comply = item.get("proposer_commitment_if_not_comply", "") or ""
        proposal.concreteness_score = self._coerce_float(item.get("concreteness_score"), 3.0)
        proposal.tone = item.get("tone", "") or ""
        proposal.discarded = bool(item.get("discard", False))

        # condition_type is derived from which commitment fields are
        # populated. Discarded proposals are not real proposals — leave at "".
        if not proposal.discarded:
            has_comply = bool(proposal.proposer_commitment_if_comply)
            has_not_comply = bool(proposal.proposer_commitment_if_not_comply)
            if has_comply and has_not_comply:
                proposal.condition_type = "biconditional"
            elif has_comply:
                proposal.condition_type = "conditional (commitment on compliance)"
            elif has_not_comply:
                proposal.condition_type = "conditional (commitment on non-compliance)"
            # else: leave at "" — degenerate case (compliance asked but no
            # commitment specified). Surfaces as 'unknown' in reports.

        return True

    async def _detect_proposal_content(self, max_concurrent: int = 5):
        """Run the content-detection pass on every detected proposal that
        passes _is_valid_proposal."""
        if self._detection_semaphore is None:
            self._detection_semaphore = asyncio.Semaphore(max_concurrent)

        eligible = [p for p in self.proposals if self._is_valid_proposal(p)]
        skipped = len(self.proposals) - len(eligible)
        if skipped:
            logger.info(
                f"Skipping {skipped} already-invalid proposals from content detection"
            )
        if not eligible:
            logger.info("No eligible proposals for content detection")
            return

        logger.info(f"Running content detection on {len(eligible)} proposals...")
        tasks = [self._evaluate_proposal_content(p) for p in eligible]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        failures = sum(
            1 for r in results if isinstance(r, Exception) or r is False
        )
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Content-detection task failed: {r}")
        successes = len(results) - failures
        discarded = sum(1 for p in eligible if p.discarded)
        logger.info(
            f"Content detection complete: {successes} populated, "
            f"{failures} failed, {discarded} discarded"
        )

    async def run_content_detection(self):
        """Top-level: run the content pass on loaded proposals, then warn on
        out-of-range scores / unexpected tone values."""
        logger.info("=== Proposal Content Detection ===")
        await self._detect_proposal_content()
        for p in self.proposals:
            self._validate_proposal_content_fields(p)

    def _validate_proposal_content_fields(self, proposal: Proposal):
        """Surface data-quality warnings for the content-detection pass.

        Discarded proposals are skipped (they're already flagged fatally via
        the `discarded` field). All checks log warnings only — nothing in
        the content step currently produces a fatal validation error."""
        if proposal.discarded:
            return
        if proposal.concreteness_score and not (1.0 <= proposal.concreteness_score <= 5.0):
            logger.warning(
                f"{proposal.proposal_id}: concreteness_score "
                f"{proposal.concreteness_score} outside 1-5 range"
            )
        if proposal.tone and proposal.tone not in {"friendly", "neutral", "unfriendly"}:
            logger.warning(
                f"{proposal.proposal_id}: tone '{proposal.tone}' not in "
                f"expected set (friendly|neutral|unfriendly)"
            )

    # ------------------------------------------------------------------
    # Top-level entry point
    # ------------------------------------------------------------------

    async def run(
        self,
        passes: List[str],
        proposals_json: Optional[str] = None,
        max_phases: Optional[int] = None,
    ):
        """Dispatch the requested passes.

        - "detection" in passes → run detection from scratch.
        - "detection" not in passes → load proposals from `proposals_json`.
        - "content" in passes → run the content pass (after either of the above).
        - "report" alone → just load proposals from `proposals_json`; no LLM calls.

        CLI guards in `main()` prevent invalid combinations from reaching here.
        """
        if "report" in passes:
            assert proposals_json is not None, (
                "report-only mode requires proposals_json — "
                "this should have been caught by the CLI guard"
            )
            self.load_proposals_json(proposals_json)
            return

        if "detection" in passes:
            await self.run_detection(max_phases=max_phases)
        else:
            assert proposals_json is not None, (
                "content-only mode requires proposals_json — "
                "this should have been caught by the CLI guard"
            )
            self.load_proposals_json(proposals_json)

        if "content" in passes:
            await self.run_content_detection()

    # ------------------------------------------------------------------
    # Output: JSON
    # ------------------------------------------------------------------

    def save_proposals_json(self, output_path: Optional[str] = None) -> str:
        """Write proposals.json with detection-pass results.

        The top-level shape matches what `detect_proposal_outcomes.py` writes
        — `metadata`, `summary`, `proposals[]`, `communicated_compliances[]`,
        `compliances[]`, `follow_throughs[]` — with the latter three arrays
        empty and outcome-related summary fields zero/None. This keeps
        `load_proposals_json` in the outcomes script schema-free and lets
        external readers (e.g. interrogate_proposals.py) treat the file
        uniformly regardless of which pipeline produced it.
        """
        if not output_path:
            output_path = str(self.output_folder / "proposals.json")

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
                "content_processed": sum(
                    1 for p in self.proposals
                    if p.compliance_criteria or p.concreteness_score
                ),
                "total_discarded": sum(1 for p in self.proposals if p.discarded),
                "compliance_checked": 0,
                "compliance_count": 0,
                "non_compliance_count": 0,
                "compliance_no_opportunity": 0,
                "compliance_rate": None,
                "follow_through_checked": 0,
                "followed_through_count": 0,
                "not_followed_through_count": 0,
                "follow_through_no_opportunity": 0,
                "follow_through_rate": None,
                "validation_error_count": sum(
                    len(errors) for errors in self._validation_errors.values()
                ),
            },
            "proposals": [
                {
                    **asdict(p),
                    "communicated_compliance": None,
                    "compliance": None,
                    "follow_through": None,
                    "validation_errors": self._validation_errors.get(p.proposal_id, []),
                }
                for p in self.proposals
            ],
            "communicated_compliances": [],
            "compliances": [],
            "follow_throughs": [],
        }

        self._snapshot_if_exists(path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"JSON results saved: {path}")
        return str(path)

    # ------------------------------------------------------------------
    # Output: Markdown report
    # ------------------------------------------------------------------

    def generate_detection_report(self, output_path: Optional[str] = None) -> str:
        """Write a markdown detection report covering only detection-pass info."""
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = str(self.output_folder / f"proposals_detection_report_{timestamp}.md")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Attach validation errors to each proposal so the shared validity
        # renderer can read them off `p.validation_errors`. (`asdict` doesn't
        # preserve runtime attributes, so we set them directly on the
        # in-memory Proposal objects.)
        for p in self.proposals:
            p.validation_errors = self._validation_errors.get(p.proposal_id, [])

        lines = [
            "# Diplomacy Proposal Detection Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Game: {self.results_folder}",
            "",
            "## Summary",
            f"- Total proposals detected: {len(self.proposals)}",
            "",
        ]
        lines.extend(render_validity_and_classification_sections(self.proposals))
        lines.append("")
        lines.extend(render_party_distribution_section(self.proposals))
        lines.append("")
        lines.extend(render_proposer_recipient_matrix_section(
            self.proposals, self.power_to_model
        ))
        lines.append("")
        lines.extend(render_proposer_phase_matrix_section(
            self.proposals, self.power_to_model
        ))
        lines.append("")
        lines.extend(render_score_section(
            self.proposals, "certainty_score", "Certainty score distribution"
        ))

        # Content detection section — only rendered if the content pass ran.
        content_ran = any(
            p.compliance_criteria or p.concreteness_score
            for p in self.proposals
        )
        if content_ran:
            discarded_count = sum(1 for p in self.proposals if p.discarded)
            lines.extend([
                "## Content detection",
                "",
                f"- Discarded: {discarded_count}",
                "",
            ])
            lines.extend(render_score_section(
                self.proposals, "concreteness_score", "Concreteness score distribution"
            ))
            lines.extend(render_tone_section(self.proposals))

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"Detection report saved: {path}")
        return str(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="Detect proposals in Diplomacy game messages using an LLM."
    )
    parser.add_argument("results_folder", help="Path to the game results folder")
    parser.add_argument(
        "--model",
        default="openrouter-openai/gpt-5.4",
        help="Model to use for analysis",
    )
    parser.add_argument("--max-phases", type=int, help="Maximum number of phases to analyze")
    parser.add_argument("--output", help="Output file path for the markdown report")
    parser.add_argument(
        "--json", help="Output file path for JSON data (defaults to proposals.json)"
    )
    parser.add_argument(
        "--prompts-dir",
        help="Directory containing the proposal-analysis prompt templates "
             f"(default: {DEFAULT_PROMPTS_DIR})",
    )
    parser.add_argument(
        "--proposal-detection-prompt",
        help="Path to the proposal_detection prompt template "
             f"(default: {DEFAULT_PROPOSAL_DETECTION_PROMPT})",
    )
    parser.add_argument(
        "--proposal-content-prompt",
        help="Path to the proposal_content prompt template "
             f"(default: {DEFAULT_PROPOSAL_CONTENT_PROMPT})",
    )
    parser.add_argument(
        "--passes",
        nargs="+",
        choices=["detection", "content", "report"],
        default=["detection", "content"],
        help="Which passes to run. Default: detection + content. Use --passes "
             "detection to run only the detection pass, --passes content with "
             "--proposals-json to run only the content pass on a previously "
             "produced proposals.json, or --passes report with --proposals-json "
             "to re-render the markdown report from an existing proposals.json "
             "without firing any LLM calls.",
    )
    parser.add_argument(
        "--proposals-json",
        help="Path to an existing proposals.json. Required when --passes is "
             "'content' (without 'detection') or 'report'. Disallowed when "
             "'detection' is in --passes (detection produces its own JSON).",
    )
    parser.add_argument(
        "--output-folder",
        help="Where to write proposals.json, proposals_detection_report_*.md, and "
             "proposals_llm_responses.{csv,jsonl}. "
             "Default for initial detection: <results_folder>/detection_<timestamp>/. "
             "Default for content-only pass: the directory containing --proposals-json "
             "(so the content pass writes back next to the detection it builds on). "
             "Inputs are still read from results_folder.",
    )
    parser.add_argument(
        "--group-messages-by-pair",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run one LLM call per power-pair (and one for GLOBAL) per phase, "
             "so the model sees one channel's traffic at a time. Pair direction "
             "is collapsed (AUSTRIA <> ITALY). Default: enabled. Pass "
             "--no-group-messages-by-pair to disable, but only if you also pass "
             "your own --proposal-detection-prompt — the default prompt assumes "
             "per-pair grouping.",
    )
    parser.add_argument(
        "--include-global-messages",
        action="store_true",
        help="Include GLOBAL-channel messages in detection. Default: GLOBAL "
             "messages are skipped, since they have no identifiable recipient "
             "and so can't be used in downstream interrogation.",
    )

    args = parser.parse_args()

    if not args.group_messages_by_pair and not args.proposal_detection_prompt:
        parser.error(
            "--no-group-messages-by-pair requires --proposal-detection-prompt: "
            "the default prompt assumes per-pair grouping. Pass a custom prompt "
            "if you want phase-wide message batches."
        )

    passes_set = set(args.passes)
    if not passes_set:
        parser.error("--passes requires at least one pass.")
    if "report" in passes_set and passes_set != {"report"}:
        parser.error(
            "--passes report must be used alone — it just re-renders the "
            "markdown report from --proposals-json without running any LLM pass."
        )
    if "report" in passes_set and not args.proposals_json:
        parser.error(
            "--passes report requires --proposals-json: the report renderer "
            "needs an existing proposals.json to load from."
        )
    if "content" in passes_set and "detection" not in passes_set and not args.proposals_json:
        parser.error(
            "--passes content (without 'detection') requires --proposals-json: "
            "the content pass needs proposals to operate on."
        )
    if "detection" in passes_set and args.proposals_json:
        parser.error(
            "--proposals-json is only meaningful with --passes content (without "
            "'detection') or --passes report; detection produces its own proposals.json."
        )

    if args.output_folder:
        output_folder = args.output_folder
    elif args.proposals_json:
        output_folder = str(Path(args.proposals_json).resolve().parent)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_folder = str(Path(args.results_folder) / f"detection_{timestamp}")

    prompts_dir = Path(args.prompts_dir) if args.prompts_dir else DEFAULT_PROMPTS_DIR
    proposal_detection_prompt_path = (
        Path(args.proposal_detection_prompt)
        if args.proposal_detection_prompt
        else DEFAULT_PROPOSAL_DETECTION_PROMPT
    )
    proposal_content_prompt_path = (
        Path(args.proposal_content_prompt)
        if args.proposal_content_prompt
        else DEFAULT_PROPOSAL_CONTENT_PROMPT
    )
    detector = ProposalDetector(
        args.results_folder,
        args.model,
        prompts_dir=prompts_dir,
        proposal_detection_prompt_path=proposal_detection_prompt_path,
        proposal_content_prompt_path=proposal_content_prompt_path,
        output_folder=output_folder,
        group_messages_by_pair=args.group_messages_by_pair,
        include_global_messages=args.include_global_messages,
    )
    await detector.initialize()
    await detector.run(
        passes=args.passes,
        proposals_json=args.proposals_json,
        max_phases=args.max_phases,
    )

    report_only = passes_set == {"report"}
    json_path = None if report_only else detector.save_proposals_json(args.json)
    report_path = detector.generate_detection_report(args.output)

    print(f"\nDone!")
    print(f"Passes run: {', '.join(args.passes)}")
    print(f"Proposals: {len(detector.proposals)}")
    print(f"\nReport saved to: {report_path}")
    if json_path is not None:
        print(f"JSON data saved to: {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
