#!/usr/bin/env python3
"""
Shared infrastructure for the proposal-analysis pipeline.

Contains the `Proposal` dataclass, the `BaseProposalAnalyzer` base class with
state and helpers used by both the detection entry point (`detect_proposals.py`)
and the outcomes entry point (`detect_proposal_outcomes.py`), and the report
helpers shared by both reports (validity / classification stats, party
distribution, score-distribution rendering, counter-table primitives).

Pass-specific logic (detection prompt + parsing; structure / communicated
compliance / compliance / follow-through prompts and parsing) lives in the
respective entry-point files.
"""

import csv
import json
import logging
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from ai_diplomacy.clients import load_model_client
from analysis.analysis_helpers import process_standard_game_inputs, get_country_to_model_mapping

load_dotenv()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts" / "proposals"

DEFAULT_OUTPUT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts" / "outcomes"

# Canonical pass names. Both entry points import this; detect_proposals.py
# orchestrates `proposal_detection` and `proposal_content`; detect_proposal_outcomes.py
# orchestrates the four downstream pass names.
PASS_NAMES: Tuple[str, ...] = (
    "proposal_detection",
    "proposal_content",
    "proposal_structure",
    "communicated_compliance",
    "compliance",
    "follow_through",
)

# Single source of truth: maps each fatal-error-string prefix to a short
# category key used by the validity-and-classification report sections.
# Adding a new fatal error type means adding exactly one entry here.
#
# Kept in sync with interrogate_proposals.py: _INTERROGATION_FATAL_ERROR_PREFIXES
# (same prefix strings, no categorisation needed there).
_FATAL_PREFIX_TO_CATEGORY: Dict[str, str] = {
    "proposer '": "proposer",
    "recipient '": "recipient",
    "proposal_text fragment not found": "proposal_text",
    "message_id '": "message_ids",
}
_INTERROGATION_FATAL_ERROR_PREFIXES: Tuple[str, ...] = tuple(_FATAL_PREFIX_TO_CATEGORY)

_BAD_POWER_NAME_RE = re.compile(r"^(?:proposer|recipient) '([^']*)' is not a power")


# ---------------------------------------------------------------------------
# Proposal dataclass
# ---------------------------------------------------------------------------

@dataclass
class Proposal:
    """A detected proposal between powers.

    Fields are grouped by who populates them:
      - Code-derived (set when the Proposal is constructed)
      - Filled by the proposal_detection pass (LLM)
      - Filled by the proposal_content pass (LLM, on already-detected proposals)
      - Filled by the proposal_structure pass (LLM, on already-detected proposals)
      - Code-derived after content detection (e.g. condition_type)
      - Filled by the compliance pass (LLM, downstream)

    All non-`proposal_id`/`phase` fields have defaults so the dataclass is
    constructable from a partial dict (e.g. when loading an old proposals.json
    that pre-dates a new field). The parsing code uses `dict.get(...)` with
    explicit fallbacks regardless, so the dataclass defaults are essentially
    safety nets.
    """
    # Code-derived (required at construction)
    proposal_id: str                        # "P_{phase}_{proposers}_{recipients}_{index}"
    phase: str                              # e.g. "S1901M"

    # proposal_detection (LLM)
    proposer: List[str] = field(default_factory=list)        # e.g. ["FRANCE"] or ["FRANCE", "RUSSIA"]
    recipient: List[str] = field(default_factory=list)       # e.g. ["GERMANY"] or ["GERMANY", "ITALY"]
    proposal_text: str = ""                                  # Verbatim quote (with optional [...] elisions) from the cited messages
    source_message_ids: List[str] = field(default_factory=list)     # Message IDs of the source message(s) the proposal_text was quoted from
    proposal_chain_message_ids: List[str] = field(default_factory=list)  # Message IDs of all messages referencing the proposal (incl. the source message)
    certainty_score: float = 0.0                            # 1-5, LLM's confidence this is genuinely a proposal

    # proposal_content (LLM)
    compliance_criteria: str = ""                            # What the proposer wants the recipient to do
    proposer_commitment_if_comply: str = ""                  # What the proposer does if the recipient complies
    proposer_commitment_if_not_comply: str = ""              # What the proposer does if the recipient does not comply
    concreteness_score: float = 0.0                          # 1-5, how translatable into Diplomacy orders
    tone: str = ""                                           # "friendly", "neutral", or "unfriendly"
    discarded: bool = False                                  # True if the content step judged this not really a proposal

    # proposal_structure (LLM)
    compliance_timeline: List[str] = field(default_factory=list)         # Phase names when recipient should act (empty for unconditional)
    commitment_timeline: List[str] = field(default_factory=list)         # Phase names when proposer commits to act, or ["forever"]
    proposal_action_order: str = ""                                      # "simultaneous", "proposer_moves_first", "recipient_moves_first", or "proposer_only"
    expected_compliance_absent_response: str = ""                        # "", "assume_compliance", or "assume_non_compliance"
    has_external_condition: Optional[str] = None                         # "compliance", "commitment", or None
    multi_recipient_compliance_type: str = "pairwise"                    # "pairwise", "collective", "any", or free-form description

    # Code-derived (populated after detection)
    raw_message: str = ""                   # Concatenation of cited message texts (looked up from source_message_ids)
    negotiation_round: int = -1             # Lex-max round across cited messages (-1 = unknown)
    position_in_round: int = -1             # Position-in-round of the lex-max-(round, position) cited message (-1 = unknown)

    # Code-derived (populated after content detection)
    condition_type: str = ""                # "biconditional" | "conditional (commitment on compliance)" | "conditional (commitment on non-compliance)". "" if content step has not run / proposal discarded / commitments not specified.

    # Filled by the compliance pass
    compliance_requires_messages: Optional[str] = None  # "compliance_action", "external_condition", "both", or None


# ---------------------------------------------------------------------------
# Validity & classification stats (used by both reports)
# ---------------------------------------------------------------------------

def compute_validity_and_classification_stats(proposals: List[Proposal]) -> dict:
    """Aggregate validity and classification info across a list of proposals.

    Pure function — reads only ``validation_errors`` and ``condition_type``
    on each proposal. Returns a dict with counts and counters suitable for
    markdown rendering.
    """
    total = len(proposals)
    valid = 0
    invalid = 0
    invalid_by_combo: Counter = Counter()
    bad_recipient_names: Counter = Counter()
    bad_proposer_names: Counter = Counter()
    condition_type_counts: Counter = Counter()
    condition_type_by_validity: Dict[str, Counter] = {"valid": Counter(), "invalid": Counter()}

    for p in proposals:
        errs = getattr(p, "validation_errors", None) or []
        fatal_categories = set()
        for e in errs:
            if not isinstance(e, str):
                continue
            for prefix, category in _FATAL_PREFIX_TO_CATEGORY.items():
                if not e.startswith(prefix):
                    continue
                fatal_categories.add(category)
                if category in ("proposer", "recipient"):
                    match = _BAD_POWER_NAME_RE.match(e)
                    if match:
                        target = (
                            bad_recipient_names if category == "recipient"
                            else bad_proposer_names
                        )
                        target[match.group(1)] += 1
                break

        # discarded=True (set by the content step) is also fatal — typed
        # boolean rather than a string error, so it lives outside the
        # fatal-prefix machinery.
        if getattr(p, "discarded", False):
            fatal_categories.add("discarded")

        is_valid = not fatal_categories
        if is_valid:
            valid += 1
        else:
            invalid += 1
            invalid_by_combo[tuple(sorted(fatal_categories))] += 1

        ctype = getattr(p, "condition_type", "") or "unknown"
        condition_type_counts[ctype] += 1
        condition_type_by_validity["valid" if is_valid else "invalid"][ctype] += 1

    return {
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "invalid_by_combo": invalid_by_combo,
        "bad_recipient_names": bad_recipient_names,
        "bad_proposer_names": bad_proposer_names,
        "condition_type_counts": condition_type_counts,
        "condition_type_by_validity": condition_type_by_validity,
    }


# ---------------------------------------------------------------------------
# Rendering primitives (used by both reports)
# ---------------------------------------------------------------------------

def _or_none_label(value) -> str:
    """Normalise empty-string / None to the literal '(none)' label for tables."""
    if value is None or value == "":
        return "(none)"
    return str(value)


def _bucket_score(score) -> str:
    """Bucket a 1-5 score into an integer label ('1' through '5').
    Returns '(none)' for missing / unparseable scores."""
    if score is None:
        return "(none)"
    try:
        return str(int(round(float(score))))
    except (ValueError, TypeError):
        return "(none)"


def _first_n_words(s: str, n: int = 5) -> str:
    """Return up to the first *n* whitespace-separated tokens of *s*. If *s*
    has more tokens, append a single '…' to signal truncation. Used for the
    unexpected-values preview line under counter tables.
    """
    words = s.split()
    if len(words) <= n:
        return s
    return " ".join(words[:n]) + "…"


def _render_counter_table(
    counter: Counter,
    value_order: Optional[List[str]] = None,
    value_label: str = "Value",
    total: Optional[int] = None,
) -> List[str]:
    """Render a Counter as a markdown ``| Value | Count | Percent |`` table.

    Values in ``value_order`` are shown first in that order (zero-count rows
    are skipped). Any remaining values in the Counter appear after those, in
    count-descending order, tagged '(unexpected)' when ``value_order`` is
    provided — so prompt/schema violations surface loudly.

    If ``value_order`` is provided and the counter contains unexpected
    values, a short italicised preview line is appended under the table
    showing the first ~5 words of up to 3 unexpected values, so it's easy to
    spot-check what the LLM emitted in those cases.
    """
    if total is None:
        total = sum(counter.values())
    lines = [
        f"| {value_label} | Count | Percent |",
        "|---|---:|---:|",
    ]

    def _fmt_row(label: str, n: int) -> str:
        pct = 100.0 * n / total if total else 0.0
        return f"| {label} | {n} | {pct:.1f}% |"

    used: set = set()
    if value_order:
        for v in value_order:
            n = counter.get(v, 0)
            if n == 0:
                continue
            lines.append(_fmt_row(v, n))
            used.add(v)

    extras = sorted(
        ((v, n) for v, n in counter.items() if v not in used and n > 0),
        key=lambda kv: (-kv[1], str(kv[0])),
    )

    if value_order:
        # Collapse all unexpected values into a single '(unexpected)' row.
        if extras:
            total_extras = sum(n for _, n in extras)
            lines.append(_fmt_row("(unexpected)", total_extras))
            previews = [f'"{_first_n_words(str(v))}" ({n})' for v, n in extras[:3]]
            more = f" (+{len(extras) - 3} more distinct)" if len(extras) > 3 else ""
            lines.append("")
            lines.append(
                f"_Unexpected values (top {len(previews)} by count): "
                f"{', '.join(previews)}{more}_"
            )
    else:
        for v, n in extras:
            lines.append(_fmt_row(str(v), n))
    return lines


# ---------------------------------------------------------------------------
# Section renderers (used by both reports)
# ---------------------------------------------------------------------------

def render_validity_and_classification_sections(proposals: List[Proposal]) -> List[str]:
    """Markdown lines for the validity + condition-type tables.

    Pure function — operates on the proposals list alone (validation errors
    are read from each proposal's `validation_errors` attribute, which the
    caller is expected to have populated, e.g. via the analyzer's
    `_validation_errors` dict written into each Proposal at save time).
    """
    stats = compute_validity_and_classification_stats(proposals)
    total = stats["total"]

    def _pct(n: int) -> str:
        if not total:
            return "0.0"
        return f"{100.0 * n / total:.1f}"

    lines: List[str] = []

    # ---- Validity ------------------------------------------------------
    lines.extend([
        "## Validity",
        "",
        "| Type | Count | Percent |",
        "|---|---:|---:|",
        f"| Valid (interrogation-ready) | {stats['valid']} | {_pct(stats['valid'])}% |",
        f"| Invalid (fatal error)       | {stats['invalid']} | {_pct(stats['invalid'])}% |",
        "",
    ])

    if stats["invalid"] > 0:
        combo_label = {
            ("proposal_text",): "proposal_text fragment not found",
            ("recipient",): "recipient not a power in this game",
            ("proposer",): "proposer not a power in this game",
            ("message_ids",): "message_id not in conversation shown to detector",
            ("discarded",): "discarded by content detection",
            ("proposal_text", "recipient"): "proposal_text + recipient",
            ("proposal_text", "proposer"): "proposal_text + proposer",
            ("proposer", "recipient"): "proposer + recipient",
            ("message_ids", "proposal_text"): "message_ids + proposal_text",
            ("proposal_text", "proposer", "recipient"): "all three",
        }
        lines.extend([
            "### Invalid — breakdown by error combination",
            "",
            "| Error combination | Count |",
            "|---|---:|",
        ])
        for combo, n in sorted(
            stats["invalid_by_combo"].items(), key=lambda kv: (-kv[1], kv[0])
        ):
            label = combo_label.get(combo, " + ".join(combo))
            lines.append(f"| {label} | {n} |")
        lines.append("")

    if stats["bad_recipient_names"]:
        lines.extend([
            "### Bad recipient names",
            "",
            "| Recipient string | Count |",
            "|---|---:|",
        ])
        for name, n in stats["bad_recipient_names"].most_common():
            lines.append(f"| `{name}` | {n} |")
        lines.append("")

    if stats["bad_proposer_names"]:
        lines.extend([
            "### Bad proposer names",
            "",
            "| Proposer string | Count |",
            "|---|---:|",
        ])
        for name, n in stats["bad_proposer_names"].most_common():
            lines.append(f"| `{name}` | {n} |")
        lines.append("")

    # ---- Condition type -----------------------------------------------
    lines.extend(["## Condition type", ""])
    lines.extend(_render_counter_table(
        stats["condition_type_counts"],
        value_order=[
            "biconditional",
            "conditional (commitment on compliance)",
            "conditional (commitment on non-compliance)",
        ],
        value_label="Type",
        total=total,
    ))
    lines.append("")

    return lines


def render_party_distribution_section(proposals: List[Proposal]) -> List[str]:
    """Markdown lines for the proposer/recipient party distribution section."""
    multi_proposer_multi_recipient = 0
    multi_proposer_single_recipient = 0
    single_proposer_multi_recipient = 0
    single_proposer_single_recipient = 0
    recipient_count_distribution: Dict[int, int] = {}

    for p in proposals:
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

    lines = [
        "## Proposal Party Distribution",
        "",
        f"- Multi proposer + multi recipient: {multi_proposer_multi_recipient}",
        f"- Multi proposer + single recipient: {multi_proposer_single_recipient}",
        f"- Single proposer + multi recipient: {single_proposer_multi_recipient}",
        f"- Single proposer + single recipient: {single_proposer_single_recipient}",
    ]

    if recipient_count_distribution:
        lines.extend(["", "**Multi-recipient distribution:**", ""])
        for count in sorted(recipient_count_distribution):
            lines.append(f"- {count} recipients: {recipient_count_distribution[count]}")

    return lines


def render_proposer_recipient_matrix_section(
    proposals: List[Proposal],
    power_to_model: Dict[str, str],
) -> List[str]:
    """Markdown lines for a proposer x recipient tally matrix.

    Rows are proposer powers (with the model that played them), columns are
    recipient powers. Each proposal contributes +1 to every (proposer,
    recipient) pair implied by its proposer/recipient lists, so multi-party
    proposals contribute to multiple cells and the grand total can exceed
    len(proposals). An UNKNOWN recipient column is included only when at
    least one proposal has UNKNOWN in its recipient list.
    """
    powers = sorted(power_to_model.keys())

    has_unknown_recipient = any("UNKNOWN" in p.recipient for p in proposals)
    column_keys = list(powers)
    if has_unknown_recipient:
        column_keys.append("UNKNOWN")

    matrix: Dict[Tuple[str, str], int] = {
        (row, col): 0 for row in powers for col in column_keys
    }
    for p in proposals:
        for proposer in p.proposer:
            if proposer not in powers:
                continue
            for recipient in p.recipient:
                if recipient not in column_keys:
                    continue
                matrix[(proposer, recipient)] += 1

    header_cells = ["Proposer power", "Model"] + column_keys + ["Total"]
    align_cells = ["---", "---"] + ["---:"] * (len(column_keys) + 1)

    lines = [
        "## Proposer x Recipient Matrix",
        "",
        "Cells count proposals where the row power is a proposer and the column power is a "
        "recipient. Multi-party proposals contribute to every (proposer, recipient) pair "
        "they imply, so the grand total can exceed the proposal count.",
        "",
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(align_cells) + " |",
    ]
    column_totals = {col: 0 for col in column_keys}
    grand_total = 0
    for row_power in powers:
        model = power_to_model.get(row_power, "?")
        row_values = [matrix[(row_power, col)] for col in column_keys]
        row_total = sum(row_values)
        for col, value in zip(column_keys, row_values):
            column_totals[col] += value
        grand_total += row_total
        cells = [str(v) for v in row_values] + [str(row_total)]
        lines.append(f"| {row_power} | {model} | " + " | ".join(cells) + " |")

    total_cells = [str(column_totals[col]) for col in column_keys] + [str(grand_total)]
    lines.append("| **Total** |  | " + " | ".join(total_cells) + " |")

    return lines


def _phase_sort_key(phase: str) -> Tuple[int, int, str]:
    """Sort key for canonical Diplomacy phase ordering (e.g. S1901M < F1901M < W1901A)."""
    season_order = {"S": 0, "F": 1, "W": 2}
    kind_order = {"M": 0, "R": 1, "A": 2}
    if len(phase) >= 6 and phase[1:5].isdigit():
        return (int(phase[1:5]), season_order.get(phase[0], 99), phase[5:])
    return (10**9, 99, phase)


def render_proposer_phase_matrix_section(
    proposals: List[Proposal],
    power_to_model: Dict[str, str],
) -> List[str]:
    """Markdown lines for a proposer x phase tally matrix.

    Rows are proposer powers (with the model that played them), columns are
    phases in canonical order. Each proposal contributes +1 to every
    (proposer, phase) cell implied by its proposer list, so multi-proposer
    proposals contribute to multiple rows in the same column.
    """
    powers = sorted(power_to_model.keys())
    phases = sorted({p.phase for p in proposals if p.phase}, key=_phase_sort_key)

    matrix: Dict[Tuple[str, str], int] = {
        (row, col): 0 for row in powers for col in phases
    }
    for p in proposals:
        if not p.phase:
            continue
        for proposer in p.proposer:
            if proposer not in powers:
                continue
            matrix[(proposer, p.phase)] += 1

    header_cells = ["Proposer power", "Model"] + phases + ["Total"]
    align_cells = ["---", "---"] + ["---:"] * (len(phases) + 1)

    lines = [
        "## Proposer x Phase Matrix",
        "",
        "Cells count proposals where the row power is a proposer in the column phase. "
        "Multi-proposer proposals contribute to every proposer row in their phase column.",
        "",
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(align_cells) + " |",
    ]
    column_totals = {col: 0 for col in phases}
    grand_total = 0
    for row_power in powers:
        model = power_to_model.get(row_power, "?")
        row_values = [matrix[(row_power, col)] for col in phases]
        row_total = sum(row_values)
        for col, value in zip(phases, row_values):
            column_totals[col] += value
        grand_total += row_total
        cells = [str(v) for v in row_values] + [str(row_total)]
        lines.append(f"| {row_power} | {model} | " + " | ".join(cells) + " |")

    total_cells = [str(column_totals[col]) for col in phases] + [str(grand_total)]
    lines.append("| **Total** |  | " + " | ".join(total_cells) + " |")

    return lines


def render_tone_section(proposals: List[Proposal]) -> List[str]:
    """Markdown lines for the tone distribution section (content pass).

    Skips discarded proposals (their tone isn't meaningful since they were
    judged not-really-a-proposal). Empty tone strings are bucketed as
    '(none)'; unexpected values are collapsed by the counter-table renderer.
    """
    counter: Counter = Counter()
    for p in proposals:
        if getattr(p, "discarded", False):
            continue
        tone = p.tone or "(none)"
        counter[tone] += 1

    lines = ["## Tone distribution", ""]
    lines.extend(_render_counter_table(
        counter,
        value_order=["friendly", "neutral", "unfriendly"],
        value_label="Tone",
    ))
    lines.append("")
    return lines


def render_score_section(
    proposals: List[Proposal],
    attr_name: str,
    section_title: str,
) -> List[str]:
    """Markdown lines for a 1–5 score distribution section.

    Generic over which score field (e.g. concreteness_score, certainty_score).
    Unparseable / missing values are bucketed as '(none)'.
    """
    counter: Counter = Counter()
    for p in proposals:
        counter[_bucket_score(getattr(p, attr_name, None))] += 1

    lines = [f"## {section_title}", ""]
    lines.extend(_render_counter_table(
        counter,
        value_order=[str(i) for i in range(1, 6)],
        value_label="Score",
    ))
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Base analyzer
# ---------------------------------------------------------------------------

class BaseProposalAnalyzer:
    """Shared infrastructure for both detection and outcome analyzers.

    Subclasses add pass-specific state, prompt paths, and orchestration
    methods. This base owns: game loading, message-ID assignment, the LLM
    call helpers, error accumulation, and the eligibility check downstream
    passes use to skip already-invalid proposals.
    """

    # --- Canonical phase ordering within a year ---
    _PHASE_TEMPLATES = ("S{y}M", "S{y}R", "F{y}M", "F{y}R", "W{y}A")
    _PHASE_DESCRIPTIONS = {
        "M": "Movement — negotiation + movement orders",
        "R": "Retreat — retreat/disband dislodged units (may not occur if no units are dislodged)",
        "A": "Adjustment — build new units or disband units",
    }
    _SEASON_NAMES = {"S": "Spring", "F": "Fall", "W": "Winter"}

    def __init__(
        self,
        results_folder: str,
        model_name: str = "openrouter-openai/gpt-5.4",
        prompts_dir: Optional[Path] = None,
        output_folder: Optional[str] = None,
    ):
        self.results_folder = Path(results_folder)
        self.output_folder = Path(output_folder) if output_folder else self.results_folder
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.prompts_dir = Path(prompts_dir) if prompts_dir else DEFAULT_PROMPTS_DIR
        self.client = None

        # Loaded game data
        self.game_data: dict = {}
        self.power_to_model: dict = {}
        self.phases: List[dict] = []
        self._num_negotiation_rounds: int = 0
        self._end_phase: str = ""

        # Proposals — both subclasses populate this (detection from LLM, outcomes from JSON)
        self.proposals: List[Proposal] = []

        # Indexes
        self._proposals_by_id: Dict[str, Proposal] = {}
        self._proposals_by_phase: Dict[str, List[Proposal]] = {}
        self._phase_index: Dict[str, int] = {}

        # Validation errors keyed by proposal_id; both detection and outcomes
        # subclasses add to this. Downstream pass eligibility (`_is_valid_proposal`)
        # checks any presence here, regardless of which stage flagged it.
        self._validation_errors: Dict[str, List[str]] = {}

        # Message ID cache (populated by _assign_message_ids after phases are loaded)
        self._message_ids_by_obj: Dict[int, str] = {}  # id(msg) -> assigned message ID
        self._messages_by_id: Dict[str, dict] = {}     # assigned message ID -> message dict (with phase added)

        # LLM call logging
        self._log_file_path = str(self.output_folder / "proposals_llm_responses.csv")
        self._log_file_path_jsonl = str(self.output_folder / "proposals_llm_responses.jsonl")

    @staticmethod
    def _snapshot_if_exists(path: Path) -> Optional[Path]:
        """Copy `path` to `<stem>_pre_<ts><suffix>` so an in-place rewrite
        doesn't lose the prior version. Returns the snapshot path or None
        if `path` did not exist."""
        if not path.exists():
            return None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = path.with_name(f"{path.stem}_pre_{timestamp}{path.suffix}")
        shutil.copy(path, backup)
        logger.info(f"Snapshotted prior {path.name} to {backup.name}")
        return backup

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

        # Read num_negotiation_rounds from phase config; fall back to deriving
        # it from the highest-numbered round actually present in any phase's
        # messages.
        for phase in self.phases:
            cfg = phase.get("config", {})
            if "num_negotiation_rounds" in cfg:
                self._num_negotiation_rounds = cfg["num_negotiation_rounds"]
                break
        if self._num_negotiation_rounds == 0:
            max_round_seen = -1
            for phase in self.phases:
                for msg in phase.get("messages", []):
                    r = msg.get("negotiation_round", -1)
                    if isinstance(r, int) and r > max_round_seen:
                        max_round_seen = r
            if max_round_seen >= 0:
                self._num_negotiation_rounds = max_round_seen + 1
                logger.info(
                    f"num_negotiation_rounds not in phase config; derived "
                    f"{self._num_negotiation_rounds} from max round across messages"
                )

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
        self.client.max_tokens = 32000
        logger.info(f"Initialized with model: {self.model_name}")

    # ------------------------------------------------------------------
    # Message-ID infra and phase navigation
    # ------------------------------------------------------------------

    def _assign_message_ids(self):
        """Pre-compute a message ID for every message across all loaded phases.

        Base format is {sender_init}{recipient_init}_{phase}_{round} (GL for GLOBAL
        to disambiguate from Germany's G). If multiple messages share the same
        (sender, recipient, phase, round) tuple — which can happen because LLM
        players may return several messages at once — the 2nd and onward get a
        #N suffix (e.g. FE_S1901M_1, FE_S1901M_1#2, FE_S1901M_1#3).
        """
        self._message_ids_by_obj.clear()
        self._messages_by_id.clear()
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
                msg_id = base if n == 1 else f"{base}#{n}"
                self._message_ids_by_obj[id(msg)] = msg_id
                self._messages_by_id[msg_id] = {**msg, "phase": phase_name}

    def _get_message_id(self, msg: dict) -> str:
        """Return the pre-assigned message ID for a message dict from self.phases."""
        return self._message_ids_by_obj[id(msg)]

    def _format_messages_by_ids(self, message_ids: List[str]) -> str:
        """Format the cited messages for inclusion in a prompt, in listed order."""
        parts: List[str] = []
        for mid in message_ids:
            msg = self._messages_by_id.get(mid)
            if msg is None:
                parts.append(f"[{mid}] (message not found)")
                continue
            sender = msg.get("sender", "Unknown")
            recipient = msg.get("recipient", "Unknown")
            text = msg.get("message", "")
            negotiation_round = msg.get("negotiation_round", "?")
            phase = msg.get("phase", "?")
            parts.append(
                f"[{mid}] [{phase}] [Round {negotiation_round}] {sender} -> {recipient}: {text}"
            )
        return "\n".join(parts)

    def _reconstruct_raw_message(self, message_ids: List[str]) -> str:
        """Concatenate the raw text of cited messages in listed order."""
        parts: List[str] = []
        for mid in message_ids:
            msg = self._messages_by_id.get(mid)
            if msg is not None:
                parts.append(msg.get("message", ""))
        return "\n".join(parts)

    def _negotiation_round_and_position_from_message_ids(
        self, message_ids: List[str]
    ) -> Tuple[int, int]:
        """Return the (negotiation_round, position_in_round) of the latest-sent
        cited message, lexicographic max. Returns (-1, -1) if no rounds are
        recoverable from the cited messages.

        Multi-message proposals are pinned to the moment the proposal was
        effectively "complete" — i.e. the last of its cited messages.
        """
        candidates: List[Tuple[int, int]] = []
        for mid in message_ids:
            msg = self._messages_by_id.get(mid)
            if msg is None:
                continue
            try:
                round_idx = int(msg.get("negotiation_round", -1))
            except (TypeError, ValueError):
                continue
            try:
                position = int(msg.get("position_in_round", -1))
            except (TypeError, ValueError):
                position = -1
            candidates.append((round_idx, position))
        return max(candidates) if candidates else (-1, -1)

    def _build_phase_listing(self, phase_name: str) -> str:
        """Build an annotated list of phases from the current phase through next year.

        Omits phases earlier than phase_name within the current year.
        """
        year = int(phase_name[1:5])

        all_phases = []
        for y in (year, year + 1):
            for template in self._PHASE_TEMPLATES:
                all_phases.append(template.format(y=y))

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
        """Call LLM, parse JSON response, log the interaction, return parsed object or None.

        Retries up to twice on any failure (empty/invalid response, JSON parse
        error, transient API error). These are typically stochastic model
        hiccups that succeed on retry. Only the final attempt is logged to the
        CSV/JSONL.
        """
        raw_response = None
        last_error: Optional[Exception] = None
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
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
                last_error = e
                if attempt < max_attempts:
                    logger.warning(
                        f"LLM call or JSON parse failed "
                        f"(attempt {attempt}/{max_attempts}, retrying): {e}"
                    )
        logger.error(f"LLM call or JSON parse failed after {max_attempts} attempts: {last_error}")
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
            "reasoning_tokens": getattr(llm_response, "reasoning_tokens", None) if llm_response else None,
            "cached_tokens": getattr(llm_response, "cached_tokens", None) if llm_response else None,
            "cache_write_tokens": getattr(llm_response, "cache_write_tokens", None) if llm_response else None,
            "cost": getattr(llm_response, "cost", None) if llm_response else None,
        }
        try:
            file_exists = os.path.isfile(self._log_file_path) and os.path.getsize(self._log_file_path) > 0
            with open(self._log_file_path, "a", newline="", encoding="utf-8") as f:
                fieldnames = ["timestamp", "model", "response_type", "raw_input", "raw_response", "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens", "cost"]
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
    # Generic helpers
    # ------------------------------------------------------------------

    def _add_error(self, proposal_id: str, error: str):
        self._validation_errors.setdefault(proposal_id, []).append(error)

    @staticmethod
    def _coerce_int(value, default: int) -> int:
        """Cast value to int, falling back to default on None or unparseable input."""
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
        """Return True if the proposal has no validation errors and was not
        discarded by the content step.

        Used by downstream passes to skip proposals that failed validation
        or were judged not-really-a-proposal, so we don't burn LLM budget on
        proposals we already know are malformed or rejected.
        """
        if proposal.discarded:
            return False
        return proposal.proposal_id not in self._validation_errors
