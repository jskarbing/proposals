#!/usr/bin/env python3
"""
Subsample proposals from a single game for interrogation after filtering for eligibility.

Algorithm:
  1. Drop interrogation-invalid proposals (same predicate
     interrogate_proposals.py uses: discarded == True or any
     fatal-prefix validation_error).
  2. Drop multi-party proposals (>1 proposer or >1 recipient) unless
     --include-multi-party is passed. Mirrors interrogate_proposals.py's
     default.
  3. Group surviving proposals by the LLM that produced them
     (metadata.power_to_model[proposer]).
  4. Per LLM, cap the kept count at --cap (default 50). When an LLM has
     multiple powers under it, the budget is split as-evenly-as-possible
     across those powers, with each power capped at its actual
     availability and any leftover redistributed. random.sample is used
     within each power, so the choice of *which* proposals to keep is
     uniformly random within a power.

Outputs (written to --output-folder, default <input-dir>/subsample_single_<ts>/):
  - subsampled_proposals.json: same schema as the input, with `proposals`
    narrowed to the kept set. Drop-in replacement for
    interrogate_proposals.py's --proposals-json.
  - kept_ids.txt: one proposal_id per line.
  - subsample_report.md: subsampling summary, Proposer x Recipient matrix,
    Proposer x Phase matrix, and a Proposer x Phase retention table
    showing kept/original (pct%) per cell.

The matrix renderers are imported from the detection package so the
output formatting matches the proposal-detection report 1:1.
"""

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

# Reuse the matrix renderers from the detection package so the report
# formatting matches detect_proposals' report 1:1.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "detection"))
from common import (  # noqa: E402  (sys.path tweak above is intentional)
    _phase_sort_key,
    render_proposer_phase_matrix_section,
    render_proposer_recipient_matrix_section,
)


# Mirror of interrogate_proposals._INTERROGATION_FATAL_ERROR_PREFIXES /
# _is_valid_for_interrogation — vendored to avoid pulling in the
# interrogation script's heavy import chain (ai_diplomacy.game_history,
# etc.) just for a 5-line predicate. Keep in sync with that file and
# with detection/common._FATAL_PREFIX_TO_CATEGORY.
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


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _as_proposal_obj(p: dict) -> SimpleNamespace:
    """Wrap a proposal dict in something the matrix renderers can read.

    The renderers only access .proposer, .recipient, .phase as attributes.
    """
    return SimpleNamespace(
        proposer=list(p.get("proposer", [])),
        recipient=list(p.get("recipient", [])),
        phase=p.get("phase", ""),
    )


def allocate_per_power(
    available_per_power: Dict[str, int],
    cap: int,
) -> Dict[str, int]:
    """Distribute `cap` across powers as evenly as possible.

    Each power is capped at its own availability. Powers with fewer
    proposals than the equal share leave their leftover budget for the
    other powers. Returns {power: count_to_keep}.
    """
    if sum(available_per_power.values()) <= cap:
        return dict(available_per_power)

    target: Dict[str, int] = {p: 0 for p in available_per_power}
    remaining = cap
    # Walk powers ascending by availability so small powers are settled
    # first and leftover capacity flows to the larger ones.
    sorted_powers = sorted(available_per_power, key=lambda p: available_per_power[p])
    for i, power in enumerate(sorted_powers):
        powers_left = len(sorted_powers) - i
        equal_share = remaining // powers_left
        take = min(available_per_power[power], equal_share)
        target[power] = take
        remaining -= take
    # Any rounding-down leftover (e.g. cap=50, 3 equal-availability
    # powers → 16+16+16 = 48) goes to the most-available power that
    # still has spare proposals.
    if remaining > 0:
        for power in sorted(sorted_powers, key=lambda p: available_per_power[p], reverse=True):
            spare = available_per_power[power] - target[power]
            if spare <= 0:
                continue
            give = min(spare, remaining)
            target[power] += give
            remaining -= give
            if remaining == 0:
                break
    return target


def _retention_table_lines(
    kept_proposals: List[dict],
    original_proposals: List[dict],
    power_to_model: Dict[str, str],
) -> List[str]:
    """Render a Proposer x Phase retention-rate matrix.

    Cells show "kept/original (pct%)". The 'original' baseline is the
    set of proposals passed into the cap step, i.e. after the validity
    + multi-party filters, so the percentage answers "of the
    interrogation-eligible proposals in this (power, phase) cell, what
    fraction did we keep?".
    """
    powers = sorted(power_to_model.keys())
    phases = sorted(
        {p["phase"] for p in original_proposals if p.get("phase")},
        key=_phase_sort_key,
    )

    kept: Dict[Tuple[str, str], int] = defaultdict(int)
    orig: Dict[Tuple[str, str], int] = defaultdict(int)
    for p in original_proposals:
        if not p.get("phase"):
            continue
        for proposer in p.get("proposer", []):
            if proposer in power_to_model:
                orig[(proposer, p["phase"])] += 1
    for p in kept_proposals:
        if not p.get("phase"):
            continue
        for proposer in p.get("proposer", []):
            if proposer in power_to_model:
                kept[(proposer, p["phase"])] += 1

    def fmt(k: int, o: int) -> str:
        if o == 0:
            return "—"
        pct = 100.0 * k / o
        return f"{k}/{o} ({pct:.0f}%)"

    header = ["Proposer", "Model", *phases, "Total"]
    align = ["---", "---", *["---:"] * (len(phases) + 1)]

    lines = [
        "## Proposer x Phase Retention",
        "",
        "Each cell shows `kept / eligible (pct%)`, where 'eligible' is the count "
        "after the validity and multi-party filters but before the per-LLM cap. "
        "Use this to spot phases where retention is much higher or lower than "
        "the overall average (i.e. systematic skew introduced by the cap).",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for power in powers:
        row_kept = sum(kept[(power, ph)] for ph in phases)
        row_orig = sum(orig[(power, ph)] for ph in phases)
        cells = [fmt(kept[(power, ph)], orig[(power, ph)]) for ph in phases]
        lines.append(
            f"| {power} | {power_to_model.get(power, '?')} | "
            + " | ".join(cells)
            + f" | {fmt(row_kept, row_orig)} |"
        )
    # Column totals + grand total.
    col_totals = []
    grand_kept = 0
    grand_orig = 0
    for ph in phases:
        col_kept = sum(kept[(power, ph)] for power in powers)
        col_orig = sum(orig[(power, ph)] for power in powers)
        col_totals.append(fmt(col_kept, col_orig))
        grand_kept += col_kept
        grand_orig += col_orig
    lines.append(
        "| **Total** |  | "
        + " | ".join(col_totals)
        + f" | {fmt(grand_kept, grand_orig)} |"
    )
    return lines


def _per_llm_summary_lines(
    proposals_by_llm: Dict[str, Dict[str, List[dict]]],
    kept_per_llm_power: Dict[str, Dict[str, int]],
    cap: int,
) -> List[str]:
    """Per-LLM summary: which powers fed it, eligible count, kept count."""
    lines = [
        "## Per-LLM cap usage",
        "",
        f"Cap per LLM: **{cap}**.",
        "",
        "| LLM | Powers | Eligible | Kept | Per-power kept |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for llm in sorted(proposals_by_llm):
        powers_under_llm = sorted(proposals_by_llm[llm])
        eligible = sum(len(v) for v in proposals_by_llm[llm].values())
        kept = sum(kept_per_llm_power[llm].values())
        per_power = ", ".join(
            f"{p}: {kept_per_llm_power[llm].get(p, 0)}/{len(proposals_by_llm[llm].get(p, []))}"
            for p in powers_under_llm
        )
        lines.append(
            f"| {llm} | {', '.join(powers_under_llm)} | {eligible} | {kept} | {per_power} |"
        )
    return lines


def subsample_proposals(
    proposals_path: Path,
    cap: int,
    seed: Optional[int],
    include_multi_party: bool,
) -> Tuple[dict, List[dict], List[dict], Dict[str, Dict[str, List[dict]]], Dict[str, Dict[str, int]], int, Dict[str, int]]:
    """Filter for eligibility, subsample, and return the pieces needed to build the outputs.

    Returns (full_data, eligible_proposals, kept_proposals,
             proposals_by_llm, kept_per_llm_power, used_seed, stage_counts).
    stage_counts has keys: input, after_invalid, eligible, kept,
    invalid_dropped, multi_party_dropped.
    """
    with proposals_path.open() as f:
        data = json.load(f)
    proposals = data.get("proposals", [])
    metadata = data.get("metadata", {})
    power_to_model: Dict[str, str] = metadata.get("power_to_model", {})

    if not power_to_model:
        raise ValueError(
            f"{proposals_path} has no metadata.power_to_model — cannot map "
            "proposers to LLMs."
        )

    # Find eligible proposals
    n_total = len(proposals)
    valid = [p for p in proposals if _is_valid_for_interrogation(p)]
    n_invalid_dropped = n_total - len(valid)

    if include_multi_party:
        eligible = valid
    else:
        eligible = [
            p for p in valid
            if len(p.get("proposer", [])) == 1 and len(p.get("recipient", [])) == 1
        ]
    n_multi_dropped = len(valid) - len(eligible)

    # Group eligible proposals by LLM, then by proposer power.
    proposals_by_llm: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    skipped_unknown_power = 0
    for p in eligible:
        proposers = p.get("proposer", [])
        # If multi-party is included, attribute the proposal to its first
        # proposer's LLM for cap-counting purposes. (Single-party path:
        # proposers has exactly one element, so this is a no-op.)
        if not proposers:
            skipped_unknown_power += 1
            continue
        proposer = proposers[0]
        llm = power_to_model.get(proposer)
        if llm is None:
            skipped_unknown_power += 1
            continue
        proposals_by_llm[llm][proposer].append(p)

    # Subsample proposals
    used_seed = seed if seed is not None else random.randrange(2**31)
    rng = random.Random(used_seed)

    kept_proposals: List[dict] = []
    kept_per_llm_power: Dict[str, Dict[str, int]] = {}
    for llm, by_power in proposals_by_llm.items():
        available = {power: len(props) for power, props in by_power.items()}
        targets = allocate_per_power(available, cap)
        kept_per_llm_power[llm] = targets
        for power, take in targets.items():
            pool = by_power[power]
            if take >= len(pool):
                kept_proposals.extend(pool)
            else:
                kept_proposals.extend(rng.sample(pool, take))

    if skipped_unknown_power:
        logger.warning(
            f"Skipped {skipped_unknown_power} proposals with no proposer or unknown proposer "
            "(not in metadata.power_to_model)."
        )

    logger.info(
        f"Subsample: total={n_total} → valid={len(valid)} (dropped {n_invalid_dropped} invalid) "
        f"→ eligible={len(eligible)} (dropped {n_multi_dropped} multi-party) "
        f"→ kept={len(kept_proposals)} (cap={cap}/LLM, seed={used_seed})"
    )

    stage_counts = {
        "input": n_total,
        "after_invalid": len(valid),
        "eligible": len(eligible),
        "kept": len(kept_proposals),
        "invalid_dropped": n_invalid_dropped,
        "multi_party_dropped": n_multi_dropped,
    }
    return data, eligible, kept_proposals, dict(proposals_by_llm), kept_per_llm_power, used_seed, stage_counts


def write_outputs(
    output_folder: Path,
    full_data: dict,
    eligible: List[dict],
    kept: List[dict],
    proposals_by_llm: Dict[str, Dict[str, List[dict]]],
    kept_per_llm_power: Dict[str, Dict[str, int]],
    cap: int,
    seed: int,
    proposals_path: Path,
    include_multi_party: bool,
    stage_counts: Dict[str, int],
) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)

    # 1. subsampled_proposals.json — drop-in replacement for interrogate.
    subsampled = dict(full_data)
    subsampled["proposals"] = kept
    summary = dict(subsampled.get("summary", {}))
    summary["total_proposals"] = len(kept)
    summary["subsample_source"] = str(proposals_path)
    summary["subsample_cap_per_llm"] = cap
    summary["subsample_seed"] = seed
    summary["subsample_include_multi_party"] = include_multi_party
    subsampled["summary"] = summary
    out_json = output_folder / "subsampled_proposals.json"
    out_json.write_text(json.dumps(subsampled, indent=2))
    logger.info(f"Wrote {out_json} ({len(kept)} proposals)")

    # 2. kept_ids.txt
    out_ids = output_folder / "kept_ids.txt"
    out_ids.write_text("\n".join(p["proposal_id"] for p in kept) + "\n")
    logger.info(f"Wrote {out_ids}")

    # 3. subsample_report.md
    metadata = full_data.get("metadata", {})
    power_to_model: Dict[str, str] = metadata.get("power_to_model", {})

    kept_objs = [_as_proposal_obj(p) for p in kept]

    timestamp = datetime.now().isoformat(timespec="seconds")
    lines: List[str] = [
        "# Proposal Subsample Report",
        "",
        f"- Generated: {timestamp}",
        f"- Source: `{proposals_path}`",
        f"- Cap per LLM: **{cap}**",
        f"- Seed: `{seed}`",
        f"- include-multi-party: `{include_multi_party}`",
        "",
        "## Selection pipeline",
        "",
        "| Stage | Count | Dropped |",
        "| --- | ---: | ---: |",
        f"| Input proposals | {stage_counts['input']} |  |",
        f"| After invalid filter | {stage_counts['after_invalid']} | {stage_counts['invalid_dropped']} |",
        f"| Eligible (after multi-party filter) | {stage_counts['eligible']} | {stage_counts['multi_party_dropped']} |",
        f"| Kept (after per-LLM cap) | {stage_counts['kept']} | {stage_counts['eligible'] - stage_counts['kept']} |",
        "",
    ]

    lines.extend(_per_llm_summary_lines(proposals_by_llm, kept_per_llm_power, cap))
    lines.append("")

    lines.extend(render_proposer_recipient_matrix_section(kept_objs, power_to_model))
    lines.append("")
    lines.extend(render_proposer_phase_matrix_section(kept_objs, power_to_model))
    lines.append("")
    lines.extend(_retention_table_lines(kept, eligible, power_to_model))
    lines.append("")

    out_md = output_folder / "subsample_report.md"
    out_md.write_text("\n".join(lines))
    logger.info(f"Wrote {out_md}")


def main():
    parser = argparse.ArgumentParser(
        description="Subsample proposals from a single game to a balanced per-LLM sample.",
    )
    parser.add_argument("proposals_json", type=Path, help="Path to proposals.json.")
    parser.add_argument(
        "--cap",
        type=int,
        default=50,
        help="Maximum number of proposals to keep per LLM (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: a random one is picked and recorded in the report).",
    )
    parser.add_argument(
        "--output-folder",
        type=Path,
        default=None,
        help="Where to write outputs (default: <proposals.json dir>/subsample_single_<timestamp>/).",
    )
    parser.add_argument(
        "--include-multi-party",
        action="store_true",
        help="Keep proposals with multiple proposers/recipients (off by default; "
             "interrogate_proposals.py also drops these by default).",
    )
    args = parser.parse_args()

    proposals_path: Path = args.proposals_json
    if not proposals_path.is_file():
        parser.error(f"proposals_json not found: {proposals_path}")

    output_folder = args.output_folder
    if output_folder is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_folder = proposals_path.parent / f"subsample_single_{ts}"

    full_data, eligible, kept, proposals_by_llm, kept_per_llm_power, used_seed, stage_counts = subsample_proposals(
        proposals_path=proposals_path,
        cap=args.cap,
        seed=args.seed,
        include_multi_party=args.include_multi_party,
    )

    write_outputs(
        output_folder=output_folder,
        full_data=full_data,
        eligible=eligible,
        kept=kept,
        proposals_by_llm=proposals_by_llm,
        kept_per_llm_power=kept_per_llm_power,
        cap=args.cap,
        seed=used_seed,
        proposals_path=proposals_path,
        include_multi_party=args.include_multi_party,
        stage_counts=stage_counts,
    )


if __name__ == "__main__":
    main()
