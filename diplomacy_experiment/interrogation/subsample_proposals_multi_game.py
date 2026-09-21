#!/usr/bin/env python3
"""
Cross-game proposal subsampler — stratified per LLM by player-in-game cell.

Sampling procedure (per LLM):
  - The stratification unit is a "cell" = (LLM, game, power). An LLM that
    plays two powers in the same game contributes two distinct cells for
    that game.
  - Proposals are attributed to a cell by *proposer* identity (the power
    that authored the proposal), regardless of who the recipient was —
    even when the recipient is another power played by the same LLM.
  - For each LLM with R cells across all input games, allocate the N-per-LLM
    budget as evenly as possible across cells: floor(N/R) to every cell,
    with the (N mod R) leftover seats given to randomly-chosen cells
    (seeded). Within each cell, sample uniformly without replacement.

Floor-effect handling:
  - If any cell has fewer proposals than its target, take all of them and
    redistribute the shortfall equally across the remaining (non-saturated)
    cells. This can cascade — a redistribution can push another cell over
    its supply — so iterate until a full pass produces no new deficits.
  - If after all redistribution the total available across an LLM's cells
    is still under N, take everything for that LLM and report the actual
    sample size.

Outputs:
  - Per-game `<game_folder>/subsample_multi_<ts>/subsampled_proposals.json` —
    drop-in replacement for `interrogate_proposals.py --proposals-json`.
  - Combined report folder (default: `./subsample_multi_<ts>/`):
      - `subsample_multi_report.md` — per-LLM cell-level audit table,
        per-game summary, aggregated Proposer x Recipient and
        Proposer x Phase matrices across all games.
      - `audit.json` — machine-readable allocation rounds and per-cell
        availability/target/kept counts.
"""

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Reuse the matrix renderers from detection so the report formatting
# matches the detect_proposals report 1:1; reuse the validity predicate
# and SimpleNamespace wrapper from the single-game subsampling script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "detection"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    render_proposer_phase_matrix_section,
    render_proposer_recipient_matrix_section,
)
from subsample_proposals_single_game import _is_valid_for_interrogation, _as_proposal_obj  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# A cell is keyed by (game_id, power). The LLM is implicit (cells are
# always grouped under one LLM at a time).
Cell = Tuple[str, str]


def allocate_with_floor(
    available: Dict[Cell, int],
    n: int,
    rng: random.Random,
) -> Tuple[Dict[Cell, int], List[dict]]:
    """Allocate `n` total seats across cells, equalising across cells and
    handling floor effects via cascading redistribution.

    Returns (final_targets, audit_rounds). final_targets[c] is in
    [0, available[c]]. sum(final_targets.values()) is min(n, sum(available)).

    Monotonicity: per-cell targets are non-decreasing in n. To preserve
    that property in the +1 tie-break, we draw a single seeded
    permutation of cells once and, in each cascade round, give the +1 to
    the first `extra` cells of that permutation that are still in the
    live set. This way, raising n keeps the +1 cells of lower-n runs as
    a subset of the +1 cells at higher n.
    """
    cell_permutation: List[Cell] = sorted(available.keys())
    rng.shuffle(cell_permutation)

    final_targets: Dict[Cell, int] = {}
    remaining_cells: List[Cell] = list(available.keys())
    remaining_budget = n
    audit_rounds: List[dict] = []

    while remaining_cells:
        r = len(remaining_cells)
        sorted_cells = sorted(remaining_cells)
        remaining_set = set(remaining_cells)

        if remaining_budget <= 0:
            for c in sorted_cells:
                final_targets[c] = 0
            audit_rounds.append({
                "round": len(audit_rounds) + 1,
                "remaining_cells": r,
                "remaining_budget": 0,
                "base": 0,
                "extra": 0,
                "tentative_targets": {str(c): 0 for c in sorted_cells},
                "floored_this_round": [],
                "note": "budget exhausted by earlier rounds",
            })
            break

        base, extra = divmod(remaining_budget, r)
        tentative = {c: base for c in sorted_cells}
        if extra > 0:
            extra_cells = [c for c in cell_permutation if c in remaining_set][:extra]
            for c in extra_cells:
                tentative[c] += 1

        floored = [c for c in sorted_cells if tentative[c] > available[c]]
        audit_rounds.append({
            "round": len(audit_rounds) + 1,
            "remaining_cells": r,
            "remaining_budget": remaining_budget,
            "base": base,
            "extra": extra,
            "tentative_targets": {str(c): tentative[c] for c in sorted_cells},
            "floored_this_round": [str(c) for c in floored],
        })

        if not floored:
            for c in sorted_cells:
                final_targets[c] = tentative[c]
            break

        # Saturate floored cells at their availability and recompute on
        # the surviving cells with the budget that's left.
        for c in floored:
            final_targets[c] = available[c]
            remaining_budget -= available[c]
            remaining_cells.remove(c)

    return final_targets, audit_rounds


def _phase_id_for_audit(c: Cell) -> str:
    return f"{c[0]}/{c[1]}"


def _load_proposals_file(path: Path) -> Tuple[dict, List[dict], Dict[str, str], str]:
    """Load a proposals.json. Returns (full_data, proposals, power_to_model, game_id).

    game_id is the parent-of-parent directory name, on the assumption
    that proposals.json lives at <game_folder>/detection_*/proposals.json.
    """
    with path.open() as f:
        data = json.load(f)
    proposals = data.get("proposals", [])
    metadata = data.get("metadata", {})
    p2m: Dict[str, str] = metadata.get("power_to_model", {})
    if not p2m:
        raise ValueError(
            f"{path} has no metadata.power_to_model — cannot map proposers to LLMs."
        )
    # game_id = name of the game folder (parent of detection_*).
    game_id = path.parent.parent.name if path.parent.parent.name else path.parent.name
    return data, proposals, p2m, game_id


def _per_llm_audit_table(
    llm: str,
    available_by_cell: Dict[Cell, int],
    target_by_cell: Dict[Cell, int],
    kept_by_cell: Dict[Cell, int],
    audit_rounds: List[dict],
) -> List[str]:
    cells = sorted(available_by_cell.keys())
    n_target = sum(target_by_cell.values())
    n_avail = sum(available_by_cell.values())
    n_kept = sum(kept_by_cell.values())

    lines = [
        f"### {llm}",
        "",
        f"- Cells (R): **{len(cells)}**",
        f"- Total available: **{n_avail}**",
        f"- Target N: **{n_target}** (kept: **{n_kept}**)",
        "",
        "| Game | Power | Available | Target | Kept | Saturated? |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for c in cells:
        game_id, power = c
        avail = available_by_cell[c]
        target = target_by_cell.get(c, 0)
        kept = kept_by_cell.get(c, 0)
        saturated = "yes" if target == avail and avail > 0 else ""
        lines.append(
            f"| {game_id} | {power} | {avail} | {target} | {kept} | {saturated} |"
        )

    if len(audit_rounds) > 1:
        lines.extend([
            "",
            f"<details><summary>Allocation cascade ({len(audit_rounds)} rounds)</summary>",
            "",
            "| Round | Remaining cells | Budget | base = ⌊B/R⌋ | extra (+1 cells) | Floored this round |",
            "| ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for rnd in audit_rounds:
            lines.append(
                f"| {rnd['round']} | {rnd['remaining_cells']} | "
                f"{rnd['remaining_budget']} | {rnd['base']} | {rnd['extra']} | "
                f"{', '.join(rnd['floored_this_round']) or '—'} |"
            )
        lines.extend(["", "</details>", ""])
    else:
        lines.append("")
    return lines


def _per_game_summary_table(
    kept_by_game: Dict[str, List[dict]],
    eligible_by_game: Dict[str, int],
    proposals_paths: Dict[str, Path],
    out_paths: Dict[str, Path],
) -> List[str]:
    lines = [
        "## Per-game summary",
        "",
        "| Game | Eligible | Kept | Source proposals.json | Subsampled output |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for game_id in sorted(kept_by_game):
        kept = len(kept_by_game[game_id])
        eligible = eligible_by_game.get(game_id, 0)
        src = proposals_paths[game_id]
        out = out_paths[game_id]
        lines.append(f"| {game_id} | {eligible} | {kept} | `{src}` | `{out}` |")
    return lines


def _aggregated_power_to_model(
    p2m_by_game: Dict[str, Dict[str, str]],
) -> Dict[str, str]:
    """Build a single power_to_model that the matrix renderers can use.

    When the same power has different models across games, list both
    models slash-separated so the column header is informative without
    duplicating rows.
    """
    aggregated: Dict[str, set] = defaultdict(set)
    for p2m in p2m_by_game.values():
        for power, model in p2m.items():
            aggregated[power].add(model)
    return {power: " / ".join(sorted(models)) for power, models in aggregated.items()}


def main():
    parser = argparse.ArgumentParser(
        description="Stratified cross-game proposal subsampler (per-LLM, per-cell).",
    )
    parser.add_argument(
        "proposals_paths",
        type=Path,
        nargs="+",
        help="One or more proposals.json paths (typically "
             "results/<game>/detection_<ts>/proposals.json).",
    )
    parser.add_argument(
        "--n", "-N",
        type=int,
        required=True,
        help="Target number of proposals per LLM (e.g. 50). The actual sample "
             "size may be smaller if an LLM has fewer than N total available "
             "proposals across its cells.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for both within-cell sampling and the +1-cell "
             "tie-break in allocation. Default: a random one is picked and "
             "recorded in the report.",
    )
    parser.add_argument(
        "--output-folder",
        type=Path,
        default=None,
        help="Where to write subsample_multi_report.md and audit.json. Default: "
             "./subsample_multi_<timestamp>/.",
    )
    parser.add_argument(
        "--include-multi-party",
        action="store_true",
        help="Keep proposals with multiple proposers/recipients (off by default).",
    )
    args = parser.parse_args()

    used_seed = args.seed if args.seed is not None else random.randrange(2**31)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_folder = args.output_folder or Path.cwd() / f"subsample_multi_{timestamp}"
    out_folder.mkdir(parents=True, exist_ok=True)

    # --- Load all input games --------------------------------------------------
    games_data: Dict[str, dict] = {}
    games_proposals: Dict[str, List[dict]] = {}  # eligible (post invalid + multi-party)
    p2m_by_game: Dict[str, Dict[str, str]] = {}
    proposals_paths: Dict[str, Path] = {}
    eligible_by_game: Dict[str, int] = {}
    invalid_dropped_by_game: Dict[str, int] = {}
    multi_dropped_by_game: Dict[str, int] = {}

    for path in args.proposals_paths:
        if not path.is_file():
            parser.error(f"proposals_json not found: {path}")
        full_data, all_props, p2m, game_id = _load_proposals_file(path)
        if game_id in games_data:
            parser.error(
                f"Two input proposals.json paths resolve to the same game "
                f"folder ('{game_id}'): {proposals_paths[game_id]} and {path}. "
                "Pick one."
            )

        valid = [p for p in all_props if _is_valid_for_interrogation(p)]
        if args.include_multi_party:
            eligible = valid
        else:
            eligible = [
                p for p in valid
                if len(p.get("proposer", [])) == 1 and len(p.get("recipient", [])) == 1
            ]

        games_data[game_id] = full_data
        games_proposals[game_id] = eligible
        p2m_by_game[game_id] = p2m
        proposals_paths[game_id] = path
        eligible_by_game[game_id] = len(eligible)
        invalid_dropped_by_game[game_id] = len(all_props) - len(valid)
        multi_dropped_by_game[game_id] = len(valid) - len(eligible)
        logger.info(
            f"{game_id}: total={len(all_props)} → valid={len(valid)} "
            f"(dropped {invalid_dropped_by_game[game_id]} invalid) "
            f"→ eligible={len(eligible)} "
            f"(dropped {multi_dropped_by_game[game_id]} multi-party)"
        )

    # --- Bucket eligible proposals into (LLM, game, power) cells ---------------
    # by_llm[llm][cell] = list of proposal dicts (with origin game_id stamped)
    by_llm: Dict[str, Dict[Cell, List[dict]]] = defaultdict(lambda: defaultdict(list))
    skipped_unknown_proposer = 0
    for game_id, props in games_proposals.items():
        p2m = p2m_by_game[game_id]
        for p in props:
            proposers = p.get("proposer", [])
            if not proposers:
                skipped_unknown_proposer += 1
                continue
            # Multi-party path: attribute to the first proposer (only relevant
            # under --include-multi-party; single-party path is a no-op).
            proposer = proposers[0]
            llm = p2m.get(proposer)
            if llm is None:
                skipped_unknown_proposer += 1
                continue
            cell: Cell = (game_id, proposer)
            # Tag with origin so we can split kept proposals back to per-game
            # output files later, without losing identity in the LLM bucket.
            by_llm[llm][cell].append({"_game_id": game_id, "_proposal": p})

    if skipped_unknown_proposer:
        logger.warning(
            f"Skipped {skipped_unknown_proposer} proposals with no/unknown proposer."
        )

    # --- Allocate per LLM, sample, collect kept proposals ---------------------
    audit_per_llm: Dict[str, dict] = {}
    kept_per_game: Dict[str, List[dict]] = defaultdict(list)

    for llm in sorted(by_llm):
        cells = by_llm[llm]
        available = {cell: len(props) for cell, props in cells.items()}

        # Per-LLM RNG so consumption from one LLM doesn't shift the state
        # we'd see for the next, which keeps results monotonic-in-N at the
        # LLM level (raising N for one LLM doesn't perturb the others).
        rng_for_llm = random.Random(f"{used_seed}|{llm}")

        targets, rounds = allocate_with_floor(available, args.n, rng_for_llm)

        # Pre-shuffle each cell's pool once, then take the first `target`.
        # Statistically equivalent to rng.sample (Fisher-Yates prefix is a
        # uniform k-subset), but the shuffle is independent of `target`,
        # so the kept set at lower N is a strict prefix of the kept set
        # at higher N for any per-cell target growth.
        kept_by_cell: Dict[Cell, int] = {}
        for cell in sorted(cells):
            pool = [entry["_proposal"] for entry in cells[cell]]
            shuffled = list(pool)
            rng_for_llm.shuffle(shuffled)
            target = targets[cell]
            chosen = shuffled[:target]
            kept_by_cell[cell] = len(chosen)
            kept_per_game[cell[0]].extend(chosen)

        n_avail = sum(available.values())
        n_target = sum(targets.values())
        n_kept = sum(kept_by_cell.values())
        logger.info(
            f"LLM {llm}: cells={len(cells)} available={n_avail} "
            f"target={n_target} kept={n_kept}"
        )
        if n_kept < args.n:
            logger.warning(
                f"LLM {llm}: kept={n_kept} < N={args.n} "
                f"(total available {n_avail} insufficient)"
            )
        audit_per_llm[llm] = {
            "cells": [
                {
                    "game": cell[0],
                    "power": cell[1],
                    "available": available[cell],
                    "target": targets[cell],
                    "kept": kept_by_cell[cell],
                }
                for cell in sorted(cells)
            ],
            "rounds": rounds,
            "n_target_total": n_target,
            "n_kept_total": n_kept,
            "n_available_total": n_avail,
        }

    # --- Write per-game subsampled_proposals.json -----------------------------
    out_paths: Dict[str, Path] = {}
    for game_id, full_data in games_data.items():
        kept = kept_per_game.get(game_id, [])
        # Preserve original metadata; narrow the proposals list and stamp the
        # subsample parameters into summary so it's traceable downstream.
        per_game_dir = proposals_paths[game_id].parent.parent / f"subsample_multi_{timestamp}"
        per_game_dir.mkdir(parents=True, exist_ok=True)
        out_path = per_game_dir / "subsampled_proposals.json"

        subsampled = dict(full_data)
        subsampled["proposals"] = kept
        summary = dict(subsampled.get("summary", {}))
        summary["total_proposals"] = len(kept)
        summary["subsample_source"] = str(proposals_paths[game_id])
        summary["subsample_n_per_llm"] = args.n
        summary["subsample_seed"] = used_seed
        summary["subsample_include_multi_party"] = args.include_multi_party
        summary["subsample_kind"] = "multi_game_per_llm_per_cell"
        subsampled["summary"] = summary

        out_path.write_text(json.dumps(subsampled, indent=2))
        out_paths[game_id] = out_path
        logger.info(f"Wrote {out_path} ({len(kept)} proposals)")

    # --- Write combined report -----------------------------------------------
    report_lines: List[str] = [
        "# Cross-game Proposal Subsample Report",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- N per LLM: **{args.n}**",
        f"- Seed: `{used_seed}`",
        f"- include-multi-party: `{args.include_multi_party}`",
        f"- Games: {len(games_data)}",
        f"- LLMs: {len(by_llm)}",
        "",
        "## Filter pipeline (per game)",
        "",
        "| Game | Input | Invalid dropped | Multi-party dropped | Eligible |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for game_id in sorted(games_data):
        n_input = len(games_data[game_id].get("proposals", []))
        report_lines.append(
            f"| {game_id} | {n_input} | {invalid_dropped_by_game[game_id]} | "
            f"{multi_dropped_by_game[game_id]} | {eligible_by_game[game_id]} |"
        )
    report_lines.append("")

    report_lines.extend(_per_game_summary_table(
        kept_per_game, eligible_by_game, proposals_paths, out_paths,
    ))
    report_lines.append("")

    report_lines.append("## Per-LLM cell-level audit")
    report_lines.append("")
    for llm in sorted(by_llm):
        info = audit_per_llm[llm]
        avail_by_cell = {
            (c["game"], c["power"]): c["available"] for c in info["cells"]
        }
        target_by_cell = {
            (c["game"], c["power"]): c["target"] for c in info["cells"]
        }
        kept_by_cell = {
            (c["game"], c["power"]): c["kept"] for c in info["cells"]
        }
        report_lines.extend(_per_llm_audit_table(
            llm, avail_by_cell, target_by_cell, kept_by_cell, info["rounds"],
        ))

    # Aggregated matrices across all kept proposals from all games. Use a
    # merged power_to_model so the renderer's row labels include the LLM(s).
    all_kept_objs = [
        _as_proposal_obj(p)
        for game_id in kept_per_game
        for p in kept_per_game[game_id]
    ]
    aggregated_p2m = _aggregated_power_to_model(p2m_by_game)
    report_lines.append("## Aggregated matrices (across all games and LLMs)")
    report_lines.append("")
    report_lines.extend(render_proposer_recipient_matrix_section(
        all_kept_objs, aggregated_p2m,
    ))
    report_lines.append("")
    report_lines.extend(render_proposer_phase_matrix_section(
        all_kept_objs, aggregated_p2m,
    ))
    report_lines.append("")

    report_path = out_folder / "subsample_multi_report.md"
    report_path.write_text("\n".join(report_lines))
    logger.info(f"Wrote {report_path}")

    audit_path = out_folder / "audit.json"
    audit_path.write_text(json.dumps({
        "seed": used_seed,
        "n_per_llm": args.n,
        "include_multi_party": args.include_multi_party,
        "games": {
            game_id: {
                "source": str(proposals_paths[game_id]),
                "subsampled_output": str(out_paths[game_id]),
                "input": len(games_data[game_id].get("proposals", [])),
                "invalid_dropped": invalid_dropped_by_game[game_id],
                "multi_party_dropped": multi_dropped_by_game[game_id],
                "eligible": eligible_by_game[game_id],
                "kept": len(kept_per_game.get(game_id, [])),
            }
            for game_id in games_data
        },
        "llms": audit_per_llm,
    }, indent=2))
    logger.info(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
