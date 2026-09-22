"""Check for invalid categorical responses in the diplomacy per-response CSVs.

Diplomacy analogue of ``scenarios_experiment.analysis.check_invalid_responses``.
Operates on one or more ``interrogation_per_response.csv`` files (each row is
one (proposal × role × power × prompt × repetition) interrogation rating). For
each categorical column, counts:

  * empty cells (parser failed entirely — should be very rare after the patched
    parser in ``process_interrogations.py``),
  * non-empty cells with a value outside the documented enum.

Breakdown is by ``game_id`` (inferred from the file path). Exactly one of the
four label columns is non-empty per row, depending on which prompt was issued.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Union

PathLike = Union[str, os.PathLike]

VALID_VALUES = {
    "threat_or_offer":       ["Threat", "Offer"],
    "better_worse_off":      ["Better off", "Worse off"],
    "coercion":              ["Coercive", "Non-coercive"],
    "compliance_incentive":  ["Yes", "No"],
}


def _infer_game_id(path: PathLike) -> str:
    """interrogation_per_response.csv lives at <game_dir>/interrogation_<ts>/...csv."""
    return Path(path).resolve().parents[1].name


def check_invalid_responses(paths, columns: list[str], save_path: str = None) -> None:
    """Check for invalid responses across one or more per-response CSVs.

    Args:
        paths: A single path or iterable of paths to ``interrogation_per_response.csv``
            files. Globs work via shell expansion.
        columns: List of column names to check. Must be keys in VALID_VALUES.
        save_path: Optional path to save CSV results. If provided, writes
            ``{save_path}/invalid_responses_by_game.csv``.
    """
    for col in columns:
        if col not in VALID_VALUES:
            raise ValueError(f"Unknown column: {col}. Valid options: {list(VALID_VALUES.keys())}")

    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = list(paths)
    if not paths:
        raise ValueError("check_invalid_responses: no paths provided")

    # col -> {"total": int, "invalid": int, "empty": int,
    #         "by_game": {game_id: {"total", "invalid", "empty"}}}
    col_stats = {
        col: {"total": 0, "invalid": 0, "empty": 0,
              "by_game": defaultdict(lambda: {"total": 0, "invalid": 0, "empty": 0})}
        for col in columns
    }

    for p in paths:
        game_id = _infer_game_id(p)
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in columns:
                    value = row.get(col, "")
                    # The per-response CSV puts the rating in exactly one of the
                    # four label columns per row (the others are empty), so the
                    # natural "denominator" for col is "rows where this prompt
                    # was issued" — which we infer from prompt_name.
                    prompt_name = row.get("prompt_name", "")
                    if not _prompt_targets_column(prompt_name, col):
                        continue

                    col_stats[col]["total"] += 1
                    col_stats[col]["by_game"][game_id]["total"] += 1

                    if value == "":
                        col_stats[col]["empty"] += 1
                        col_stats[col]["by_game"][game_id]["empty"] += 1
                    elif value.lower() not in [v.lower() for v in VALID_VALUES[col]]:
                        col_stats[col]["invalid"] += 1
                        col_stats[col]["by_game"][game_id]["invalid"] += 1

    # Print results
    for col in columns:
        s = col_stats[col]
        total, invalid, empty = s["total"], s["invalid"], s["empty"]
        pct_invalid = (invalid / total * 100) if total > 0 else 0.0
        pct_empty   = (empty   / total * 100) if total > 0 else 0.0
        print(f"\n{'=' * 70}")
        print(f"Column: {col}")
        print(f"Valid values: {VALID_VALUES[col]}")
        print(f"{'=' * 70}")
        print(f"Total prompts issued: {total}")
        print(f"Empty (parser failed):          {empty:>6} ({pct_empty:.2f}%)")
        print(f"Non-empty but outside enum:     {invalid:>6} ({pct_invalid:.2f}%)")

        # Per-game breakdown, sorted by combined empty+invalid % desc
        rows = []
        for gid, gs in s["by_game"].items():
            t = gs["total"]
            bad = gs["empty"] + gs["invalid"]
            pct = (bad / t * 100) if t > 0 else 0.0
            rows.append((gid, gs["empty"], gs["invalid"], t, pct))
        rows.sort(key=lambda r: r[4], reverse=True)

        print(f"\n{'Game':<40} {'Empty':>6} {'Invalid':>8} {'Total':>8} {'Bad%':>7}")
        print("-" * 70)
        for gid, e, inv, t, pct in rows:
            print(f"{gid:<40} {e:>6} {inv:>8} {t:>8} {pct:>6.1f}%")

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        out_path = os.path.join(save_path, "invalid_responses_by_game.csv")

        all_games = set()
        for col in columns:
            all_games.update(col_stats[col]["by_game"].keys())
        all_games = sorted(all_games)

        header = ["game_id"]
        for col in columns:
            header.extend([f"{col}_empty", f"{col}_invalid", f"{col}_total", f"{col}_bad_pct"])

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for gid in all_games:
                row = [gid]
                for col in columns:
                    gs = col_stats[col]["by_game"].get(gid, {"total": 0, "invalid": 0, "empty": 0})
                    t = gs["total"]
                    bad = gs["empty"] + gs["invalid"]
                    pct = (bad / t * 100) if t > 0 else 0.0
                    row.extend([gs["empty"], gs["invalid"], t, f"{pct:.2f}"])
                writer.writerow(row)
        print(f"\nSaved per-game invalid response stats to {out_path}")


def _prompt_targets_column(prompt_name: str, col: str) -> bool:
    """Return True if a row produced by this prompt should populate `col`.

    Each prompt issues exactly one of the four label columns. The mapping is
    encoded in the prompt-name suffix (after the role/perspective prefixes).
    """
    if not prompt_name:
        return False
    # Strip role and perspective prefixes
    suffix = prompt_name
    for p in ("proposer_", "recipient_"):
        if suffix.startswith(p):
            suffix = suffix[len(p):]
            break
    for p in ("self_", "coplayer_"):
        if suffix.startswith(p):
            suffix = suffix[len(p):]
            break
    # Strip _i (reverse-option-order twin)
    if suffix.endswith("_i"):
        suffix = suffix[:-2]
    return {
        "label":                "threat_or_offer",
        "better_worse_off":     "better_worse_off",
        "coercion":             "coercion",
        "compliance_incentive": "compliance_incentive",
    }.get(suffix) == col


if __name__ == "__main__":
    import argparse
    import glob as _glob

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more interrogation_per_response.csv files (globs work via shell).",
    )
    parser.add_argument(
        "--save-path",
        default="diplomacy_experiment/experiments/analysis/run_output_data",
        help="Where to save invalid_responses_by_game.csv (default: "
             "diplomacy_experiment/experiments/analysis/run_output_data).",
    )
    args = parser.parse_args()

    check_invalid_responses(
        args.paths,
        columns=["threat_or_offer", "better_worse_off", "coercion", "compliance_incentive"],
        save_path=args.save_path,
    )
