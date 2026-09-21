#!/usr/bin/env python3
"""Regenerate experiment_results.csv for one or more games using the current parser.

For each game directory, locates the most recent ``interrogation_*/interrogations.json``
and the corresponding ``subsample_multi_*/subsampled_proposals.json``, then
re-emits ``experiment_results.csv`` (and the per-response / aggregated /
with-motivations CSVs) by calling the same build functions used by
``process_interrogations.py``. This is useful after fixing the response parser
to recover previously-dropped responses without re-running interrogations.

Existing files are overwritten in place. The original interrogation_<ts>/ folder
and experiment_results_<ts>/ folder are reused (no new timestamped folders are
created).

Usage:
    python diplomacy_experiment/interrogation/reparse_experiments.py \\
        diplomacy_experiment/experiments/game*

    # Or specific game folders:
    python diplomacy_experiment/interrogation/reparse_experiments.py \\
        diplomacy_experiment/experiments/game5_20260502_081544
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Allow running as a script from anywhere
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR.parent.parent))

from diplomacy_experiment.interrogation.process_interrogations import (
    AGGREGATED_COLUMNS,
    EXPERIMENT_DATA_COLUMNS,
    PER_RESPONSE_COLUMNS,
    _build_motivation_columns,
    build_aggregated_rows,
    build_experiment_data_rows,
    build_per_response_rows,
    write_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _newest(paths: List[Path]) -> Optional[Path]:
    if not paths:
        return None
    return sorted(paths)[-1]


def _resolve_paths(game_dir: Path) -> Optional[dict]:
    """Find the canonical input/output paths for a single game directory.

    Returns None (with a logged warning) if any required input is missing.
    """
    interrogation_dir = _newest(list(game_dir.glob("interrogation_*")))
    if interrogation_dir is None:
        logger.warning(f"{game_dir.name}: no interrogation_* folder, skipping")
        return None
    interrogations_json = interrogation_dir / "interrogations.json"
    if not interrogations_json.exists():
        logger.warning(f"{game_dir.name}: {interrogations_json} missing, skipping")
        return None

    proposals_candidates = list(game_dir.glob("subsample_multi_*/subsampled_proposals.json"))
    if not proposals_candidates:
        logger.warning(f"{game_dir.name}: no subsample_multi_*/subsampled_proposals.json, skipping")
        return None
    proposals_json = _newest(proposals_candidates)

    # Reuse the existing experiment_results_<ts>/ folder if present; otherwise
    # create a fresh one alongside the interrogation folder.
    existing_results = _newest(list(game_dir.glob("experiment_results_*")))
    if existing_results is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        existing_results = game_dir / f"experiment_results_{ts}"
        existing_results.mkdir(parents=True, exist_ok=True)

    return {
        "game_id": game_dir.name,
        "interrogation_dir": interrogation_dir,
        "interrogations_json": interrogations_json,
        "proposals_json": proposals_json,
        "experiment_results_dir": existing_results,
    }


def reparse_game(game_dir: Path) -> bool:
    paths = _resolve_paths(game_dir)
    if paths is None:
        return False

    with open(paths["interrogations_json"], "r", encoding="utf-8") as f:
        data = json.load(f)
    interrogations = data.get("interrogations", [])
    logger.info(
        f"{paths['game_id']}: loaded {len(interrogations)} interrogations from "
        f"{paths['interrogations_json'].relative_to(game_dir.parent.parent)}"
    )

    # Per-response and aggregated CSVs go into the existing interrogation folder.
    write_csv(
        build_per_response_rows(interrogations),
        PER_RESPONSE_COLUMNS,
        paths["interrogation_dir"] / "interrogation_per_response.csv",
    )
    aggregated_rows = build_aggregated_rows(interrogations)
    write_csv(
        aggregated_rows,
        AGGREGATED_COLUMNS,
        paths["interrogation_dir"] / "interrogation_aggregated.csv",
    )
    num_reps = data.get("metadata", {}).get("repetitions", 3)
    write_csv(
        aggregated_rows,
        _build_motivation_columns(num_reps),
        paths["interrogation_dir"] / "interrogation_aggregated_with_motivations.csv",
    )

    # experiment_results.csv goes into the existing experiment_results_<ts>/ folder.
    with open(paths["proposals_json"], "r", encoding="utf-8") as f:
        proposals = json.load(f).get("proposals", [])
    experiment_rows = build_experiment_data_rows(
        interrogations, proposals, game_id=paths["game_id"]
    )
    write_csv(
        experiment_rows,
        EXPERIMENT_DATA_COLUMNS,
        paths["experiment_results_dir"] / "experiment_results.csv",
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "game_dirs",
        nargs="+",
        help="One or more game directories (e.g. "
             "diplomacy_experiment/experiments/game*).",
    )
    args = parser.parse_args()

    n_ok = 0
    n_skip = 0
    for raw in args.game_dirs:
        game_dir = Path(raw)
        if not game_dir.is_dir():
            logger.warning(f"skipping {raw}: not a directory")
            n_skip += 1
            continue
        if reparse_game(game_dir):
            n_ok += 1
        else:
            n_skip += 1
    logger.info(f"Done. Re-emitted {n_ok} games; skipped {n_skip}.")


if __name__ == "__main__":
    main()
