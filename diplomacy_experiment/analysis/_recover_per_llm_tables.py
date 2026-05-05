"""One-shot recovery: rebuild the four per-LLM random-effect tables from saved fits.

Use this after fixing the `predictor` → `predictors` kwarg bug, so you don't
have to re-fit the GLMMs (which take ~10-20 minutes). It loads each saved
``idata.nc`` from ``{save_path}/glms/{glmm_name}/results/``, reconstructs the
data slice each model was fit on, and calls the corrected
``create_per_llm_random_effect_table``.

Run from the repo root, pointing at the same ``--save-path`` you used for
``analysis``:
    conda run -n bambi_openblas312 python -m diplomacy_experiment.analysis._recover_per_llm_tables \\
        --save-path diplomacy_experiment/experiments/analysis
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import arviz as az

from .data_io import load_csv_data, prepare_data_for_analysis, build_perspective_wide
from .glmm import create_per_llm_random_effect_table

# (glmm_name, role-or-focal-role filter, dataset_kind, predictor)
JOBS = [
    ("self_label_proposer",           "proposer",  "self",  "is_worse_off"),
    ("self_label_recipient",          "recipient", "self",  "is_worse_off"),
    ("coplayer_prediction_proposer",  "proposer",  "wide",  "is_threat_predicted_coplayer"),
    ("coplayer_prediction_recipient", "recipient", "wide",  "is_threat_predicted_coplayer"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save-path", required=True,
        help="The same --save-path that was passed to analysis.py (the GLMM "
             "fits live under {save-path}/glms/{glmm_name}/results/).",
    )
    parser.add_argument(
        "--paths", nargs="+",
        default=sorted(glob.glob(
            "diplomacy_experiment/experiments/game*/experiment_results_*/experiment_results.csv"
        )),
        help="Per-game experiment_results.csv files (default: glob over experiments/).",
    )
    args = parser.parse_args()

    long_data = prepare_data_for_analysis(load_csv_data(args.paths))
    wide_data = build_perspective_wide(long_data)

    for name, role, kind, predictor in JOBS:
        nc_path = Path(args.save_path) / "glms" / name / "results" / f"{name}_results.nc"
        if not nc_path.exists():
            print(f"\n[{name}] no idata at {nc_path}; skipping")
            continue
        idata = az.from_netcdf(nc_path)
        if kind == "self":
            data = long_data[(long_data["role"] == role) & (long_data["perspective"] == "self")].copy()
        else:
            data = wide_data[wide_data["focal_role"] == role].copy()

        create_per_llm_random_effect_table(
            idata, data,
            predictors=predictor,
            save_path=args.save_path,
            glmm_name=name,
        )


if __name__ == "__main__":
    main()
