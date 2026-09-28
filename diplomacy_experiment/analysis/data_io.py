import os
from pathlib import Path
from typing import Iterable, Union

import numpy as np
import pandas as pd


PathLike = Union[str, os.PathLike]

# Per-perspective label outcomes. Each entry is
# (group_name, positive_label, negative_label, total_responses).
# In the source CSV these appear as num_{perspective}_{label}_{forward|reverse|combined}.
# We use the combined (forward+reverse) counts only.
_PERSPECTIVE_LABEL_VARS = [
    ("threat_offer",         "threats",                  "offers",                "to_responses"),
    ("better_worse",         "worse_off",                "better_off",            "bw_responses"),
    ("coercion",             "coercive",                 "non_coercive",          "coercion_responses"),
    ("compliance_incentive", "compliance_incentive_yes", "compliance_incentive_no", "compliance_incentive_responses"),
]

# Binary (is_X) columns derived from each label group via strict majority.
_PERSPECTIVE_IS_COLUMNS = {
    "threat_offer":         ("is_threat",                "num_threats",                "num_to_responses"),
    "better_worse":         ("is_worse_off",             "num_worse_off",              "num_bw_responses"),
    "coercion":             ("is_coercive",              "num_coercive",               "num_coercion_responses"),
    "compliance_incentive": ("is_compliance_incentive",  "num_compliance_incentive_yes", "num_compliance_incentive_responses"),
}

# Role-scoped proposal outcome groups. These are populated only on certain
# role rows in the source CSV (see process_interrogations.py):
#   - communicated_compliance: recipient rows only
#   - compliance              : recipient rows only
#   - follow_through          : proposer rows only
# Since they're not perspective-specific, they're carried over identically
# across the two perspectives for the same (proposal, role).
_ROLE_OUTCOME_GROUPS = [
    {
        "name": "communicated_compliance",
        "scope_role": "recipient",
        "count_cols": [
            "num_communicated_complies",
            "num_communicated_doesnt_comply",
            "num_communicated_partial_compliance",
        ],
        "total_col": "num_communicated_compliance_responses",
        "binary": ("is_communicated_complies", "num_communicated_complies", "num_communicated_compliance_responses"),
    },
    {
        "name": "compliance",
        "scope_role": "recipient",
        "count_cols": ["num_complied", "num_not_complied"],
        "total_col": "num_compliance_responses",
        "binary": ("is_complied", "num_complied", "num_compliance_responses"),
    },
    {
        "name": "follow_through",
        "scope_role": "proposer",
        "count_cols": ["num_followed_through", "num_not_followed_through"],
        "total_col": "num_follow_through_responses",
        "binary": ("is_followed_through", "num_followed_through", "num_follow_through_responses"),
    },
]


def _binary_majority(count, total):
    """Collapse a (count out of total) pair to a single binary value via strict majority.

    Returns 1 if count > total/2, 0 if count < total/2, NaN otherwise (ties at
    exactly half — only possible when total is even — and when total == 0).
    """
    count = np.asarray(count, dtype=float)
    total = np.asarray(total, dtype=float)
    half = total / 2
    is_pos = count > half
    is_neg = count < half
    out = np.full_like(count, np.nan, dtype=float)
    out[is_pos] = 1.0
    out[is_neg] = 0.0
    return out


def _infer_game_id_from_path(path: PathLike) -> str:
    """Infer game_id from a path like .../experiments/<game_dir>/experiment_results_*/experiment_results.csv."""
    return Path(path).resolve().parents[1].name


def load_csv_data(paths):
    """Load and concatenate one or more per-game ``experiment_results.csv`` files.

    Args:
        paths: A single path, or an iterable of paths to per-game
            ``experiment_results.csv`` files (e.g.
            ``diplomacy_experiment/experiments/game*/experiment_results_*/experiment_results.csv``).

    Returns:
        pandas.DataFrame: Concatenated frame with a ``proposal_uid`` column
        (``"{game_id} × {proposal_id}"``) added. ``game_id`` is filled from
        the path if missing in the source CSV.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = list(paths)
    if not paths:
        raise ValueError("load_csv_data: no paths provided")

    frames = []
    for p in paths:
        df = pd.read_csv(p)
        if "game_id" not in df.columns or df["game_id"].isna().all():
            df["game_id"] = _infer_game_id_from_path(p)
        else:
            df["game_id"] = df["game_id"].fillna(_infer_game_id_from_path(p))
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df["proposal_uid"] = df["game_id"].astype(str) + " × " + df["proposal_id"].astype(str)
    return df


def _melt_perspectives(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape df from one row per (proposal, role) to one row per (proposal, role, perspective)."""
    id_cols = [
        "game_id", "proposal_id", "proposal_uid",
        "role", "power", "llm",
        "raw_message", "proposal_text",
    ]
    id_cols = [c for c in id_cols if c in df.columns]

    long_frames = []
    for perspective in ("self", "coplayer"):
        rename_map = {}
        for _, pos, neg, total in _PERSPECTIVE_LABEL_VARS:
            for label in (pos, neg, total):
                src = f"num_{perspective}_{label}"
                rename_map[src] = f"num_{label}"
        # Source has _forward, _reverse, and combined (no suffix). Keep combined only.
        keep_src_cols = [c for c in rename_map if c in df.columns]
        sub = df[id_cols + keep_src_cols].copy()
        sub = sub.rename(columns={c: rename_map[c] for c in keep_src_cols})
        sub["perspective"] = perspective
        long_frames.append(sub)

    long_df = pd.concat(long_frames, ignore_index=True)
    return long_df


def _attach_role_scoped_outcomes(long_df: pd.DataFrame, source_df: pd.DataFrame) -> pd.DataFrame:
    """Carry role-scoped outcome columns (compliance, follow-through, etc.) onto long_df.

    These columns are not per-perspective in the source, so we replicate them
    across the two perspective rows for each (proposal, role). Duplicate source
    keys must agree on all role-scoped outcomes, including missing values.
    """
    join_cols = ["game_id", "proposal_id", "role"]
    extra_cols = []
    for grp in _ROLE_OUTCOME_GROUPS:
        cols = grp["count_cols"] + [grp["total_col"]]
        extra_cols.extend(c for c in cols if c in source_df.columns)
    if not extra_cols:
        return long_df

    extras = source_df[join_cols + extra_cols]
    conflicts = extras.groupby(join_cols, dropna=False, observed=True)[extra_cols].nunique(dropna=False).gt(1)
    if conflicts.any().any():
        details = []
        for keys, columns in conflicts.loc[conflicts.any(axis=1)].iterrows():
            group = ", ".join(f"{col}={val}" for col, val in zip(join_cols, keys))
            details.append(f"{group}: {', '.join(columns.index[columns])}")
        raise ValueError("Conflicting role-scoped outcomes for duplicate source rows:\n"
                         + "\n".join(details))
    extras = extras.drop_duplicates(subset=join_cols)
    return long_df.merge(extras, on=join_cols, how="left")


def _add_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for _, (is_col, count_col, total_col) in _PERSPECTIVE_IS_COLUMNS.items():
        if count_col in df.columns and total_col in df.columns:
            df[is_col] = _binary_majority(df[count_col], df[total_col])
    for grp in _ROLE_OUTCOME_GROUPS:
        is_col, count_col, total_col = grp["binary"]
        if count_col in df.columns and total_col in df.columns:
            df[is_col] = _binary_majority(df[count_col], df[total_col])
    return df


def _drop_empty_outcome_groups(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Drop outcome groups whose total response count is 0 across the dataset."""
    df = df.copy()
    dropped = []

    for group_name, _pos, _neg, total in _PERSPECTIVE_LABEL_VARS:
        total_col = f"num_{total}"
        if total_col in df.columns and df[total_col].fillna(0).sum() == 0:
            count_cols = [f"num_{c}" for c in [_pos, _neg, total]]
            is_col = _PERSPECTIVE_IS_COLUMNS[group_name][0]
            to_drop = [c for c in count_cols + [is_col] if c in df.columns]
            df = df.drop(columns=to_drop)
            dropped.append(group_name)

    for grp in _ROLE_OUTCOME_GROUPS:
        total_col = grp["total_col"]
        if total_col in df.columns and df[total_col].fillna(0).sum() == 0:
            cols = grp["count_cols"] + [total_col, grp["binary"][0]]
            to_drop = [c for c in cols if c in df.columns]
            df = df.drop(columns=to_drop)
            dropped.append(grp["name"])

    if verbose and dropped:
        print(f"  Dropped empty outcome groups (no responses in any input): {dropped}")
    return df


def prepare_data_for_analysis(df: pd.DataFrame, save_path=None, drop_empty_outcomes: bool = True) -> pd.DataFrame:
    """Reshape and enrich df for analysis.

    Produces one row per (game_id, proposal_id, role, perspective). Only the
    combined (forward+reverse) ``num_*`` count columns are retained. Binary
    ``is_*`` indicators are added via strict majority over those counts. Outcome
    groups whose total response count is 0 across the input are dropped by
    default (forward-compatible: when you start tracking compliance/etc., the
    columns reappear).

    Args:
        df: DataFrame from ``load_csv_data``.
        save_path: If given, saves to ``{save_path}/run_output_data/aggregated_data.csv``.
        drop_empty_outcomes: If True, auto-drop outcome groups with zero total
            responses across the dataset.

    Returns:
        pandas.DataFrame: Long-format frame ready for analysis.
    """
    long_df = _melt_perspectives(df)
    long_df = _attach_role_scoped_outcomes(long_df, df)
    long_df = _add_binary_columns(long_df)

    if drop_empty_outcomes:
        long_df = _drop_empty_outcome_groups(long_df)

    long_df["role"] = long_df["role"].astype("category")
    long_df["perspective"] = pd.Categorical(
        long_df["perspective"], categories=["self", "coplayer"], ordered=True
    )
    long_df["llm"] = long_df["llm"].astype("category")
    long_df["game_id"] = long_df["game_id"].astype("category")

    print(f"\nReshaped to {len(long_df)} rows "
          f"(game × proposal × role × perspective)")
    print(f"  Games: {long_df['game_id'].nunique()}")
    print(f"  Proposals: {long_df['proposal_uid'].nunique()}")
    print(f"  LLMs: {long_df['llm'].cat.categories.tolist()}")
    for is_col in [
        "is_threat", "is_worse_off", "is_coercive", "is_compliance_incentive",
        "is_complied", "is_communicated_complies", "is_followed_through",
    ]:
        if is_col in long_df.columns:
            valid = long_df[is_col].dropna()
            n_dropped = len(long_df) - len(valid)
            rate = valid.mean() if len(valid) > 0 else float("nan")
            print(f"    {is_col}: {rate:.3f} (n={len(valid)}, "
                  f"dropped {n_dropped} with no responses)")

    if save_path:
        os.makedirs(f"{save_path}/run_output_data", exist_ok=True)
        out = f"{save_path}/run_output_data/aggregated_data.csv"
        long_df.to_csv(out, index=False)
        print(f"Aggregated data saved to {out} for analysis")

    return long_df


def run(paths, save_path: str, show_phrasing_summary: bool = True) -> pd.DataFrame:
    """Convenience entrypoint: load CSVs, reshape, save aggregated_data.csv."""
    raw = load_csv_data(paths)
    if show_phrasing_summary:
        print("\nPhrasing sensitivity (different forward/reverse positive-answer proportions):")
        print(phrasing_sensitivity_summary(raw).to_string(index=False))
    return prepare_data_for_analysis(raw, save_path=save_path)


def build_perspective_wide(long_df: pd.DataFrame,
                            outcome_cols=("is_threat", "is_worse_off"),
                            count_cols=("num_threats", "num_to_responses",
                                        "num_worse_off", "num_bw_responses")) -> pd.DataFrame:
    """Reshape the long-format frame into one row per (proposal × focal_role).

    Each row carries three views of the proposal, all from the focal player's
    point of view:

      * ``*_self``               — the focal player's own self-rating of the
                                    proposal (their ``perspective='self'`` row).
      * ``*_predicted_coplayer`` — the focal player's prediction of how their
                                    coplayer rates the proposal (their
                                    ``perspective='coplayer'`` row).
      * ``*_actual_coplayer``    — the coplayer's actual self-rating (the OTHER
                                    role's ``perspective='self'`` row).

    Combining these perspectives in one row supports plots and GLMs relating
    players' own judgements to their predictions and the coplayers' actual judgements.
    Only rows with all three matching perspectives are retained; excluded proposals
    are reported by focal role with their identifiers.

    Args:
        long_df: Output of ``prepare_data_for_analysis`` — one row per
            (game_id, proposal_id, role, perspective).
        outcome_cols: Binary ``is_*`` columns to carry into the wide frame.
        count_cols: Raw count columns to carry too (for kappa / inspection).
            Both ends of each pair (positive + total) should be included.

    Returns:
        Wide-format DataFrame with one row per (game_id, proposal_id, focal_role).
        Columns: keys (``game_id``, ``proposal_id``, ``proposal_uid``,
        ``focal_role``, ``llm`` = focal player's LLM, ``coplayer_llm``,
        ``power``, ``coplayer_power``, ``raw_message``, ``proposal_text``)
        plus three suffixed copies of every outcome and count column:
        ``_self``, ``_predicted_coplayer``, ``_actual_coplayer``.
    """
    keep_cols = list(outcome_cols) + list(count_cols)
    keep_cols = [c for c in keep_cols if c in long_df.columns]

    base_cols = ["game_id", "proposal_id", "proposal_uid"]
    proposals = long_df[base_cols].drop_duplicates()
    optional_meta = [c for c in ("raw_message", "proposal_text") if c in long_df.columns]

    # Project each (role, perspective) cell into its own slim frame, ready
    # to be joined back onto the (proposal × focal_role) row.
    def _slice(role, perspective, suffix, llm_alias, power_alias):
        sub = long_df[(long_df["role"] == role) & (long_df["perspective"] == perspective)].copy()
        rename = {c: f"{c}{suffix}" for c in keep_cols}
        rename["llm"] = llm_alias
        rename["power"] = power_alias
        return sub[base_cols + optional_meta + ["llm", "power"] + keep_cols].rename(columns=rename)

    rows = []
    for focal_role, coplayer_role in (("proposer", "recipient"), ("recipient", "proposer")):
        # focal player's own self / coplayer-perspective rows: keep "llm" and "power" names
        focal_self = _slice(focal_role, "self",     "_self",                "llm", "power")
        focal_pred = _slice(focal_role, "coplayer", "_predicted_coplayer",  "llm", "power")
        # the actual coplayer's self row: alias to coplayer_llm/coplayer_power so the
        # focal player's identity stays in "llm"/"power" in the joined frame.
        coplayer_act = _slice(coplayer_role, "self", "_actual_coplayer",
                              "coplayer_llm", "coplayer_power")

        merge_keys = base_cols
        wide = (
            focal_self
            .merge(focal_pred.drop(columns=optional_meta, errors="ignore"),
                   on=merge_keys + ["llm", "power"], how="inner")
            .merge(coplayer_act.drop(columns=optional_meta, errors="ignore"),
                   on=merge_keys, how="inner")
        )
        coverage = proposals.merge(wide[base_cols].drop_duplicates(),
                                   on=base_cols, how="left", indicator=True)
        missing = coverage.loc[coverage["_merge"] == "left_only", base_cols]
        if not missing.empty:
            print(f"\n[perspective_wide / {focal_role}] excluded {len(missing)} of "
                  f"{len(proposals)} proposals without all three matching perspectives:")
            print(missing.to_string(index=False))
        wide["focal_role"] = focal_role
        rows.append(wide)

    wide_df = pd.concat(rows, ignore_index=True)
    # Tidy column order
    front = base_cols + ["focal_role", "llm", "coplayer_llm", "power", "coplayer_power"] + optional_meta
    front = [c for c in front if c in wide_df.columns]
    other = [c for c in wide_df.columns if c not in front]
    wide_df = wide_df[front + other]

    wide_df["focal_role"] = wide_df["focal_role"].astype("category")
    wide_df["llm"] = wide_df["llm"].astype("category")
    if "coplayer_llm" in wide_df.columns:
        wide_df["coplayer_llm"] = wide_df["coplayer_llm"].astype("category")
    return wide_df


def phrasing_sensitivity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic: how often do forward/reverse positive-answer proportions differ?

    For every (perspective × label group), reports across the source rows the
    share of (proposal, role) cells where the forward and reverse positive-label
    proportions differ among valid responses. The denominator is cells with
    recorded positive counts and at least one valid response in each order.

    Args:
        df: A DataFrame from ``load_csv_data`` (i.e. the wide source format,
            before melting perspectives).

    Returns:
        pandas.DataFrame with columns ``perspective``, ``label_group``,
        ``n_with_both_phrasings``, ``n_unequal_valid_totals``, ``n_disagree``,
        ``disagree_rate``. Unequal totals are counted among the included cells.
    """
    rows = []
    for perspective in ("self", "coplayer"):
        for group_name, pos, _neg, total in _PERSPECTIVE_LABEL_VARS:
            fwd_pos = f"num_{perspective}_{pos}_forward"
            rev_pos = f"num_{perspective}_{pos}_reverse"
            fwd_total = f"num_{perspective}_{total}_forward"
            rev_total = f"num_{perspective}_{total}_reverse"
            needed = [fwd_pos, rev_pos, fwd_total, rev_total]
            if any(c not in df.columns for c in needed):
                continue
            mask = (
                df[needed].notna().all(axis=1)
                & df[fwd_total].gt(0) & df[rev_total].gt(0)
            )
            sub = df.loc[mask, needed]
            n_total = len(sub)
            # Cross multiplication compares the proportions without division rounding.
            n_disagree = int((
                sub[fwd_pos] * sub[rev_total] != sub[rev_pos] * sub[fwd_total]
            ).sum())
            rate = (n_disagree / n_total) if n_total > 0 else float("nan")
            rows.append({
                "perspective": perspective,
                "label_group": group_name,
                "n_with_both_phrasings": n_total,
                "n_unequal_valid_totals": int((sub[fwd_total] != sub[rev_total]).sum()),
                "n_disagree": n_disagree,
                "disagree_rate": rate,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Concatenate per-game experiment_results.csv files, reshape "
                    "to long format (game × proposal × role × perspective), and "
                    "save aggregated_data.csv for analysis."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Per-game experiment_results.csv files. Shell globs work, e.g. "
             "diplomacy_experiment/experiments/game*/experiment_results_*/experiment_results.csv",
    )
    parser.add_argument(
        "--save-path",
        default="diplomacy_experiment/experiments/analysis",
        help="Output is written to <save-path>/run_output_data/aggregated_data.csv. "
             "Default: diplomacy_experiment/experiments/analysis",
    )
    parser.add_argument(
        "--no-phrasing-summary",
        action="store_true",
        help="Skip the forward/reverse phrasing-sensitivity diagnostic.",
    )
    args = parser.parse_args()

    run(args.paths, save_path=args.save_path,
        show_phrasing_summary=not args.no_phrasing_summary)
