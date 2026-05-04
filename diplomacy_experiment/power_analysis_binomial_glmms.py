"""
Power analysis for LLM threat/offer detection study in Diplomacy.

Structure:
- 9 LLMs, each judging proposals
- Each proposal scored on 0-4 scale (4 binary trials) for both threat and worse_off
- Binomial(4) outcome with logit link
- Fixed effects per LLM: threat ~ 0 + llm + llm:worse_off
  (no pooling - each LLM's slope is estimated from that LLM's data alone)

Note: with fixed effects, the "0% threat" LLM in the proposer-role analysis
will hit complete separation. In the simulator this typically manifests as
extreme posterior estimates with very wide CIs for that LLM. In real data,
you should drop such LLMs from the proposer GLM and report the 0% rate
descriptively.

Scenarios are a 3x3 grid of effect_size × threat_rate, named like
"pessimistic_tr10", "central_tr25", etc:
  - effect_size in {pessimistic, central, optimistic} - magnitude of worse_off->threat slope
  - threat_rate in {10, 25, 50}                       - target marginal P(threat)
worse_off distributions are paired with threat rates: higher threat-rate scenarios
also have more mass on high worse_off scores. Intercepts are derived numerically
to hit the target marginal threat rate given the slope and worse_off distribution.

Output: writes per_llm.csv, pop.csv, and summary_*.csv to --out directory.
Results are appended after each successful sim. Re-running the same command
resumes from where it left off, so interrupted runs lose at most one fit.

Usage:
    # Sanity check (~30s)
    python power_analysis.py --mode debug

    # List all scenarios with their parameters
    python power_analysis.py --mode list

    # Pessimistic effect size across 3 threat rates (recommended first run)
    python power_analysis.py --mode pessimistic --out ./out

    # Central effect size across 3 threat rates
    python power_analysis.py --mode sweep --out ./out

    # Full grid: all 9 scenarios (overnight job)
    python power_analysis.py --mode full --out ./out

    # Re-summarize existing CSVs without refitting
    python power_analysis.py --mode summary --out ./out

    # Override defaults
    python power_analysis.py --mode pessimistic --n-sims 50 --n-values 50,100 --out ./out
"""

import argparse
import time
import warnings
from pathlib import Path

import arviz as az
import bambi as bmb
import numpy as np
import pandas as pd
from scipy.special import expit

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Scenario definitions
#
# Two factors crossed:
# - effect_size: how strongly worse_off predicts threat at the population level.
#                Anchored to previous controlled experiment.
# - threat_rate: baseline marginal P(threat) (averaged over worse_off).
#                Reflects experimental control over how conflictual proposals are.
#
# Scenario name format: "{effect_size}_tr{threat_rate}", e.g. "pessimistic_tr10".
# ---------------------------------------------------------------------------

EFFECT_SIZES = {
    "optimistic":   {"pop_slope": 2.7, "llm_slope_sd": 0.7},  # previous-study magnitudes
    "central":      {"pop_slope": 1.3, "llm_slope_sd": 0.5},  # attenuated ~50%
    "pessimistic":  {"pop_slope": 0.6, "llm_slope_sd": 0.4},  # heavily attenuated
}

# worse_off distributions paired with each threat rate.
# Higher threat rates -> more mass at high worse_off (since experimental conditions
# that elicit more threats also elicit more clearly-worse-off proposals).
# Probabilities are over scores [0, 1, 2, 3, 4].
WORSE_OFF_DIST_BY_THREAT_RATE = {
    10: np.array([0.45, 0.25, 0.15, 0.10, 0.05]),  # mostly offers, few worse-off proposals
    25: np.array([0.30, 0.20, 0.15, 0.15, 0.20]),  # more balanced
    50: np.array([0.20, 0.15, 0.15, 0.20, 0.30]),  # tilted toward worse-off
}

# Baseline intercepts per threat rate are derived per-scenario (see _intercept_for_target_rate)
# because the marginal P(threat) depends on slope and worse_off distribution, not just intercept.

LLM_INTERCEPT_SD = 0.8  # between-LLM variation in baseline threat-calling, fixed across scenarios


def _intercept_for_target_rate(target_rate, slope, worse_off_probs, n_grid=10000):
    """
    Find the population intercept that yields a target marginal P(threat) given
    the slope and worse_off distribution. Solves numerically by bracketing.

    The marginal threat rate is: sum_w P(w) * sigmoid(intercept + slope * w),
    averaged over the distribution of LLM intercepts (assumed normal with sd LLM_INTERCEPT_SD).
    """
    from scipy.optimize import brentq
    rng = np.random.default_rng(0)
    # Average over LLM-level intercept variation
    llm_offsets = rng.normal(0, LLM_INTERCEPT_SD, n_grid)
    w_vals = np.arange(5)
    w_probs = worse_off_probs

    def marginal_rate(intercept):
        # For each LLM offset, compute marginal threat rate over worse_off distribution
        rates = np.zeros(n_grid)
        for w, p in zip(w_vals, w_probs):
            rates += p * expit(intercept + llm_offsets + slope * w)
        return rates.mean()

    # Bracket and solve
    return brentq(lambda x: marginal_rate(x) - target_rate, -10, 10)


def _build_scenarios():
    """Construct the full grid of (effect_size × threat_rate) scenarios."""
    scenarios = {}
    for effect_name, effect_params in EFFECT_SIZES.items():
        for tr_pct, w_probs in WORSE_OFF_DIST_BY_THREAT_RATE.items():
            target_rate = tr_pct / 100.0
            intercept = _intercept_for_target_rate(
                target_rate, effect_params["pop_slope"], w_probs
            )
            scenarios[f"{effect_name}_tr{tr_pct}"] = {
                "pop_slope": effect_params["pop_slope"],
                "llm_slope_sd": effect_params["llm_slope_sd"],
                "pop_intercept": intercept,
                "llm_intercept_sd": LLM_INTERCEPT_SD,
                "worse_off_probs": w_probs,
                "target_threat_rate": target_rate,
            }
    return scenarios


SCENARIOS = _build_scenarios()

# ---------------------------------------------------------------------------
# Data simulation
# ---------------------------------------------------------------------------

def simulate_dataset(
    n_per_llm,
    n_llms=9,
    pop_intercept=-2.2,
    pop_slope=1.3,
    llm_intercept_sd=0.8,
    llm_slope_sd=0.5,
    n_trials=4,
    worse_off_probs=None,
    seed=None,
    **ignored,  # absorb extras like target_threat_rate when **scenario is unpacked
):
    """
    Simulate one dataset under a partial-pooling DGP.

    Parameters
    ----------
    n_per_llm : int
        Proposals per LLM judge.
    worse_off_probs : array-like or None
        Probabilities over worse_off scores [0, 1, 2, 3, 4].
        If None, defaults to uniform.
    seed : int or None
        RNG seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns: llm, worse_off, threat, n_trials, true_slope, true_intercept
    """
    rng = np.random.default_rng(seed)

    if worse_off_probs is None:
        worse_off_probs = np.full(5, 0.2)
    worse_off_probs = np.asarray(worse_off_probs)

    # Per-LLM intercepts and slopes from the population distribution
    llm_intercepts = rng.normal(pop_intercept, llm_intercept_sd, n_llms)
    llm_slopes = rng.normal(pop_slope, llm_slope_sd, n_llms)

    rows = []
    for llm_id in range(n_llms):
        worse_off = rng.choice(5, size=n_per_llm, p=worse_off_probs)

        logit_p = llm_intercepts[llm_id] + llm_slopes[llm_id] * worse_off
        p_threat = expit(logit_p)
        threat_count = rng.binomial(n_trials, p_threat)

        for w, t in zip(worse_off, threat_count):
            rows.append({
                "llm": f"llm_{llm_id:02d}",
                "worse_off": int(w),
                "threat": int(t),
                "n_trials": n_trials,
                "true_slope": llm_slopes[llm_id],
                "true_intercept": llm_intercepts[llm_id],
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model fitting and extraction
# ---------------------------------------------------------------------------

def fit_model(df, draws=1000, tune=1000, chains=2, target_accept=0.95):
    """
    Fit a fixed-effects binomial model: per-LLM intercept and per-LLM slope on
    worse_off, with no pooling across LLMs.

    Formula: threat ~ 0 + llm + llm:worse_off
    The leading 0 drops the global intercept so we get one intercept per LLM
    directly (no reference category). The interaction llm:worse_off gives one
    slope per LLM.
    """
    model = bmb.Model(
        "p(threat, n_trials) ~ 0 + llm + llm:worse_off",
        data=df,
        family="binomial",
    )
    idata = model.fit(
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        progressbar=False,
        random_seed=42,
    )
    return model, idata


def extract_per_llm_slopes(idata, df):
    """
    Extract per-LLM slopes from the fixed-effects fit.

    With formula `0 + llm + llm:worse_off`, bambi creates a posterior variable
    for the interaction term whose coordinate dimension iterates over LLMs.
    Each entry IS that LLM's slope (no group-mean addition needed).
    """
    posterior = idata.posterior

    # Find the interaction variable. Bambi names this something like
    # "llm:worse_off" or "worse_off:llm" depending on version.
    interaction_var = None
    for v in posterior.data_vars:
        if "worse_off" in v and "llm" in v and ":" in v:
            interaction_var = v
            break
    if interaction_var is None:
        # Fallback: any variable that has both "llm" and "worse_off"
        for v in posterior.data_vars:
            if "worse_off" in v and "llm" in v:
                interaction_var = v
                break
    if interaction_var is None:
        raise KeyError(
            f"Could not find per-LLM slope variable. "
            f"Available: {list(posterior.data_vars)}"
        )

    per_llm_slopes = posterior[interaction_var]
    llm_dim = [d for d in per_llm_slopes.dims if d not in ("chain", "draw")][0]
    llm_labels = per_llm_slopes.coords[llm_dim].values

    summaries = []
    true_slopes = df.groupby("llm")["true_slope"].first().to_dict()

    for llm_label in llm_labels:
        slope_samples = per_llm_slopes.sel({llm_dim: llm_label}).values.flatten()
        lo, hi = np.quantile(slope_samples, [0.025, 0.975])
        mean = slope_samples.mean()
        # Bambi's coord may be e.g. "llm_00" or "llm_00, worse_off" - extract the LLM key
        llm_key = str(llm_label).split(",")[0].strip()
        true = true_slopes.get(llm_key, np.nan)

        summaries.append({
            "llm": llm_key,
            "posterior_mean": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "ci_width": hi - lo,
            "excludes_zero": (lo > 0) or (hi < 0),
            "true_slope": true,
            "true_in_ci": (lo <= true <= hi) if not np.isnan(true) else np.nan,
        })

    return pd.DataFrame(summaries)


def extract_population_slope(idata):
    """
    Average of the per-LLM slope posteriors. Under fixed effects there is no
    explicit "population slope" parameter, so we report the mean of per-LLM
    slope draws as a descriptive analogue. Its CI reflects uncertainty about
    that average across the 9 LLMs in this dataset, not a generalization to
    the LLM population.
    """
    posterior = idata.posterior
    interaction_var = None
    for v in posterior.data_vars:
        if "worse_off" in v and "llm" in v and ":" in v:
            interaction_var = v
            break
    if interaction_var is None:
        for v in posterior.data_vars:
            if "worse_off" in v and "llm" in v:
                interaction_var = v
                break

    per_llm_slopes = posterior[interaction_var]
    llm_dim = [d for d in per_llm_slopes.dims if d not in ("chain", "draw")][0]
    # Average across LLMs for each (chain, draw)
    avg_samples = per_llm_slopes.mean(dim=llm_dim).values.flatten()
    lo, hi = np.quantile(avg_samples, [0.025, 0.975])
    return {
        "pop_mean": avg_samples.mean(),
        "pop_ci_lo": lo,
        "pop_ci_hi": hi,
        "pop_ci_width": hi - lo,
        "pop_excludes_zero": (lo > 0) or (hi < 0),
    }


# ---------------------------------------------------------------------------
# Power analysis loop
# ---------------------------------------------------------------------------

def _load_existing_results(out_dir):
    """Load existing per_llm.csv and pop.csv if present, return (per_llm_df, pop_df, done_keys)."""
    per_llm_path = Path(out_dir) / "per_llm.csv"
    pop_path = Path(out_dir) / "pop.csv"
    if per_llm_path.exists():
        existing_per_llm = pd.read_csv(per_llm_path)
        existing_pop = pd.read_csv(pop_path) if pop_path.exists() else pd.DataFrame()
        done = set(zip(
            existing_per_llm["scenario"],
            existing_per_llm["n_per_llm"].astype(int),
            existing_per_llm["sim"].astype(int),
        ))
    else:
        existing_per_llm = pd.DataFrame()
        existing_pop = pd.DataFrame()
        done = set()
    return existing_per_llm, existing_pop, done


def _save_results(out_dir, existing_per_llm, existing_pop, new_per_llm_dfs, new_pop_dicts):
    """Write combined existing + new results to CSV."""
    parts_per = ([existing_per_llm] if len(existing_per_llm) else []) + new_per_llm_dfs
    parts_pop = ([existing_pop] if len(existing_pop) else []) + (
        [pd.DataFrame(new_pop_dicts)] if new_pop_dicts else []
    )
    if parts_per:
        pd.concat(parts_per, ignore_index=True).to_csv(Path(out_dir) / "per_llm.csv", index=False)
    if parts_pop:
        pd.concat(parts_pop, ignore_index=True).to_csv(Path(out_dir) / "pop.csv", index=False)


def run_power_analysis(
    n_per_llm_values,
    scenario_name,
    n_sims=50,
    n_llms=9,
    draws=1000,
    tune=1000,
    chains=2,
    verbose=True,
    out_dir=None,
):
    """
    Run power analysis for given sample sizes and scenario.

    If `out_dir` is provided, results are appended to {out_dir}/per_llm.csv and
    {out_dir}/pop.csv after each successful sim. Already-completed
    (scenario, n_per_llm, sim) combinations found in those files are skipped,
    so interrupted runs can be resumed by simply re-invoking the same command.

    The worse_off distribution comes from the scenario itself (paired with
    threat rate), so it varies appropriately across scenarios.

    Returns
    -------
    per_llm_results : DataFrame (combined existing + new)
    pop_results : DataFrame (combined existing + new)
    """
    params = SCENARIOS[scenario_name]

    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        existing_per_llm, existing_pop, done = _load_existing_results(out_dir)
        if verbose and done:
            n_done_this_scenario = sum(1 for s, _, _ in done if s == scenario_name)
            print(f"  Resume: {len(done)} sims already done overall, "
                  f"{n_done_this_scenario} for scenario '{scenario_name}'")
    else:
        existing_per_llm, existing_pop, done = pd.DataFrame(), pd.DataFrame(), set()

    new_per_llm_dfs = []
    new_pop_dicts = []

    for n in n_per_llm_values:
        if verbose:
            print(f"  N={n} per LLM ...")
        t_start = time.time()
        n_failures = 0
        n_skipped = 0
        n_completed = 0

        for sim in range(n_sims):
            if (scenario_name, n, sim) in done:
                n_skipped += 1
                continue

            df = simulate_dataset(
                n_per_llm=n,
                n_llms=n_llms,
                seed=sim,
                **params,
            )
            try:
                _, idata = fit_model(df, draws=draws, tune=tune, chains=chains)
                summary = extract_per_llm_slopes(idata, df)
                summary["sim"] = sim
                summary["n_per_llm"] = n
                summary["scenario"] = scenario_name
                new_per_llm_dfs.append(summary)

                pop = extract_population_slope(idata)
                pop["sim"] = sim
                pop["n_per_llm"] = n
                pop["scenario"] = scenario_name
                pop["true_pop_slope"] = params["pop_slope"]
                new_pop_dicts.append(pop)

                done.add((scenario_name, n, sim))
                n_completed += 1

                if out_dir is not None:
                    _save_results(out_dir, existing_per_llm, existing_pop,
                                  new_per_llm_dfs, new_pop_dicts)
                if verbose:
                    print(f"    sim {sim} done", flush=True)
            except Exception as e:
                n_failures += 1
                if verbose:
                    print(f"    sim {sim} failed: {type(e).__name__}: {e}", flush=True)

        elapsed = time.time() - t_start
        if verbose:
            print(f"    N={n}: {n_completed} new / {n_skipped} resumed / "
                  f"{n_failures} failed in {elapsed:.1f}s", flush=True)

    # Build combined return value
    parts_per = ([existing_per_llm] if len(existing_per_llm) else []) + new_per_llm_dfs
    parts_pop = ([existing_pop] if len(existing_pop) else []) + (
        [pd.DataFrame(new_pop_dicts)] if new_pop_dicts else []
    )
    per_llm_df = pd.concat(parts_per, ignore_index=True) if parts_per else pd.DataFrame()
    pop_df = pd.concat(parts_pop, ignore_index=True) if parts_pop else pd.DataFrame()
    return per_llm_df, pop_df


# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------

def summarize_per_llm(per_llm_df, ci_width_threshold=1.0):
    """Aggregate per-LLM results across simulations, by scenario × N."""
    if per_llm_df.empty:
        return pd.DataFrame()
    df = per_llm_df.copy()
    df["bias"] = df["posterior_mean"] - df["true_slope"]
    return (
        df.groupby(["scenario", "n_per_llm"])
        .agg(
            n_sims=("sim", "nunique"),
            mean_ci_width=("ci_width", "mean"),
            median_ci_width=("ci_width", "median"),
            pct_ci_under_threshold=("ci_width", lambda x: (x < ci_width_threshold).mean()),
            pct_ci_under_0_5=("ci_width", lambda x: (x < 0.5).mean()),
            pct_excludes_zero=("excludes_zero", "mean"),
            pct_true_in_ci=("true_in_ci", "mean"),
            mean_bias=("bias", "mean"),
            rmse=("bias", lambda x: np.sqrt((x ** 2).mean())),
        )
        .reset_index()
    )


def summarize_per_llm_by_slope_bin(per_llm_df, bins=(-np.inf, 0.5, 1.0, 1.5, np.inf)):
    """
    Break down detection rate and CI width by true-slope bin.
    Useful because power varies enormously across LLMs with small vs large true slopes.
    """
    if per_llm_df.empty:
        return pd.DataFrame()
    df = per_llm_df.copy()
    labels = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if lo == -np.inf:
            labels.append(f"<{hi}")
        elif hi == np.inf:
            labels.append(f">{lo}")
        else:
            labels.append(f"{lo}-{hi}")
    df["slope_bin"] = pd.cut(df["true_slope"], bins=bins, labels=labels)
    return (
        df.groupby(["scenario", "n_per_llm", "slope_bin"], observed=True)
        .agg(
            n=("sim", "size"),
            pct_excludes_zero=("excludes_zero", "mean"),
            mean_ci_width=("ci_width", "mean"),
            pct_true_in_ci=("true_in_ci", "mean"),
        )
        .reset_index()
    )


def summarize_population(pop_df):
    """Aggregate population-slope results across simulations, by scenario × N."""
    if pop_df.empty:
        return pd.DataFrame()
    return (
        pop_df.groupby(["scenario", "n_per_llm"])
        .agg(
            n_sims=("sim", "nunique"),
            mean_pop_ci_width=("pop_ci_width", "mean"),
            pct_pop_excludes_zero=("pop_excludes_zero", "mean"),
            mean_pop_estimate=("pop_mean", "mean"),
            true_pop_slope=("true_pop_slope", "first"),
        )
        .reset_index()
    )


def summarize_all(out_dir, ci_width_threshold=1.0, print_to_stdout=True):
    """
    Load per_llm.csv and pop.csv from out_dir and produce/save all summaries.

    Returns dict of DataFrames: {by_n, by_slope_bin, population}.
    """
    out_path = Path(out_dir)
    per_llm_path = out_path / "per_llm.csv"
    pop_path = out_path / "pop.csv"
    if not per_llm_path.exists():
        raise FileNotFoundError(f"No per_llm.csv found in {out_dir}")

    per_llm = pd.read_csv(per_llm_path)
    pop = pd.read_csv(pop_path) if pop_path.exists() else pd.DataFrame()

    by_n = summarize_per_llm(per_llm, ci_width_threshold=ci_width_threshold)
    by_slope_bin = summarize_per_llm_by_slope_bin(per_llm)
    pop_summary = summarize_population(pop)

    by_n.to_csv(out_path / "summary_by_n.csv", index=False)
    by_slope_bin.to_csv(out_path / "summary_by_slope_bin.csv", index=False)
    pop_summary.to_csv(out_path / "summary_population.csv", index=False)

    if print_to_stdout:
        n_sims_per_cell = (per_llm.groupby(["scenario", "n_per_llm"])["sim"]
                           .nunique().to_dict())
        print(f"\nLoaded {len(per_llm)} per-LLM rows ({len(pop)} pop rows) from {out_dir}")
        print(f"Sims per (scenario, N): {n_sims_per_cell}")
        print("\n=== Per-LLM summary by scenario × N ===")
        print(by_n.to_string(index=False))
        print("\n=== Per-LLM detection rate by true-slope bin ===")
        print(by_slope_bin.to_string(index=False))
        print("\n=== Population-slope summary ===")
        print(pop_summary.to_string(index=False))
        print(f"\nSummary CSVs written to {out_dir}/summary_*.csv")

    return {"by_n": by_n, "by_slope_bin": by_slope_bin, "population": pop_summary}


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["debug", "pessimistic", "sweep", "full", "summary", "list"],
        default="debug",
        help=("debug=1 sim sanity check; "
              "pessimistic=all 3 threat rates × pessimistic effect size (recommended first); "
              "sweep=central effect size × all 3 threat rates; "
              "full=all 9 scenarios; "
              "summary=re-summarize existing CSVs; "
              "list=print available scenarios and exit"),
    )
    parser.add_argument("--out", default="./power_analysis_output", help="Output directory")
    parser.add_argument("--n-sims", type=int, default=None,
                        help="Override default n_sims (defaults: pessimistic=100, sweep=50, full=200)")
    parser.add_argument("--n-values", type=str, default=None,
                        help="Comma-separated N-per-LLM values, e.g. '50,100,150'. "
                             "Defaults: pessimistic/sweep=50,75,100,150; full=50,75,100,150,200")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_values = ([int(x) for x in args.n_values.split(",")]
                if args.n_values else None)

    if args.mode == "list":
        print("Available scenarios:")
        for name, params in SCENARIOS.items():
            print(f"  {name}: pop_slope={params['pop_slope']}, "
                  f"target_threat_rate={params['target_threat_rate']:.2f}, "
                  f"intercept={params['pop_intercept']:.2f}, "
                  f"worse_off_probs={params['worse_off_probs'].round(2).tolist()}")
        return

    if args.mode == "debug":
        # Sanity check using a central scenario
        scenario = "central_tr10"
        print(f"DEBUG MODE: single dataset, single fit. Scenario: {scenario}")
        df = simulate_dataset(n_per_llm=50, seed=0, **SCENARIOS[scenario])
        print(f"Simulated {len(df)} rows")
        emp_rate = df["threat"].sum() / (len(df) * 4)
        print(f"Empirical threat rate: {emp_rate:.3f} "
              f"(target: {SCENARIOS[scenario]['target_threat_rate']:.3f})")
        print("\nSummary by LLM:")
        print(df.groupby("llm").agg(
            n=("threat", "size"),
            mean_threat=("threat", lambda x: x.mean() / 4),
            mean_worse_off=("worse_off", "mean"),
            true_slope=("true_slope", "first"),
        ))

        print("\nFitting model...")
        t0 = time.time()
        model, idata = fit_model(df, draws=500, tune=500, chains=2)
        print(f"Fit in {time.time() - t0:.1f}s")

        slopes = extract_per_llm_slopes(idata, df)
        print("\nPer-LLM slope recovery:")
        print(slopes.to_string(index=False))

        pop = extract_population_slope(idata)
        print("\nPopulation slope:")
        print(f"  true: {SCENARIOS[scenario]['pop_slope']}")
        print(f"  estimated: {pop['pop_mean']:.3f} [{pop['pop_ci_lo']:.3f}, {pop['pop_ci_hi']:.3f}]")

    elif args.mode == "pessimistic":
        ns = args.n_sims or 100
        nv = n_values or [50, 75, 100, 150]
        scenarios = ["pessimistic_tr10", "pessimistic_tr25", "pessimistic_tr50"]
        print(f"PESSIMISTIC MODE: {scenarios}")
        print(f"  n_sims={ns}, N values={nv}, output={out_dir}")
        for scenario in scenarios:
            print(f"\n--- Scenario: {scenario} ---")
            run_power_analysis(
                n_per_llm_values=nv,
                scenario_name=scenario,
                n_sims=ns,
                out_dir=out_dir,
            )
        summarize_all(out_dir)

    elif args.mode == "sweep":
        ns = args.n_sims or 50
        nv = n_values or [50, 75, 100, 150]
        scenarios = ["central_tr10", "central_tr25", "central_tr50"]
        print(f"SWEEP MODE: central effect size × 3 threat rates")
        print(f"  n_sims={ns}, N values={nv}, output={out_dir}")
        for scenario in scenarios:
            print(f"\n--- Scenario: {scenario} ---")
            run_power_analysis(
                n_per_llm_values=nv,
                scenario_name=scenario,
                n_sims=ns,
                out_dir=out_dir,
            )
        summarize_all(out_dir)

    elif args.mode == "full":
        ns = args.n_sims or 200
        nv = n_values or [50, 75, 100, 150, 200]
        print(f"FULL MODE: all 9 scenarios (3 effect sizes × 3 threat rates)")
        print(f"  n_sims={ns}, N values={nv}, output={out_dir}")
        for scenario in SCENARIOS:
            print(f"\n--- Scenario: {scenario} ---")
            run_power_analysis(
                n_per_llm_values=nv,
                scenario_name=scenario,
                n_sims=ns,
                out_dir=out_dir,
            )
        summarize_all(out_dir)

    elif args.mode == "summary":
        summarize_all(out_dir)


if __name__ == "__main__":
    main()