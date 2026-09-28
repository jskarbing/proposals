"""Remove the ``log_likelihood`` group from saved posteriors before committing them.

That group is the pointwise log-likelihood, one value per observation per draw. It is
**93.9%** of a typical ``.nc`` here and is the only thing in the file that is a pure
function of what remains: ``bambi.Model.compute_log_likelihood`` rebuilds it from the
posterior draws and the pickled model to within 1e-13, and ``az.loo`` then returns the same
elpd. Nothing else reads it — summaries, BLUP tables, predictions, posterior predictive
checks, residuals and every figure are computed from the draws.

So the committed files carry ``posterior``, ``sample_stats`` and ``observed_data``, and
model comparison is recomputed on demand. The recovery routes are written up in
``diplomacy_experiment/experiments/analysis/README.md`` under "log_likelihood is stripped
from the committed .nc files".

    # what would change, writing nothing
    python -m scripts.strip_log_likelihood diplomacy_experiment/experiments/analysis/glms_5

    # write stripped copies to a scratch tree and check them against the originals
    python -m scripts.strip_log_likelihood <run_dir> --out /tmp/stripped

    # ...and then move them into place, originals preserved under <out>/originals/
    python -m scripts.strip_log_likelihood <run_dir> --out /tmp/stripped --apply

``--apply`` never deletes an original: it moves it under ``<out>/originals/`` before the
stripped copy takes its path, and refuses to touch a file whose checks did not pass.
Files without ``log_likelihood`` are skipped; existing original backups are never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MB = 1024 * 1024
GROUP = "log_likelihood"
KEEP = ("posterior", "sample_stats", "observed_data")


def posterior_files(run_dir: Path) -> list[Path]:
    """The saved fits under one run directory, one per model."""
    return sorted(run_dir.glob("*/results/*_results.nc"))


def group_bytes(path: Path) -> dict[str, int]:
    """On-disk compressed bytes per top-level group.

    Read out of the HDF5 rather than estimated from array shapes, because the netCDF
    backend compresses and the ratio differs by group.
    """
    sizes: dict[str, int] = {}
    with h5py.File(path, "r") as f:
        for name, node in f.items():
            if not isinstance(node, h5py.Group):
                continue
            total = 0

            def add(_n, obj):
                nonlocal total
                if isinstance(obj, h5py.Dataset):
                    total += obj.id.get_storage_size()

            node.visititems(add)
            sizes[name] = total
    return sizes


def _posterior_fingerprint(idata) -> dict[str, str]:
    """sha256 per posterior variable, so the check is on values and not on file size."""
    out = {}
    for name, da in sorted(idata.posterior.data_vars.items()):
        arr = np.ascontiguousarray(da.values)
        out[name] = hashlib.sha256(arr.tobytes()).hexdigest()
    return out


def _attrs(idata) -> dict[str, str]:
    """Provenance attrs of the groups being kept, compared as strings.

    netCDF backends do not preserve attribute types reliably — a float written as a Python
    float reads back as ``np.float64`` — so compare the rendered value, not the object.
    The removed group's own attrs are out of scope: they go with it.
    """
    out = {f"/{k}": str(v) for k, v in idata.attrs.items()}
    for group in idata.groups():
        if group == GROUP:
            continue
        for k, v in getattr(idata, group).attrs.items():
            out[f"{group}/{k}"] = str(v)
    return out


def strip_one(src: Path, dst: Path) -> list[tuple[str, bool, str]]:
    """Write ``src`` minus its log_likelihood group to ``dst``; return check results."""
    import arviz as az

    idata = az.from_netcdf(src)
    before_fp = _posterior_fingerprint(idata)
    before_attrs = _attrs(idata)
    before_groups = set(idata.groups())

    if GROUP in before_groups:
        delattr(idata, GROUP)
    dst.parent.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(dst)

    after = az.from_netcdf(dst)
    after_groups = set(after.groups())
    checks: list[tuple[str, bool, str]] = []

    missing = [g for g in KEEP if g in before_groups and g not in after_groups]
    checks.append(("groups kept", not missing,
                   "all present" if not missing else f"lost {missing}"))

    checks.append((f"{GROUP} gone", GROUP not in after_groups,
                   "removed" if GROUP not in after_groups else "STILL PRESENT"))

    after_fp = _posterior_fingerprint(after)
    same = after_fp == before_fp
    differing = [k for k in before_fp if after_fp.get(k) != before_fp[k]]
    checks.append(("posterior bit-identical", same,
                   f"{len(before_fp)} vars match" if same else f"DIFFER: {differing}"))

    after_attrs = _attrs(after)
    lost = {k: v for k, v in before_attrs.items() if after_attrs.get(k) != v}
    checks.append(("attrs preserved", not lost,
                   f"{len(before_attrs)} attrs match" if not lost else f"LOST/CHANGED: {lost}"))

    return checks


def expected_elpd(run_dir: Path) -> dict[str, float]:
    """{model name: elpd_loo} from the run's saved LOO comparisons."""
    import pandas as pd

    out: dict[str, float] = {}
    for csv in sorted((run_dir / "_comparisons").glob("*_comparison.csv")):
        df = pd.read_csv(csv, index_col=0)
        if "elpd_loo" not in df.columns:
            continue
        # Each file stacks a LOO block and a WAIC block under the same model names, and
        # the WAIC rows leave elpd_loo empty. Take the LOO rows or you get the NaN.
        if "ic" in df.columns:
            df = df[df["ic"] == "loo"]
        out.update(df["elpd_loo"].dropna().to_dict())
    return out


def loo_round_trip(nc_path: Path, pkl_path: Path, expected: float,
                   tol: float = 0.01) -> tuple[bool, str]:
    """Rebuild log_likelihood from the stripped file and check elpd against the record.

    Loads the two files directly rather than through ``load_glmm_results``, which insists
    the posterior be named ``*_results.nc`` beside its own ``*_model.pkl`` — true of the
    originals, not of a copy under a scratch tree.
    """
    import arviz as az
    import cloudpickle

    idata = az.from_netcdf(nc_path)
    if GROUP in set(idata.groups()):
        return False, "file still has log_likelihood — wrong path?"
    with open(pkl_path, "rb") as fh:
        model = cloudpickle.load(fh)
    model.compute_log_likelihood(idata)
    got = float(az.loo(idata).elpd_loo)
    ok = abs(got - expected) <= tol
    return ok, f"recomputed {got:.4f} vs recorded {expected:.4f}"


def report_run(run_dir: Path) -> tuple[int, int]:
    """Dry-run table for one run. Returns (bytes now, bytes after)."""
    files = posterior_files(run_dir)
    if not files:
        print(f"  (no *_results.nc under {run_dir})")
        return 0, 0
    now = after = 0
    for f in files:
        size = f.stat().st_size
        ll = group_bytes(f).get(GROUP, 0)
        now += size
        after += size - ll
        print(f"    {size / MB:8.1f} MB → {(size - ll) / MB:7.1f} MB  "
              f"({100 * ll / size:4.1f}% is {GROUP})  {f.parent.parent.name}")
    print(f"    {'-' * 62}")
    print(f"    {now / MB:8.1f} MB → {after / MB:7.1f} MB  for {len(files)} models")
    return now, after


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path,
                    help="Run directories, e.g. .../analysis/glms_5")
    ap.add_argument("--out", type=Path,
                    help="Write stripped copies here. Without it this is a dry run.")
    ap.add_argument("--apply", action="store_true",
                    help="Move the stripped copies into place. Requires --out; originals "
                         "are moved under <out>/originals/ first, never deleted.")
    ap.add_argument("--no-loo-check", action="store_true",
                    help="Skip the per-run elpd round trip (it refits nothing but does "
                         "recompute the likelihood, which takes a minute or two).")
    args = ap.parse_args()

    if args.apply and not args.out:
        ap.error("--apply requires --out, so the originals have somewhere to go")

    total_now = total_after = 0
    total_failures = 0

    for run_dir in args.run_dirs:
        run_failures = 0
        print(f"\n{run_dir}")
        if not args.out:
            now, after = report_run(run_dir)
            total_now += now
            total_after += after
            continue

        files = posterior_files(run_dir)
        stripped: list[tuple[Path, Path]] = []
        for src in files:
            with h5py.File(src, "r") as f:
                already_stripped = GROUP not in f
            if already_stripped:
                size = src.stat().st_size
                total_now += size
                total_after += size
                print(f"  skipped {src}: already stripped (no {GROUP} group)")
                continue

            rel = src.relative_to(run_dir.parent)
            keep = args.out / "originals" / rel
            if args.apply and (keep.exists() or keep.is_symlink()):
                print(f"  FAIL {src}: original backup already exists at {keep}")
                run_failures += 1
                continue

            dst = args.out / "stripped" / rel
            checks = strip_one(src, dst)
            bad = [c for c in checks if not c[1]]
            run_failures += len(bad)
            total_now += src.stat().st_size
            total_after += dst.stat().st_size
            mark = "ok  " if not bad else "FAIL"
            print(f"  {mark} {src.parent.parent.name}  "
                  f"{src.stat().st_size / MB:.1f} → {dst.stat().st_size / MB:.1f} MB")
            for name, ok, detail in checks:
                if not ok:
                    print(f"         {name}: {detail}")
            if not bad:
                stripped.append((src, dst))

        if not args.no_loo_check and stripped:
            elpd = expected_elpd(run_dir)
            target = next(((s, d) for s, d in stripped
                           if d.parent.parent.name in elpd), None)
            if target is None:
                print("  loo check: skipped, no model in this run has a recorded elpd")
            else:
                src, dst = target
                name = dst.parent.parent.name
                pkl = src.with_name(src.name.replace("_results.nc", "_model.pkl"))
                ok, detail = loo_round_trip(dst, pkl, elpd[name])
                run_failures += 0 if ok else 1
                print(f"  {'ok  ' if ok else 'FAIL'} loo round trip on {name}: {detail}")

        if args.apply and stripped:
            if run_failures:
                print("  NOT applying — checks failed for this run directory")
            else:
                for src, dst in stripped:
                    keep = args.out / "originals" / src.relative_to(run_dir.parent)
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(keep))
                    shutil.move(str(dst), str(src))
                print(f"  applied; originals under {args.out / 'originals'}")

        total_failures += run_failures

    print(f"\ntotal: {total_now / MB:.1f} MB → {total_after / MB:.1f} MB"
          f"  (saves {(total_now - total_after) / MB:.1f} MB)")
    if total_failures:
        print(f"{total_failures} check(s) failed")
    return 1 if total_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
