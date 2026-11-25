"""Run the catalogue fits and save compact population traces and diagnostics."""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm
import pytensor

from model import fit, pointwise, read_data, sampler_diagnostics


DATA = Path("data/clean")
SCENARIOS = {
    "normal": ("ps-default", 4, "normal", "endpoint", "default"),
    "robust": ("ps-default", 4, "robust", "endpoint", "default"),
    "curved": ("ps-default", 4, "curved", "endpoint", "default"),
    "radius-3": ("ps-default", 3, "robust", "endpoint", "default"),
    "radius-5": ("ps-default", 5, "robust", "endpoint", "default"),
    "deprojected": ("ps-deprojected", 4, "robust", "endpoint", "default"),
    "expanded-ps": ("ps-expanded", 4, "robust", "endpoint", "default"),
    "composite": ("pscomppars", 4, "robust", "endpoint", "default"),
    "asymmetric-delta": ("ps-default", 4, "robust", "delta", "default"),
    "symmetric-delta": ("ps-default", 4, "robust", "symmetric", "default"),
    "wide-prior": ("ps-default", 4, "robust", "endpoint", "wide"),
    "include-brown-dwarf": ("ps-brown-dwarf-stress", 4, "robust", "endpoint", "default"),
    "curved-radius-3": ("ps-default", 3, "curved", "endpoint", "default"),
    "curved-radius-5": ("ps-default", 5, "curved", "endpoint", "default"),
    "curved-expanded": ("ps-expanded", 4, "curved", "endpoint", "default"),
    "curved-delta": ("ps-default", 4, "curved", "delta", "default"),
    "curved-wide": ("ps-default", 4, "curved", "endpoint", "wide"),
    "curved-no-nominal": ("ps-default", 4, "curved", "endpoint", "default"),
}


def run_scenario(name, args):
    source, cut, kind, errors, prior = SCENARIOS[name]
    path = DATA / f"{source}.csv"
    frame = read_data(path, cut, errors)
    excluded_reference = "2014ApJ...787...80H" if name == "curved-no-nominal" else None
    if excluded_reference:
        frame = frame.loc[~frame.pl_refname.str.contains(excluded_reference, regex=False, na=False)].reset_index(drop=True)
    output = args.out / name
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    idata = fit(frame, cut, kind, draws=args.draws, tune=args.tune, chains=args.chains,
                seed=args.seed, order=args.order, prior=prior, cores=args.cores, progress=args.progress)
    diagnostics, summary = sampler_diagnostics(idata)
    idata.to_netcdf(output / "trace.nc")
    summary.to_csv(output / "parameters.csv", float_format="%.8g")
    report = {
        "source": str(path.as_posix()), "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "max_reported_radius": cut, "model": kind, "errors": errors, "prior": prior,
        "excluded_reference_bibcode": excluded_reference,
        "sample_size": len(frame), "hosts": int(frame.hostname.nunique()),
        "radius_local_width": frame.loc[frame.radius_zero_endpoint, "pl_name"].tolist(),
        "mass_local_width": frame.loc[frame.mass_zero_endpoint, "pl_name"].tolist(),
        "seed": args.seed, "tuning_per_chain": args.tune, "max_order_per_half": args.order,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "software": {"python": platform.python_version(), "pymc": pm.__version__,
                     "pytensor": pytensor.__version__, "numpy": np.__version__, "arviz": az.__version__,
                     "nuts_backend": os.environ.get("PLATO_NUTS", "numpyro")},
        "diagnostics": diagnostics,
    }
    if name in {"normal", "robust", "curved"}:
        joint, _ = pointwise(frame, cut, kind, idata, order=args.order, efficient=True)
        finer, _ = pointwise(frame, cut, kind, idata, order=2 * args.order)
        discrepancy = np.abs(finer - joint)
        report["quadrature"] = {"max_log_likelihood_change_per_planet": float(discrepancy.max()),
                                "max_planet": frame.pl_name.iloc[discrepancy.max(axis=(0, 1)).argmax()],
                                "p99_log_likelihood_change": float(np.quantile(discrepancy, .99)),
                                "max_total_log_likelihood_change": float(np.abs((finer - joint).sum(axis=2)).max())}
        # The PSIS target is the joint observation of one new planet. Host-held-out CV is reported separately.
        ll = finer - np.log(frame.radius.to_numpy()) - np.log(frame.mass.to_numpy())
        with_ll = az.from_dict(posterior={"alpha": idata.posterior.alpha.values}, log_likelihood={"planet": ll})
        loo = az.loo(with_ll, pointwise=True)
        high = np.asarray(loo.pareto_k) > loo.good_k
        report["joint_planet_psis"] = {"elpd": float(loo.elpd_loo), "se": float(loo.se),
                                       "p_loo": float(loo.p_loo), "good_k": float(loo.good_k),
                                       "max_k": float(loo.pareto_k.max()), "above_threshold": int(high.sum())}
        frame.assign(pareto_k=np.asarray(loo.pareto_k), loo_i=np.asarray(loo.loo_i))[
            ["pl_name", "hostname", "pareto_k", "loo_i"]].to_csv(output / "psis.csv", index=False)
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{name}: {len(frame)} planets, {report['elapsed_seconds']} seconds, {diagnostics}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", choices=tuple(SCENARIOS) + ("all",), default=None)
    parser.add_argument("--draws", type=int, default=800)
    parser.add_argument("--tune", type=int, default=800)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--seed", type=int, default=53830)
    parser.add_argument("--order", type=int, default=32)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/fits"))
    args = parser.parse_args()
    names = SCENARIOS if args.scenarios == ["all"] else args.scenarios or ("normal", "robust")
    for name in names:
        run_scenario(name, args)


if __name__ == "__main__":
    main()
