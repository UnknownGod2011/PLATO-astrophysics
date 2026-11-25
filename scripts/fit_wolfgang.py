"""Fit Wolfgang et al.'s additive-scatter baseline directly in PyMC."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

from benchmark_importance import fit_importance
from benchmark_model import build_model, posterior_arrays, pure_iron
from benchmark_simulation import functionals
from model import sampler_diagnostics

INPUT = Path("data/clean/ps-default.csv")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("results/benchmark-wrf"))
    cli.add_argument("--errors", choices=("archive", "symmetric"), nargs="+", default=("archive", "symmetric"))
    cli.add_argument("--draws", type=int, default=700)
    cli.add_argument("--tune", type=int, default=500)
    cli.add_argument("--progress", action="store_true")
    cli.add_argument("--seed", type=int, default=5383030)
    args = cli.parse_args()
    frame = pd.read_csv(INPUT).query("radius<=4").reset_index(drop=True)
    for i, errors in enumerate(args.errors):
        path = args.output/errors
        path.mkdir(parents=True, exist_ok=True)
        if (path/"fit.json").exists():
            raise FileExistsError(f"Use a new output or remove the completed fit deliberately: {path}")
        seed = args.seed + i
        rng = np.random.default_rng(seed)
        initials = [dict(alpha=a, beta=b, log10_variance=v)
                    for a,b,v in rng.normal([.6,1.5,.5], [.14,.20,.13], size=(4,3))]
        print(errors, "starting direct PyMC fit", flush=True)
        with build_model(frame, "wrf", errors, order=12, group_radius=True):
            trace = pm.sample(draws=args.draws, tune=args.tune, chains=4, cores=1,
                              random_seed=seed, initvals=initials, progressbar=args.progress,
                              target_accept=.95, nuts_sampler="numpyro",
                              nuts_sampler_kwargs={"chain_method":"sequential", "jitter":False, "nuts_kwargs":{"dense_mass":True}})
        diagnostics, summary = sampler_diagnostics(trace)
        trace.to_netcdf(path/"trace.nc")
        summary.to_csv(path/"parameters.csv")
        exact = posterior_arrays(trace, "wrf")
        approximate, importance = fit_importance(frame, "wrf", errors=errors, order=12,
                                                seed=seed, draws=1024, proposals=1536)
        approx = posterior_arrays(approximate, "wrf")
        rows = []
        for quantity, draws in functionals("wrf", exact).items():
            trial = functionals("wrf", approx)[quantity]
            lo, med, hi = np.quantile(draws,[.05,.50,.95])
            alo, amed, ahi = np.quantile(trial,[.05,.50,.95])
            rows.append(dict(quantity=quantity, low=lo, median=med, high=hi, importance_low=alo,
                             importance_median=amed, importance_high=ahi,
                             scaled_median_gap=(amed-med)/np.std(draws)))
        pd.DataFrame(rows).to_csv(path/"population.csv", index=False)
        config = {"sample": INPUT.as_posix(), "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                  "planets": len(frame), "hosts": int(frame.hostname.nunique()), "errors": errors,
                  "seed": seed, "warmup_per_chain": args.tune, "target_accept": .95,
                  "max_radius_report": 4, "radius_integration_nodes": [8, 32], "iron_cap_at_two": pure_iron(2.),
                  "nuts_diagnostics": diagnostics, "importance_diagnostics": importance,
                  "software": {"python": platform.python_version(),
                               **{k: version(k) for k in ("pymc", "pytensor", "numpyro", "jax", "arviz")}}}
        (path/"fit.json").write_text(json.dumps(config, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(errors, diagnostics, flush=True)


if __name__=="__main__":
    main()
