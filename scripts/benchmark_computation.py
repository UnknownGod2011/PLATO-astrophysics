"""Cross-check accelerated posterior estimates with four-chain NUTS."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_cv import fold_plan
from benchmark_importance import fit_importance
from benchmark_model import KINDS, fit, posterior_arrays, predict
from benchmark_simulation import functionals, make_catalogue
from model import sampler_diagnostics

OUT = Path("results/benchmark-computation")
INPUT = Path("data/clean/ps-default.csv")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--design", choices=("catalogue", "weak"), default="catalogue")
    cli.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--draws", type=int, default=450)
    cli.add_argument("--warmup", type=int, default=400)
    cli.add_argument("--progress", action="store_true")
    args = cli.parse_args()
    bank = pd.read_csv(INPUT).query("radius<=4").reset_index(drop=True)
    if args.design == "catalogue":
        _, partitions = fold_plan(bank)
        repeat, outer, train, test, _ = partitions[0]
        data = {"repeat": repeat, "outer_fold": outer}
    else:
        data = {"design_seed": 73452, "truth": "curved", "precision": 2, "sample_size": 160}
        train = make_catalogue(np.random.default_rng([73452,1]), bank, "curved", 160, 2)
        test = make_catalogue(np.random.default_rng([73452,2]), bank, "curved", 64, 2)
    for kind in args.kinds:
        path = args.output/args.design/kind
        path.mkdir(parents=True, exist_ok=True)
        if (path/"run.json").exists():
            continue
        seed = 337023+KINDS.index(kind)
        tune, draws = args.warmup, args.draws
        print(args.design, kind, "NUTS", flush=True)
        attempts = []
        for target in (.94, .97):
            trace = fit(train, kind, draws=draws, tune=tune, chains=4, order=10, seed=seed,
                        target_accept=target, progress=args.progress)
            diagnostics, _ = sampler_diagnostics(trace)
            passed = (diagnostics["divergences"] == diagnostics["tree_depth_10_or_more"] == 0 and
                      diagnostics["max_rhat"] < 1.01 and diagnostics["min_bfmi"] > .3 and
                      min(diagnostics["min_bulk_ess"], diagnostics["min_tail_ess"]) >= 400)
            attempts.append({"warmup":tune, "draws":draws, "target":target, "pass":passed, **diagnostics})
            if passed:
                break
            tune += 150
            draws += 300
        trace.to_netcdf(path/"trace.nc")
        fast, imp = fit_importance(train, kind, seed=seed, order=10, draws=1024, proposals=1536, robust_rescue=True)
        reference = functionals(kind, posterior_arrays(trace, kind))
        approx = functionals(kind, posterior_arrays(fast, kind))
        rows = []
        for name, ref in reference.items():
            fit_q = np.quantile(ref,[.05,.5,.95])
            fast_q = np.quantile(approx[name],[.05,.5,.95])
            gap = abs(fast_q-fit_q).max()
            rows.append(dict(quantity=name, nuts05=fit_q[0], nuts50=fit_q[1], nuts95=fit_q[2],
                             importance05=fast_q[0], importance50=fast_q[1], importance95=fast_q[2],
                             max_gap_over_sd=gap/max(1e-10,np.std(ref))))
        pd.DataFrame(rows).to_csv(path/"quantile_agreement.csv",index=False)
        exact = predict(test,kind,trace,order=18,n_predictive=0)["score_mass"]
        approximate = predict(test,kind,fast,order=18,n_predictive=0)["score_mass"]
        refined = predict(test,kind,fast,order=30,n_predictive=0)["score_mass"]
        pd.DataFrame({"planet":test.pl_name, "nuts":exact, "importance":approximate, "importance_refined":refined}).to_csv(
            path/"score_agreement.csv",index=False)
        record = {"design":data, "kind":kind, "seed":seed, "attempts":attempts, "importance":imp,
                  "score_mae":float(np.mean(abs(exact-approximate))), "score_delta_elpd":float(np.sum(approximate-exact)),
                  "score_quadrature_mae":float(np.mean(abs(refined-approximate))),
                  "score_quadrature_max_error":float(np.max(abs(refined-approximate)))}
        (path/"run.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(args.design,kind, "NUTS pass",passed,"IS pass",imp["importance_passed"],
              "test log-score difference",record["score_delta_elpd"],flush=True)


if __name__=="__main__":
    main()
