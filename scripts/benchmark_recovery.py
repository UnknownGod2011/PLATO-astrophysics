"""Run the frozen low-SNR benchmark and its disjoint finalist check."""

import argparse
from itertools import combinations
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark_importance import fit_importance
from benchmark_model import KINDS, LABELS, fit, posterior_arrays, predict
from benchmark_simulation import TRUTHS, functionals, make_catalogue
from model import sampler_diagnostics
from validate import wilson

DATA = Path("data/clean/ps-default.csv")
ROOT = Path("results/benchmark-synthetic")
SEEDS = {"pilot": 848151, "grid": 848152, "final": 848153}
PROPOSALS = 320
SCORE_DRAWS = 256
PREDICTIVE_DRAWS = 512
ORDER = 10
SCORE_ORDER = 16
TEST_SIZE = 64
SIZE = (160, 503)
PRECISION = (1.5, 2., 3., 5.)
COLORS = {"normal": "#007C83", "robust": "#A14D25", "curved": "#65419A", "wrf": "#2E5BA1"}
TRUTH_ORDER = ("wrf", "curved", "robust", "normal")
SHAPE = dict(wrf=("alpha", "beta", "scatter"), robust=("tail_fraction",),
             curved=("curvature", "scatter_slope"), normal=("beta", "scatter"))


def plans(phase, count, finalists):
    if phase == "pilot":
        for rep in range(count):
            for size in SIZE:
                yield rep, size, 2., "wrf" if rep % 2 == 0 else "curved", KINDS, ("archive",)
    elif phase == "grid":
        for rep in range(count):
            for size in SIZE:
                for precision in PRECISION:
                    yield rep, size, precision, TRUTH_ORDER[rep % 4], KINDS, ("archive", "symmetric") if precision==2 else ("archive",)
    elif phase == "final":
        for rep in range(count):
            for size in SIZE:
                yield rep, size, 2., TRUTH_ORDER[rep % 4], finalists, ("archive", "symmetric")


def freeze(path, content):
    record = json.dumps(content, indent=2, allow_nan=False)+"\n"
    if path.exists() and path.read_text(encoding="utf-8") != record:
        raise ValueError(f"Benchmark configuration differs from {path}")
    path.write_text(record, encoding="utf-8")


def frozen_plan(phase, count, finalists):
    return {"phase": phase, "stage_seed": SEEDS[phase], "sample": DATA.as_posix(),
            "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "replicates_per_cell": count,
            "truths": TRUTHS, "test_size": TEST_SIZE, "proposals": PROPOSALS, "score_draws": SCORE_DRAWS,
            "predictive_draws": PREDICTIVE_DRAWS, "adaptive_robust_rescue": True, "order": ORDER, "score_order": SCORE_ORDER,
            "settings": list(plans(phase, count, finalists)), "software": {"python": platform.python_version(),
             **{key: version(key) for key in ("pymc", "numpyro", "jax", "arviz", "numpy", "scipy")}}}


def estimate(train, kind, errors, seed, allow_refit, prior_attempt=None):
    try:
        idata, diag = fit_importance(train, kind, errors, ORDER, seed, SCORE_DRAWS, PROPOSALS, robust_rescue=True)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        diag = {"importance_passed": False, "importance_error": str(exc)}
    else:
        if diag["importance_passed"]:
            return idata, diag | {"engine": "importance", "passed": True}
    if prior_attempt is not None and kind == "robust":
        first_k = diag.get("pareto_k")
        attempts = diag.get("attempts", [])
        for count, shift in ((640, 0), (1536, 1)):
            try:
                idata, alternate = fit_importance(train, kind, errors, ORDER, seed+shift, SCORE_DRAWS,
                                                  count, normal_tail=True)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                diag["alternate_error"] = str(exc)
                continue
            attempts.extend(entry | {"proposal_seed": seed+shift, "normal_tail": True}
                            for entry in alternate["attempts"])
            diag = alternate | {"retry": "normal coordinates for the Beta weight",
                                "first_pareto_k": first_k, "proposal_seed": seed+shift,
                                "attempts": attempts}
            if alternate["importance_passed"]:
                return idata, diag | {"engine": "importance", "passed": True}
    if not allow_refit:
        return None, diag | {"engine": "importance", "passed": False}
    for draws, tune, target in ((360, 300, .93), (650, 450, .97)):
        idata = fit(train, kind, draws=draws, tune=tune, chains=4, seed=seed,
                    errors=errors, order=ORDER, target_accept=target)
        diagnostics = sampler_diagnostics(idata)[0]
        passed = (diagnostics["divergences"] == diagnostics["tree_depth_10_or_more"] == 0
                  and diagnostics["min_bfmi"] >= .3 and diagnostics["max_rhat"] < 1.015
                  and min(diagnostics["min_bulk_ess"], diagnostics["min_tail_ess"]) >= 300)
        if passed:
            break
    return idata, diag | diagnostics | {"engine": "nuts", "passed": bool(passed), "nuts_tune": tune, "target_accept": target}


def trial(cache, key, kind, errors, train, test, allow_refit, retry_proposal):
    seed = int(np.random.SeedSequence([key["data_seed"], KINDS.index(kind), errors=="symmetric"]).generate_state(1)[0])
    filename = cache / f"{key['rep']:03d}-{key['n']}-{key['target']:g}-{kind}-{errors}.json"
    previous = None
    if filename.exists():
        saved = json.loads(filename.read_text(encoding="utf-8"))
        previous = saved["diagnostics"]
        retry = retry_proposal and kind == "robust" and "retry" not in previous
        if previous["passed"] or not (allow_refit or retry):
            return saved
    idata, diagnostics = estimate(train, kind, errors, seed, allow_refit, previous if retry_proposal else None)
    metadata = dict(**key, kind=kind, errors=errors, fit_seed=seed)
    if idata is None:
        result = {"diagnostics": metadata | diagnostics, "parameters": []}
        filename.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return result
    p = posterior_arrays(idata, kind)
    if diagnostics["engine"] == "nuts":
        indices = np.random.default_rng([seed, 724]).choice(len(p["alpha"]), size=SCORE_DRAWS, replace=False)
        import arviz as az

        idata = az.from_dict(posterior={name: values[indices][None, :] for name, values in p.items()})
    predicted = predict(test, kind, idata, errors, SCORE_ORDER,
                        np.random.default_rng([key["data_seed"], 99]), PREDICTIVE_DRAWS)
    estimates = functionals(kind, p)
    truth = functionals(key["truth"], TRUTHS[key["truth"]])
    if kind == key["truth"]:
        for name in SHAPE[kind]:
            estimates["native_"+name] = p[name]
            truth["native_"+name] = TRUTHS[kind][name]
    obs = test.mass.to_numpy()
    stats = metadata | diagnostics | {"mean_log_score": float(np.mean(predicted["score_mass"])),
        "report_coverage": float(np.mean((obs>=predicted["lo"]) & (obs<=predicted["hi"]))),
        "report_coverage_50": float(np.mean((predicted["pit"]>=.25) & (predicted["pit"]<=.75))),
        "negative_train_fraction": float(np.mean(train.mass < 0)),
        "median_design_precision": float(np.median(train.design_precision)),
        "median_radius_precision": float(np.median(train.radius/train[["radius_err_minus", "radius_err_plus"]].max(axis=1))),
        "test_interval_width": float(np.median(predicted["hi"]-predicted["lo"]))}
    parameters = []
    for name, values in estimates.items():
        low, med, high = np.quantile(values, [.05,.50,.95])
        exact = float(truth[name])
        parameters.append(metadata | {"quantity": name, "low": float(low), "median": float(med),
                            "high": float(high), "true": exact, "error": float(med-exact), "covered": bool(low<=exact<=high),
                            "passed": bool(diagnostics["passed"])})
    result = {"diagnostics": stats, "parameters": parameters}
    tmp = filename.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    tmp.replace(filename)
    return result


def aggregate(out, completed):
    fits = pd.DataFrame([r["diagnostics"] for r in completed])
    attempts = [
        {key: record["diagnostics"][key] for key in ("rep","n","target","truth","kind","errors","fit_seed")}
        | {"attempt": i} | attempt
        for record in completed for i, attempt in enumerate(record["diagnostics"].get("attempts", []), start=1)
    ]
    attempt_table = pd.DataFrame(attempts)
    for table in (fits, attempt_table):
        if "proposal_seed" in table:
            table["proposal_seed"] = table["proposal_seed"].astype("Int64")
    attempt_table.to_csv(out/"proposal-attempts.csv", index=False, float_format="%.9g")
    intervals = pd.DataFrame([p for r in completed for p in r["parameters"]])
    for column in ("attempts",):
        if column in fits:
            fits.drop(columns=column, inplace=True)
    fits.to_csv(out/"fits.csv", index=False, float_format="%.9g")
    intervals.to_csv(out/"intervals.csv", index=False, float_format="%.9g")
    rows = []
    for group, items in intervals.groupby(["n", "target", "kind", "errors", "quantity"], sort=False):
        for truth, data in [("balanced", items), *items.groupby("truth")]:
            passed = data.loc[data.passed]
            row = dict(zip(("n", "target", "kind", "errors", "quantity"), group), truth=truth,
                       count=len(data), passed=len(passed))
            if len(passed):
                total = len(passed)
                covered = int(passed.covered.sum())
                low, high = wilson(covered, total)
                row.update(covered=covered, interval_coverage=covered/total, wilson_low=low, wilson_high=high,
                           bias=passed.error.mean(), mcse_bias=passed.error.sem(),
                           rmse=np.sqrt(np.mean(passed.error**2)))
            rows.append(row)
    pd.DataFrame(rows).to_csv(out/"recovery.csv", index=False, float_format="%.9g")
    cols = ["n", "target", "kind", "errors"]
    passed = fits.loc[fits.passed]
    metrics = {
        "datasets": ("rep", "size"), "mean_log_score": ("mean_log_score", "mean"),
        "score_mcse": ("mean_log_score", "sem"), "coverage": ("report_coverage", "mean"),
        "coverage_mcse": ("report_coverage", "sem"), "coverage_50": ("report_coverage_50", "mean"),
        "median_interval_width": ("test_interval_width", "median"),
        "negative_report_fraction": ("negative_train_fraction", "mean"),
        "design_precision": ("median_design_precision", "mean"), "radius_precision": ("median_radius_precision", "mean"),
    }
    passed.groupby(cols, as_index=False).agg(**metrics).to_csv(out/"prediction.csv", index=False, float_format="%.9g")
    passed.groupby(["truth", *cols], as_index=False).agg(**metrics).to_csv(
        out/"prediction-by-truth.csv", index=False, float_format="%.9g")
    contrast_rows = []
    for (size, target), data in passed.groupby(["n","target"]):
        paired = data.pivot(index=["rep","truth"], columns=["kind","errors"], values=["mean_log_score","report_coverage"])
        for first, second in combinations(paired["mean_log_score"].columns, 2):
            if (first[0]==second[0]) == (first[1]==second[1]):
                continue
            delta = (paired["mean_log_score"][second]-paired["mean_log_score"][first]).dropna()
            calibration = (paired["report_coverage"][second]-paired["report_coverage"][first]).dropna()
            if len(delta):
                contrast_rows.append({"n":size, "target":target, "reference":"/".join(first),
                                      "candidate":"/".join(second), "count":len(delta), "mean":delta.mean(), "mcse":delta.sem(),
                                      "coverage_delta":calibration.mean(), "coverage_delta_mcse":calibration.sem()})
    pd.DataFrame(contrast_rows).to_csv(out/"paired-scores.csv", index=False)
    return fits, intervals


def select_finalists(root):
    fits = pd.read_csv(root/"grid/fits.csv")
    low = fits.loc[fits.passed & (fits.target==2) & (fits.errors=="archive")]
    counts = low.groupby(["n","rep"]).kind.nunique()
    balanced = low.join(counts.rename("families"), on=["n","rep"]).query("families==4")
    how_many = int(balanced.groupby(["n","kind"]).size().min())
    if how_many < 8:
        raise ValueError("Finalist selection requires at least eight paired grid replicates for each size")
    scores = balanced.groupby("kind").mean_log_score.mean().sort_values(ascending=False)
    finalists = tuple(scores.head(2).index)
    freeze(root/"selection.json", {"criterion": "Mean independent-test log score on paired grid at target 2; archive errors",
                                   "min_cell_count": how_many, "scores": scores.to_dict(), "finalists": finalists})
    return finalists


def plot_recovery(root, phase, path):
    table = pd.read_csv(root/phase/"recovery.csv").query("truth=='balanced' and errors=='archive'")
    quantities = ["median_mass_at_2", "log_slope_at_2", "log68_scatter_at_2"]
    titles = ["Median mass at 2 Earth radii", "Local log–log slope", "Intrinsic log-mass spread"]
    targets = sorted(table.target.unique())
    single_target = len(targets) == 1
    abbreviations = {"curved": "Curved", "normal": "Gaussian", "robust": "Two-width", "wrf": "Wolfgang"}
    markers = {"curved": "o", "normal": "s", "robust": "D", "wrf": "^"}
    fig, axes = plt.subplots(2,3,figsize=(11.6,6.4),sharey=True,layout="constrained")
    if single_target:
        fig.suptitle(f"Target mass precision {targets[0]:g}σ")
    for n, group in zip(SIZE, axes):
        for quantity, title, axis in zip(quantities, titles, group):
            data = table.loc[(table.n==n) & (table.quantity==quantity)]
            families = list(data.groupby("kind", sort=False))
            for i, (kind, family) in enumerate(families):
                offset = .045*(i-(len(families)-1)/2)
                family = family.sort_values("target")
                x = [i] if single_target else family.target.to_numpy()+offset
                p = family.interval_coverage.to_numpy()
                interval = [np.maximum(p-family.wilson_low.to_numpy(),0),
                            np.maximum(family.wilson_high.to_numpy()-p,0)]
                axis.errorbar(x,p,yerr=interval,fmt=markers[kind],ms=4,capsize=2,lw=1,
                              label=LABELS[kind],color=COLORS[kind])
            axis.axhline(.90,color=".45",ls="--",lw=.8)
            axis.set(title=f"{title}\n{n} planets", ylim=(.0,1.055))
            if single_target:
                axis.set_xticks(range(len(families)), labels=[abbreviations[k] for k, _ in families])
                axis.set_xlim(-.5,len(families)-.5)
            else:
                axis.set_xticks(targets)
            axis.spines[["top","right"]].set_visible(False)
        group[0].set_ylabel("90% interval coverage")
    if not single_target:
        for axis in axes[-1]:
            axis.set_xlabel("Target mass precision")
        axes[0,0].legend(frameon=False,fontsize=7,loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext), dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=SEEDS)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--retry-proposal", action="store_true", help="Retry failed robust fits in Beta probability coordinates.")
    parser.add_argument("--refit-failures", action="store_true", help="Refit failed proposal diagnostics with four-chain NUTS.")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--scratch", type=Path, default=Path("scratch/benchmark-synthetic"))
    parser.add_argument("--figures", type=Path, default=Path("figures/benchmark"))
    args = parser.parse_args()
    phase = args.phase
    count = args.replicates if args.replicates is not None else {"pilot": 4, "grid": 12, "final": 32}[phase]
    if count < 1:
        parser.error("Replicate count must be positive.")
    bank = pd.read_csv(DATA).query("radius<=4").reset_index(drop=True)
    out, cache = args.output/phase, args.scratch/phase
    for folder in (out,cache):
        folder.mkdir(parents=True, exist_ok=True)
    finalists = select_finalists(args.output) if phase=="final" else ()
    frozen = frozen_plan(phase, count, finalists)
    freeze(out/"plan.json", frozen)
    completed = []
    for rep,n,target,truth,kinds,treatments in plans(phase,count,finalists):
        seed = int(np.random.SeedSequence([SEEDS[phase], rep,n,int(target*10)]).generate_state(1)[0])
        train = make_catalogue(np.random.default_rng([seed, 1]), bank, truth, n, target)
        test = make_catalogue(np.random.default_rng([seed, 2]), bank, truth, TEST_SIZE, target)
        before = len(completed)
        for error in treatments:
            for kind in kinds:
                key = dict(rep=rep,n=n,target=target,truth=truth,data_seed=seed)
                completed.append(trial(cache,key,kind,error,train,test,args.refit_failures,args.retry_proposal))
        print(phase, rep+1, n, target, truth, len(completed),
              [f"{d['diagnostics']['engine']}:{d['diagnostics']['passed']}" for d in completed[before:]], flush=True)
        aggregate(out,completed)
    plot_recovery(args.output,phase,args.figures/f"synthetic-{phase}")


if __name__=="__main__":
    main()
