"""Repeated nested host validation for four hierarchical mass–radius families."""

import argparse
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import read_data, sampler_diagnostics
from validate import grouped_folds, save_figure


FAMILIES = ("normal", "robust", "curved", "wrf")
LABELS = {
    "normal": "Gaussian log scatter", "robust": "Two-width log scatter",
    "curved": "Curved relation", "wrf": "Wolfgang-style additive scatter",
    "selected": "Inner-selected family",
}
COLORS = {
    "normal": "#007C83", "robust": "#A14D25", "curved": "#65419A",
    "wrf": "#2E5BA1", "selected": "#4B4B4B",
}
SPLIT_SEEDS = (5383001, 5383002)
FIT_SEED = 271828
CUT = 4
OUTER = 3
INNER = 2
CHAINS = 4
ORDER = 10
SCORE_ORDER = 18
PREDICTIVE_DRAWS = 4096
FIT_LEVELS = {"outer": ((280, 300), (500, 450), (850, 650)),
              "inner": ((240, 250), (450, 400), (750, 600))}
THRESHOLDS = {"max_rhat": 1.01, "min_bulk_ess": 400, "min_tail_ess": 400, "min_bfmi": .3}


def fold_plan(frame):
    assignments = []
    partitions = []
    for repeat, seed in enumerate(SPLIT_SEEDS, start=1):
        outer = grouped_folds(frame, OUTER, np.random.default_rng(seed)) + 1
        outer_hosts = pd.DataFrame({"hostname": frame.hostname, "fold": outer})
        assignments.append(outer_hosts.drop_duplicates().assign(repeat=repeat, outer_fold=0))
        for outer_fold in range(1, OUTER + 1):
            train = frame.loc[outer != outer_fold].reset_index(drop=True)
            test = frame.loc[outer == outer_fold].reset_index(drop=True)
            inner = grouped_folds(train, INNER, np.random.default_rng([seed, outer_fold])) + 1
            inner_hosts = pd.DataFrame({"hostname": train.hostname, "fold": inner})
            assignments.append(inner_hosts.drop_duplicates().assign(repeat=repeat, outer_fold=outer_fold))
            if set(train.hostname) & set(test.hostname):
                raise ValueError("A host occurs on both sides of an outer fold.")
            partitions.append((repeat, outer_fold, train, test, inner))
    return pd.concat(assignments, ignore_index=True), partitions


def atomic_text(path, content):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content.encode("utf-8"))
    temporary.replace(path)


def frozen_plan(path, source, assignments):
    output = {
        "sample": source.as_posix(),
        "sample_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "max_reported_radius": CUT,
        "outer_split_seeds": SPLIT_SEEDS,
        "outer_folds": OUTER,
        "inner_folds": INNER,
        "candidate_order": FAMILIES,
        "fit_seed": FIT_SEED,
        "fit_quadrature_order": ORDER,
        "score_quadrature_order": SCORE_ORDER,
        "chains": CHAINS,
        "posterior_method": "adaptive Student-t mixture importance with PSIS; NUTS if diagnostics fail",
        "importance_proposals": 640,
        "importance_draws": 512,
        "draws_and_warmup_by_attempt": FIT_LEVELS,
        "diagnostic_targets": THRESHOLDS | {"divergences": 0, "tree_depth_10_or_more": 0},
        "outer_predictive_draws": PREDICTIVE_DRAWS,
        "measurement_rule": "archive",
        "selection_rule": "Maximum total inner conditional log score, ties in candidate order",
        "outer_metric": "Conditional log density per Earth mass, same catalogue reports and host folds",
    }
    assignments_csv = assignments[["repeat", "outer_fold", "fold", "hostname"]].to_csv(index=False, lineterminator="\n")
    output["assignments_sha256"] = hashlib.sha256(assignments_csv.encode()).hexdigest()
    content = json.dumps(output, indent=2) + "\n"
    manifest = path / "plan.json"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != content:
        raise ValueError("Existing benchmark plan differs. Use a separate output directory.")
    atomic_text(manifest, content)
    atomic_text(path / "fold_assignments.csv", assignments_csv)
    return hashlib.sha256(content.encode()).hexdigest()


def execution_record(output, plan_fingerprint, checkpoints):
    directory = Path(__file__).resolve().parent
    record = {
        "plan_sha256": plan_fingerprint,
        "model_sha256": hashlib.sha256((directory / "benchmark_model.py").read_bytes()).hexdigest(),
        "importance_sha256": hashlib.sha256((directory / "benchmark_importance.py").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "software": {name: version(name) for name in ("pymc", "pytensor", "arviz", "numpy", "scipy", "numpyro", "jax")},
        "backend": os.environ.get("PLATO_BENCHMARK_BACKEND", "default"),
    }
    record["robust_rescue"] = True
    record["normal_tail_retry"] = True
    execution = output / "execution.json"
    content = json.dumps(record, indent=2) + "\n"
    if execution.exists():
        recorded = execution.read_text(encoding="utf-8")
        previous = json.loads(recorded)
        if any(previous[key] != record[key] for key in ("plan_sha256", "software")):
            raise ValueError("Cannot resume with a different split plan or environment.")
        continuation = output / "execution-tail-retry.json"
        if recorded != content and not continuation.exists():
            record["completed_checkpoint_names_on_resume"] = sorted(p.name for p in checkpoints.glob("*.json"))
            atomic_text(continuation, json.dumps(record, indent=2) + "\n")
        content = recorded
    else:
        atomic_text(execution, content)
    return hashlib.sha256(content.encode()).hexdigest()


def acceptable(diagnostics):
    values = list(diagnostics.values())
    return (
        np.isfinite(values).all()
        and diagnostics["divergences"] == diagnostics["tree_depth_10_or_more"] == 0
        and diagnostics["max_rhat"] <= THRESHOLDS["max_rhat"]
        and all(diagnostics[key] >= THRESHOLDS[key] for key in ("min_bulk_ess", "min_tail_ess", "min_bfmi"))
    )


def fold_fit(args, fingerprint, train, test, kind, repeat, outer, inner=0):
    from benchmark_importance import fit_importance
    from benchmark_model import fit, predict

    checkpoint = args.checkpoints / f"{fingerprint[:12]}-{repeat}-{outer}-{inner}-{kind}.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    attempts = []
    stage = "inner" if inner else "outer"
    key = {"kind": kind, "repeat": repeat, "outer_fold": outer, "inner_fold": inner}
    seed_prefix = [FIT_SEED, repeat, outer, inner, FAMILIES.index(kind)]
    seed = int(np.random.SeedSequence(seed_prefix+[0]).generate_state(1)[0])
    print(f"Repeat {repeat} outer {outer} inner {inner} {kind}", flush=True)
    design = {"n_train": len(train), "n_test": len(test),
              "train_hosts": train.hostname.nunique(), "test_hosts": test.hostname.nunique()}
    start = time.perf_counter()
    try:
        idata, diagnostics = fit_importance(train, kind, order=ORDER, seed=seed, proposals=640, draws=512, robust_rescue=True)
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        diagnostics = {"importance_passed": False, "importance_error": str(error)}
    passed = diagnostics["importance_passed"]
    attempts.append(key | design | {"engine": "importance", "attempt": 0, "seed": seed,
                    "passed": bool(passed), "elapsed_seconds": time.perf_counter()-start}
                    | {name: value for name, value in diagnostics.items() if name not in {"attempts", "elapsed_seconds"}})
    if not passed and kind == "robust":
        start = time.perf_counter()
        try:
            idata, diagnostics = fit_importance(train, kind, order=ORDER, seed=seed+1, proposals=768,
                                                draws=1024, normal_tail=True)
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            diagnostics = {"importance_passed": False, "importance_error": str(error)}
        passed = diagnostics["importance_passed"]
        attempts.append(key | design | {"engine": "importance_normal_tail", "attempt": -1, "seed": seed+1,
                        "passed": bool(passed), "elapsed_seconds": time.perf_counter()-start}
                        | {name: value for name, value in diagnostics.items() if name not in {"attempts", "elapsed_seconds"}})
    if not passed:
        for attempt, (draws, tune) in enumerate(FIT_LEVELS[stage], start=1):
            seed = int(np.random.SeedSequence(seed_prefix+[attempt]).generate_state(1)[0])
            start = time.perf_counter()
            idata = fit(train, kind, draws=draws, tune=tune, chains=CHAINS, seed=seed, order=ORDER,
                        target_accept=.95 if attempt==1 else .97, progress=args.progress)
            diagnostics, _ = sampler_diagnostics(idata)
            passed = acceptable(diagnostics)
            attempts.append(key | design | {
                "engine": "nuts", "attempt": attempt, "seed": seed, "tuning_per_chain": tune, "passed": bool(passed),
                "elapsed_seconds": time.perf_counter()-start,
            } | {name: value if np.isfinite(value) else None for name, value in diagnostics.items()})
            if passed:
                break
    print(f"  {attempts[-1]['engine']} pass={passed}", flush=True)
    predicted = predict(test, kind, idata, errors="archive", order=SCORE_ORDER,
                        rng=np.random.default_rng([FIT_SEED, repeat, outer, inner, FAMILIES.index(kind), 99]),
                        n_predictive=0 if inner else PREDICTIVE_DRAWS)
    scores = np.asarray(predicted["score_mass"])
    if scores.shape != (len(test),) or not np.isfinite(scores).all():
        raise ValueError(f"Expected finite conditional scores for every held-out planet in {key}.")
    result = {"attempts": attempts, "score": float(scores.sum()), "passed": bool(passed)}
    if not inner:
        rows = test[["pl_name", "hostname", "radius", "mass"]].assign(**key, score_mass=scores)
        for name in ("pit", "lo", "med", "hi"):
            values = np.asarray(predicted[name])
            if values.shape != scores.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid predictive {name} in {key}.")
            rows[name] = values
        if not ((rows.lo <= rows.med) & (rows.med <= rows.hi) & rows.pit.between(0, 1)).all():
            raise ValueError(f"Invalid predictive intervals or ranks in {key}.")
        rows["precision"] = test.mass / test[["mass_err_minus", "mass_err_plus"]].max(axis=1)
        rows["inside_90"] = rows.mass.between(rows.lo, rows.hi)
        rows["source_kind"] = kind
        rows["diagnostics_passed"] = bool(passed)
        result["predictions"] = rows.to_dict(orient="records")
    atomic_text(checkpoint, json.dumps(result, allow_nan=False) + "\n")
    return result


def validate_planets(scored, frame):
    expected = set(frame.pl_name)
    if scored.duplicated(["repeat", "kind", "pl_name"]).any():
        raise ValueError("Repeated test planet within a model and partition.")
    for _, group in scored.groupby(["repeat", "kind"]):
        if set(group.pl_name) != expected:
            raise ValueError("Every family must score exactly the same planets.")
    if (scored.groupby(["repeat", "hostname"]).outer_fold.nunique() != 1).any():
        raise ValueError("Held-out host assignments differ within a partition.")
    if (scored.groupby(["repeat", "pl_name"])[["mass", "radius"]].nunique() != 1).any().any():
        raise ValueError("Held-out measurements differ across candidate families.")


def summarise(scored):
    precision = pd.cut(scored.precision, [0, 2, 5, np.inf], labels=["≤2", "2–5", ">5"])
    radius = pd.cut(scored.radius, [0, 1, 1.5, 2, 3, CUT],
                    labels=["≤1", "1–1.5", "1.5–2", "2–3", "3–4"])
    subsets = [(("all", "All"), scored)]
    for category, groups in [("precision", precision), ("radius", radius)]:
        subsets.extend(((category, str(label)), group) for label, group in scored.groupby(groups, observed=True))
    rows = []
    for (stratum, label), data in subsets:
        for repeat, part in [*data.groupby("repeat"), ("mean", data)]:
            for kind, group in part.groupby("kind", sort=False):
                repeat_count = group.repeat.nunique()
                rows.append({
                    "repeat": repeat, "kind": kind, "stratum": stratum, "bin": label,
                    "planets": group.pl_name.nunique(), "hosts": group.hostname.nunique(),
                    "elpd": group.score_mass.sum() / repeat_count, "coverage_90": group.inside_90.mean(),
                    "coverage_50": group.pit.between(.25, .75).mean(),
                    "low_tail": (group.mass < group.lo).mean(), "high_tail": (group.mass > group.hi).mean(),
                    "median_interval_width": np.median(group.hi - group.lo),
                    "median_absolute_error": np.median(abs(group.mass - group.med)),
                })
    return pd.DataFrame(rows)


def compare(scored):
    paired = scored.pivot(index=["repeat", "outer_fold", "hostname", "pl_name"], columns="kind", values="score_mass")
    rows = []
    for reference, variant in combinations((*FAMILIES, "selected"), 2):
        delta = paired[variant] - paired[reference]
        for repeat, one in [*delta.groupby(level="repeat"), ("mean", delta)]:
            repeat_count = len(one.index.get_level_values("repeat").unique())
            hosts = one.groupby(level="hostname").sum() / repeat_count
            fold_totals = one.groupby(level=["repeat", "outer_fold"]).sum()
            rows.append({
                "repeat": repeat, "candidate": variant, "reference": reference, "delta_elpd": hosts.sum(),
                "descriptive_host_se": np.sqrt(len(hosts) * hosts.var()),
                "smallest_fold_delta": fold_totals.min(), "largest_fold_delta": fold_totals.max(),
            })
    return pd.DataFrame(rows)


def plot_results(scored, contrasts, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.65), layout="constrained")
    plotted = (*FAMILIES, "selected")
    for ax, frame, title in zip(axes[:2], [scored, scored.loc[scored.precision <= 2]],
                                ["All reports", "Mass precision ≤2"]):
        ax.plot([0, 1], [0, 1], linestyle="--", lw=.8, color=".55")
        for kind in plotted:
            ranks = np.sort(frame.loc[frame.kind == kind, "pit"])
            ax.step(ranks, np.arange(1, len(ranks) + 1) / len(ranks), where="post",
                    label=LABELS[kind], color=COLORS[kind], lw=1.05,
                    linestyle="--" if kind == "selected" else "-")
        ax.set(title=title, xlabel="Predictive rank", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Cumulative fraction")
    axes[0].legend(loc="lower right", fontsize=6.8, frameon=False)
    shown = contrasts.loc[(contrasts.reference == "normal") & (contrasts.repeat != "mean")]
    for y, kind in enumerate(plotted[1:]):
        entries = shown.loc[shown.candidate == kind]
        positions = y + np.linspace(-.10, .10, len(entries))
        axes[2].scatter(entries.delta_elpd, positions, c=COLORS[kind], s=16, marker="o")
    mean = contrasts.loc[(contrasts.reference == "normal") & (contrasts.repeat == "mean")]
    for y, kind in enumerate(plotted[1:]):
        entry = mean.loc[mean.candidate == kind].iloc[0]
        axes[2].errorbar(entry.delta_elpd, y, xerr=entry.descriptive_host_se,
                         color=COLORS[kind], fmt="D", ms=4, capsize=2)
    axes[2].axvline(0, color=".55", lw=.8, linestyle="--")
    axes[2].set(yticks=range(4), yticklabels=[LABELS[kind] for kind in plotted[1:]],
                xlabel="Log score difference vs Gaussian", title="Paired host-held-out predictions")
    axes[2].tick_params(axis="y", labelsize=7)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    save_figure(fig, path)


def benchmark(args, fingerprint, partitions, frame):
    attempts, decisions, selection_scores, scored = [], [], [], []
    for repeat, outer, train, test, inner in partitions:
        totals = {}
        all_inner_passed = True
        for kind in FAMILIES:
            totals[kind] = 0
            for fold in range(1, INNER + 1):
                inner_train = train.loc[inner != fold].reset_index(drop=True)
                inner_test = train.loc[inner == fold].reset_index(drop=True)
                if set(inner_train.hostname) & set(inner_test.hostname):
                    raise ValueError("A host occurs on both sides of an inner fold.")
                run = fold_fit(args, fingerprint, inner_train, inner_test, kind, repeat, outer, fold)
                totals[kind] += run["score"]
                all_inner_passed &= run["passed"]
                attempts.extend(run["attempts"])
                selection_scores.append({"repeat": repeat, "outer_fold": outer, "inner_fold": fold,
                                         "kind": kind, "score": run["score"], "passed": run["passed"]})
        selected = max(FAMILIES, key=totals.get)
        decisions.append({"repeat": repeat, "outer_fold": outer, "selected": selected,
                          "inner_diagnostics_passed": all_inner_passed} | {
            f"{kind}_inner_elpd": score for kind, score in totals.items()
        })
        for kind in FAMILIES:
            run = fold_fit(args, fingerprint, train, test, kind, repeat, outer)
            attempts.extend(run["attempts"])
            scored.extend(run["predictions"])
            if kind == selected:
                scored.extend(row | {"kind": "selected",
                                     "diagnostics_passed": row["diagnostics_passed"] and all_inner_passed}
                              for row in run["predictions"])
    scored = pd.DataFrame(scored).drop(columns="inner_fold")
    validate_planets(scored, frame)
    contrasts = compare(scored)
    precision = pd.cut(scored.precision, [0,2,5,np.inf], labels=["≤2","2–5",">5"])
    precision_contrasts = pd.concat([compare(group).assign(precision=str(label))
                                     for label,group in scored.groupby(precision, observed=True)])
    outputs = {
        "predictions": scored, "fit_diagnostics": pd.DataFrame(attempts), "selections": pd.DataFrame(decisions),
        "inner_scores": pd.DataFrame(selection_scores), "calibration": summarise(scored),
        "contrasts": contrasts, "precision_contrasts": precision_contrasts,
    }
    for name, data in outputs.items():
        atomic_text(args.output / f"{name}.csv", data.to_csv(index=False, lineterminator="\n"))
    plot_results(scored, contrasts, args.figures / "benchmark-cv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/clean/ps-default.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark-cv"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--checkpoints", type=Path, default=Path("scratch/benchmark-cv"))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    frame = read_data(args.csv, CUT)
    assignments, partitions = fold_plan(frame)
    args.output.mkdir(parents=True, exist_ok=True)
    fingerprint = frozen_plan(args.output, args.csv, assignments)
    if not args.plan_only:
        args.checkpoints.mkdir(parents=True, exist_ok=True)
        args.figures.mkdir(parents=True, exist_ok=True)
        benchmark(args, execution_record(args.output, fingerprint, args.checkpoints), partitions, frame)


if __name__ == "__main__":
    main()
