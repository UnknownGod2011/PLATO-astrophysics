"""Forward checks, held-out prediction, and fixed-truth recovery."""

import argparse
from itertools import combinations
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import log_ndtr, logsumexp, ndtri_exp

from model import TAIL_SCALE, build_model, fit, pointwise, read_data, sampler_diagnostics

plt.switch_backend("Agg")


PARAMETERS = ("alpha", "beta", "scatter", "radius_mu", "radius_sd")
BASE_KINDS = ("normal", "robust")
KINDS = (*BASE_KINDS, "curved")
LABELS = {"normal": "Gaussian scatter", "robust": "Robust scatter", "curved": "Curved mean, varying scatter"}
COLORS = {"normal": "#007C83", "robust": "#A14D25", "curved": "#65419A"}
FAMILY_PARAMETERS = {
    "normal": (), "robust": ("tail_fraction",), "curved": ("curvature", "scatter_slope"),
}


def samples(dataset, kind):
    names = (*PARAMETERS, *FAMILY_PARAMETERS[kind])
    return {name: np.asarray(dataset[name]).reshape(-1, 1) for name in names}


def report_error(rng, latent_lo, latent_hi, shape):
    # Reported-minus-true errors use the opposite side from candidate true values.
    positive = rng.random(shape) < latent_lo / (latent_lo + latent_hi)
    return np.abs(rng.standard_normal(shape)) * np.where(positive, latent_lo, -latent_hi)


def intrinsic(rng, x, parameters, shared_noise=False):
    shape = (x.shape[0], 1) if shared_noise else x.shape
    mean = parameters["alpha"] + parameters["beta"] * x
    scatter = parameters["scatter"]
    if "curvature" in parameters:
        mean = mean + parameters["curvature"] * x**2
        scatter = scatter * np.exp(parameters["scatter_slope"] * x)
    if "tail_fraction" in parameters:
        scatter = scatter * np.where(
            rng.random(shape) < parameters["tail_fraction"], TAIL_SCALE, 1
        )
    return mean + scatter * rng.standard_normal(shape)


def radius_given_report(rng, x, sx_lo, sx_hi, mu, sd):
    # On each side of x the product of two normal kernels is a truncated normal.
    sd_lo = np.hypot(sd, sx_lo)
    sd_hi = np.hypot(sd, sx_hi)
    residual = x - mu
    t_lo = residual * sx_lo / (sd * sd_lo)
    t_hi = -residual * sx_hi / (sd * sd_hi)
    log_lo = np.log(sx_lo / sd_lo) - 0.5 * (residual / sd_lo) ** 2 + log_ndtr(t_lo)
    log_hi = np.log(sx_hi / sd_hi) - 0.5 * (residual / sd_hi) ** 2 + log_ndtr(t_hi)
    lo = rng.random(log_lo.shape) < np.exp(log_lo - np.logaddexp(log_lo, log_hi))
    width = np.where(lo, sx_lo, sx_hi)
    total_sd = np.where(lo, sd_lo, sd_hi)
    mean = x - residual * (width / total_sd) ** 2
    sign = np.where(lo, 1, -1)
    z = ndtri_exp(np.log1p(-rng.random(lo.shape)) + log_ndtr(np.where(lo, t_lo, t_hi)))
    return mean + sign * (sd * width / total_sd) * z


def observed_replicates(rng, frame, parameters):
    x = radius_given_report(
        rng, frame.x.to_numpy(), frame.sx_lo.to_numpy(), frame.sx_hi.to_numpy(),
        parameters["radius_mu"], parameters["radius_sd"],
    )
    y = intrinsic(rng, x, parameters)
    return y + report_error(rng, frame.sy_lo.to_numpy(), frame.sy_hi.to_numpy(), y.shape)


def radius_replicates(rng, frame, cut, parameters):
    mu, sd = parameters["radius_mu"], parameters["radius_sd"]
    lo, hi = frame.sx_lo.to_numpy(), frame.sx_hi.to_numpy()
    shape = np.broadcast_shapes(np.shape(mu), lo.shape)
    latent = rng.normal(mu, sd, size=shape)
    reported = latent + report_error(rng, lo, hi, shape)
    limit = np.log(cut / 2)
    rejected = reported > limit
    while rejected.any():
        latent[rejected] = rng.normal(np.broadcast_to(mu, shape)[rejected], np.broadcast_to(sd, shape)[rejected])
        reported[rejected] = latent[rejected] + report_error(
            rng, np.broadcast_to(lo, shape)[rejected], np.broadcast_to(hi, shape)[rejected], int(rejected.sum()),
        )
        rejected = reported > limit
    return latent, reported


def simulate(rng, frame, cut, truth, size=None):
    result = frame.iloc[rng.integers(len(frame), size=len(frame) if size is None else size)].reset_index(drop=True)
    latent_x, result["x"] = radius_replicates(rng, result, cut, truth)
    latent_y = intrinsic(rng, latent_x, truth)
    result["y"] = latent_y + report_error(
        rng, result.sy_lo.to_numpy(), result.sy_hi.to_numpy(), latent_y.shape,
    )
    result["pl_name"] = [f"sim-{i:04d}" for i in range(len(result))]
    result["radius"] = 2 * np.exp(result.x)
    result["mass"] = np.exp(result.y)
    return result


def fit_options(args, seed):
    return dict(
        draws=args.draws, tune=args.tune, chains=args.chains, seed=seed,
        order=args.order, cores=args.cores, prior=args.prior, progress=args.progress,
    )


def wilson(successes, total):
    rate = successes / total
    z = 1.959963984540054
    centre = rate + z**2 / (2 * total)
    half = z * np.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return np.clip((centre - half) / scale, 0, 1), np.clip((centre + half) / scale, 0, 1)


def recovery(args, frame):
    rows, checks = [], []
    truths = dict(alpha=np.log(5), beta=1.6, scatter=0.33, radius_mu=0.06, radius_sd=0.42)
    family_truth = {"normal": {}, "robust": {"tail_fraction": 0.12},
                    "curved": {"curvature": -0.75, "scatter_slope": 0.5}}
    for kind in args.kinds:
        rng = np.random.default_rng([args.seed, KINDS.index(kind)])
        truth = dict(truths, **family_truth[kind])
        for replicate in range(args.replicates):
            dataset_seed = int(rng.integers(2**31))
            simulated = simulate(np.random.default_rng(dataset_seed), frame, args.cut, truth, args.size)
            fit_seed = int(rng.integers(2**31))
            print(f"Recovery {kind} {replicate + 1}/{args.replicates}, seed {fit_seed}", flush=True)
            idata = fit(simulated, args.cut, kind=kind, **fit_options(args, fit_seed))
            keys = dict(
                kind=kind, replicate=replicate + 1, n=len(simulated), dataset_seed=dataset_seed, fit_seed=fit_seed,
            )
            checks.append(dict(**keys, **sampler_diagnostics(idata)[0]))
            for name, value in truth.items():
                low, median, high = np.quantile(idata.posterior[name], [0.05, 0.5, 0.95])
                rows.append(dict(
                    **keys, parameter=name, truth=value, low=low, median=median, high=high,
                    error=median - value, covered=low <= value <= high,
                ))
            pd.DataFrame(checks).to_csv(args.output / "recovery_diagnostics.csv", index=False)
            pd.DataFrame(rows).to_csv(args.output / "recovery_draw_summaries.csv", index=False)
    aggregates = []
    for (kind, name), group in pd.DataFrame(rows).groupby(["kind", "parameter"], sort=False):
        successes, total = int(group.covered.sum()), len(group)
        low, high = wilson(successes, total)
        aggregates.append(dict(
            kind=kind, parameter=name, truth=group.truth.iloc[0], replicates=total,
            successes=successes, interval_coverage=successes / total,
            wilson_low=low, wilson_high=high, median_estimator_bias=group.error.mean(),
            rmse=np.sqrt(np.mean(group.error**2)),
        ))
    pd.DataFrame(aggregates).to_csv(args.output / "recovery_summary.csv", index=False)


def grouped_folds(frame, folds, rng):
    hosts = frame.groupby("hostname").size().sample(frac=1, random_state=rng)
    if frame.hostname.isna().any() or not 2 <= folds <= len(hosts):
        raise ValueError("Each row must have a host and there must be at least two usable folds.")
    split = {}
    loads = np.zeros(folds, dtype=int)
    for host, count in hosts.sort_values(ascending=False, kind="stable").items():
        fold = int(np.argmin(loads))
        split[host] = fold
        loads[fold] += count
    return frame.hostname.map(split)


def log_mean(log_values):
    return logsumexp(log_values, axis=0) - np.log(log_values.shape[0])


def conditional_predictions(rng, test, parameter_draws, log_radius, draws):
    # Each column uses p(theta | training, measured radius) for that planet.
    weights = np.exp(log_radius - logsumexp(log_radius, axis=0))
    uniforms = rng.random((draws, len(test)))
    cdf = np.cumsum(weights, axis=0)
    cdf[-1, :] = 1
    indices = np.column_stack(
        [np.searchsorted(cdf[:, i], uniforms[:, i], side="right") for i in range(len(test))]
    )
    return observed_replicates(rng, test, {name: v[indices, 0] for name, v in parameter_draws.items()})


def cross_validate(args, frame):
    split_rng, fit_rng, rng = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(3)]
    fold_ids = grouped_folds(frame, args.folds, split_rng)
    base_seeds = fit_rng.integers(2**31, size=(args.folds, len(BASE_KINDS)))
    curved_seeds = np.random.default_rng([args.seed, KINDS.index("curved")]).integers(2**31, size=args.folds)
    predictions, checks = [], []
    for fold in range(args.folds):
        train, test = frame.loc[fold_ids != fold], frame.loc[fold_ids == fold].reset_index(drop=True)
        for kind in args.kinds:
            seed = int(curved_seeds[fold] if kind == "curved" else base_seeds[fold, BASE_KINDS.index(kind)])
            print(f"Host fold {fold + 1}/{args.folds}, {kind}, seed {seed}", flush=True)
            idata = fit(train, args.cut, kind=kind, **fit_options(args, seed))
            checks.append(dict(
                kind=kind, fold=fold + 1, seed=seed, n_train=len(train), n_test=len(test),
                **sampler_diagnostics(idata)[0],
            ))
            log_joint, log_radius = pointwise(test, args.cut, kind, idata, order=args.score_order)
            log_joint = np.asarray(log_joint).reshape(-1, len(test))
            log_radius = np.asarray(log_radius).reshape(-1, len(test))
            if not np.isfinite(log_joint).all() or not np.isfinite(log_radius).all():
                raise ValueError(f"Nonfinite held-out likelihood in fold {fold + 1}, {kind}.")
            score_log = log_mean(log_joint) - log_mean(log_radius)
            yrep = conditional_predictions(
                rng, test, samples(idata.posterior, kind), log_radius, args.predictive_draws
            )
            lo, med, hi = np.quantile(yrep, [0.05, 0.5, 0.95], axis=0)
            rows = test[["pl_name", "hostname", "radius", "mass"]].copy()
            precision = test.mass / test[["mass_err_minus", "mass_err_plus"]].max(axis=1)
            rows = rows.assign(
                fold=fold + 1, kind=kind, score_log_mass=score_log,
                score_mass=score_log - test.y.to_numpy(),
                pred_mass_q05=np.exp(lo), pred_mass_q50=np.exp(med), pred_mass_q95=np.exp(hi),
                pit=((yrep <= test.y.to_numpy()).sum(axis=0) + 0.5) / (len(yrep) + 1),
                inside_90=(test.y >= lo) & (test.y <= hi),
                mass_precision=pd.cut(precision, [0, 2, 5, np.inf], labels=["≤2", "2–5", ">5"]),
            )
            predictions.append(rows)
            pd.concat(predictions, ignore_index=True).to_csv(args.output / "cv_planets.csv", index=False)
            pd.DataFrame(checks).to_csv(args.output / "cv_diagnostics.csv", index=False)
    scored = pd.concat(predictions, ignore_index=True)
    summary = scored.groupby("kind", sort=False).agg(
        planets=("pl_name", "size"),
        elpd_mass=("score_mass", "sum"),
        central_90_coverage=("inside_90", "mean"),
    ).reset_index()
    summary.to_csv(args.output / "cv_summary.csv", index=False)
    scored.groupby(["kind", "mass_precision"], observed=True).agg(
        planets=("pl_name", "size"), elpd_mass=("score_mass", "sum"),
        central_90_coverage=("inside_90", "mean"),
    ).to_csv(args.output / "cv_precision.csv")
    if args.compare_to:
        scored = pd.concat([pd.read_csv(args.compare_to), scored], ignore_index=True)
    paired = scored.pivot(index=["hostname", "pl_name", "fold"], columns="kind", values="score_mass")
    pairs = list(combinations([kind for kind in KINDS if kind in paired], 2))
    if paired.isna().any().any():
        raise ValueError("Prediction comparison requires the same planets and host folds for every model.")
    comparisons = []
    for reference, alternative in pairs:
        difference = paired[alternative] - paired[reference]
        hosts = difference.groupby(level="hostname").sum()
        folds = difference.groupby(level="fold").sum()
        comparisons.append(dict(
            comparison=f"{alternative} - {reference}", elpd_difference=hosts.sum(),
            paired_host_se=np.sqrt(len(hosts) * hosts.var()), hosts=len(hosts),
            folds=len(folds), smallest_fold_difference=folds.min(), largest_fold_difference=folds.max(),
        ))
    if comparisons:
        pd.DataFrame(comparisons).to_csv(args.output / "cv_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2 if pairs else 1, figsize=(8.6 if pairs else 4.5, 3.6),
                             layout="constrained", squeeze=False)
    axes = axes[0]
    axes[0].plot([0, 1], [0, 1], color="0.55", linestyle="--", linewidth=1)
    for kind, data in scored.groupby("kind", sort=False):
        pit = np.sort(data.pit)
        axes[0].step(pit, (np.arange(len(pit)) + 1) / len(pit), where="post",
                     color=COLORS[kind], label=LABELS[kind])
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Predictive interval rank",
                ylabel="Cumulative fraction of held-out planets")
    axes[0].legend(frameon=False)
    if pairs:
        reference = pairs[0][0]
        alternatives = [model for base, model in pairs if base == reference]
        size = 0.64 / len(alternatives)
        for i, alternative in enumerate(alternatives):
            folds = (paired[alternative] - paired[reference]).groupby(level="fold").sum()
            x = folds.index + size * (i - (len(alternatives) - 1) / 2)
            axes[1].bar(x, folds.values, width=size, color=COLORS[alternative], label=LABELS[alternative])
        axes[1].axhline(0, color="0.4", linewidth=0.8)
        axes[1].set(xticks=folds.index, xlabel="Held-out host fold",
                    ylabel=f"Log score versus {LABELS[reference].lower()}")
        if len(alternatives) > 1:
            axes[1].legend(frameon=False, fontsize=8)
    save_figure(fig, args.figures / "validation_cv")


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def predictive_checks(args, frame):
    rng = np.random.default_rng(args.seed)
    traces = {"normal": args.normal_trace, "robust": args.robust_trace, "curved": args.curved_trace}
    traces = {kind: trace for kind, trace in traces.items() if trace is not None}
    columns = len(traces)
    fig, axes = plt.subplots(2, columns, figsize=(4.3 * columns, 6.9), layout="constrained", sharex="col")
    radius_fig, radius_axes = plt.subplots(
        1, columns, figsize=(4.3 * columns, 3.8), layout="constrained", sharey=True,
    )
    radii = np.geomspace(min(frame.radius), args.cut, 100)
    anchors = np.array([1.0, 2.0, args.cut])
    bin_edges = np.unique(np.r_[0, [edge for edge in (1, 1.5, 2, 3, 4) if edge < args.cut], args.cut])
    bins = np.digitize(frame.radius, bin_edges[1:-1], right=True)
    order = np.argsort(frame.radius.to_numpy())
    radius_edges = np.unique(np.r_[0, np.arange(0.75, args.cut, 0.25), args.cut])
    prior_rows, bin_rows, planet_rows, tail_rows, radius_rows = [], [], [], [], []
    for col, (kind, trace) in enumerate(traces.items()):
        posterior = samples(az.from_netcdf(trace).posterior, kind)
        prior_model = build_model(frame, args.cut, kind=kind, order=args.order, prior=args.prior)
        with prior_model:
            prior = pm.sample_prior_predictive(
                draws=args.predictive_draws, var_names=list(posterior),
                random_seed=int(rng.integers(2**31)),
            ).prior
        prior = samples(prior, kind)
        x_prior = np.broadcast_to(np.log(np.r_[radii, anchors] / 2),
                                  (args.predictive_draws, len(radii) + len(anchors)))
        latent_mass, anchor_mass = np.split(
            np.exp(intrinsic(rng, x_prior, prior, shared_noise=True)), [len(radii)], axis=1,
        )
        ax = axes[0, col]
        ax.set(title=LABELS[kind], xscale="log", yscale="log")
        ax.fill_between(radii, *np.quantile(latent_mass, [0.025, 0.975], axis=0),
                        color=COLORS[kind], alpha=0.15, label="Central 95%")
        ax.fill_between(radii, *np.quantile(latent_mass, [0.25, 0.75], axis=0),
                        color=COLORS[kind], alpha=0.25, label="Central 50%")
        ax.plot(radii, np.median(latent_mass, axis=0), color=COLORS[kind], linewidth=1.3, label="Median")
        for radius, (low, median, high) in zip(anchors, np.quantile(anchor_mass, [0.025, 0.5, 0.975], axis=0).T):
            prior_rows.append(dict(kind=kind, radius=radius, mass_q025=low, mass_q50=median, mass_q975=high))

        n_post = len(posterior["alpha"])
        selected = rng.choice(n_post, min(args.predictive_draws, n_post), replace=False)
        selected_parameters = {k: v[selected] for k, v in posterior.items()}
        _, xrep = radius_replicates(rng, frame, args.cut, selected_parameters)
        rrep = 2 * np.exp(xrep)
        ax_rad = radius_axes[col]
        ax_rad.set(title=LABELS[kind], xlabel="Reported radius (Earth radii)")
        for index, (left, right) in enumerate(zip(radius_edges[:-1], radius_edges[1:])):
            count = int(((frame.radius > left) & (frame.radius <= right)).sum())
            q05, q50, q95 = np.quantile(((rrep > left) & (rrep <= right)).sum(axis=1), [0.05, 0.5, 0.95])
            radius_rows.append(dict(
                kind=kind, radius_lower=left, radius_upper=right, observed_count=count,
                rep_q05=q05, rep_q50=q50, rep_q95=q95,
            ))
            ax_rad.bar(left, count, width=right - left, align="edge", color="0.82", edgecolor="white",
                       label="Catalogue" if index == 0 else None)
            ax_rad.errorbar((left + right) / 2, q50, yerr=[[q50-q05], [q95-q50]], fmt="o", ms=3.6,
                            capsize=2, color=COLORS[kind], label="Replicated count, central 90%" if index == 0 else None)
        yrep = observed_replicates(rng, frame, selected_parameters)
        yobs = frame.y.to_numpy()
        lo, med, hi = np.quantile(yrep, [0.05, 0.5, 0.95], axis=0)
        ax = axes[1, col]
        ax.scatter(frame.radius, frame.mass, s=8, color="0.32", alpha=0.45, linewidths=0, label="Catalogue")
        ax.set(xscale="log", yscale="log", xlabel="Radius (Earth radii)")
        ticks = [radius for radius in (0.5, 0.7, 1, 1.5, 2, 3, 4, 5) if radii[0] <= radius <= radii[-1]]
        ax.set_xticks(ticks, labels=[f"{radius:g}" for radius in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ranked_bins = {}
        for bin_id, (left, right) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            member = bins == bin_id
            if not member.any():
                continue
            centre = np.median(frame.radius[member])
            obs = yobs[member]
            reps = yrep[:, member]
            pred_bin_median = np.median(reps, axis=1)
            reference = med[member]
            observed_width = np.diff(np.quantile(obs - reference, [0.1, 0.9]))[0]
            pred_width = np.diff(np.quantile(reps - reference, [0.1, 0.9], axis=1), axis=0)[0]
            rep_median_low, rep_median, rep_median_high = np.quantile(pred_bin_median, [0.05, 0.5, 0.95])
            rep_width_low, rep_width_high = np.quantile(pred_width, [0.05, 0.95])
            bin_rows.append(dict(
                kind=kind, radius_lower=left, radius_upper=right, n=int(member.sum()),
                median_obs_mass=np.exp(np.median(obs)), median_rep_mass=np.exp(rep_median),
                median_rep_mass_q05=np.exp(rep_median_low), median_rep_mass_q95=np.exp(rep_median_high),
                log_width_obs=observed_width, log_width_rep_q05=rep_width_low, log_width_rep_q95=rep_width_high,
            ))
            ranked_bins[centre] = np.exp([rep_median_low, rep_median, rep_median_high, np.median(obs)])
        centres = np.array(list(ranked_bins))
        low_bin, med_bin, hi_bin, obs_bin = np.array(list(ranked_bins.values())).T
        ax.errorbar(
            centres, med_bin, yerr=[med_bin - low_bin, hi_bin - med_bin], fmt="o", ms=4,
            color=COLORS[kind], capsize=2, label="Replicated bin median, central 90%",
        )
        ax.scatter(centres, obs_bin, s=24, marker="D", facecolor="white", edgecolor="black",
                   linewidth=0.8, zorder=3, label="Catalogue bin median")
        for name, idx in (("below_q05", yobs < lo), ("above_q95", yobs > hi)):
            threshold = lo if name == "below_q05" else hi
            simulated_tail = (yrep < threshold) if name == "below_q05" else (yrep > threshold)
            tail_rows.append(dict(
                kind=kind, statistic=name, observed=int(idx.sum()),
                replicated_q05=np.quantile(simulated_tail.sum(axis=1), 0.05),
                replicated_q95=np.quantile(simulated_tail.sum(axis=1), 0.95),
            ))
        planet_rows.append(frame[["pl_name", "radius", "mass"]].iloc[order].assign(
            kind=kind, mass_rep_q05=np.exp(lo[order]), mass_rep_q50=np.exp(med[order]), mass_rep_q95=np.exp(hi[order])
        ))
    axes[0, 0].set_ylabel("Prior predictive true mass (Earth masses)")
    axes[1, 0].set_ylabel("Reported mass (Earth masses)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=7)
    radius_axes[0].set_ylabel("Planets per bin")
    radius_axes[0].legend(frameon=False, fontsize=7)
    save_figure(fig, args.figures / "validation_predictive")
    save_figure(radius_fig, args.figures / "validation_radius")
    pd.DataFrame(prior_rows).to_csv(args.output / "prior_anchors.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(args.output / "ppc_bins.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(args.output / "ppc_tails.csv", index=False)
    pd.DataFrame(radius_rows).to_csv(args.output / "ppc_radius.csv", index=False)
    pd.concat(planet_rows, ignore_index=True).to_csv(args.output / "ppc_planets.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("cv", "ppc", "recovery"):
        command = sub.add_parser(mode)
        command.add_argument("--csv", type=Path, default=Path("data/clean/ps-default.csv"))
        command.add_argument("--cut", type=float, default=4.0)
        command.add_argument("--seed", type=int, default=53830)
        command.add_argument("--order", type=int, default=32)
        command.add_argument("--prior", choices=("default", "wide"), default="default")
        command.add_argument("--output", type=Path, default=Path("results"))
        if mode != "ppc":
            command.add_argument("--draws", type=int, default=500)
            command.add_argument("--tune", type=int, default=500)
            command.add_argument("--chains", type=int, default=4 if mode == "cv" else 2)
            command.add_argument("--cores", type=int, default=1)
            command.add_argument("--progress", action="store_true")
        if mode != "recovery":
            command.add_argument("--predictive-draws", type=int, default=2000)
            command.add_argument("--figures", type=Path, default=Path("figures"))
        if mode == "cv":
            command.add_argument("--folds", type=int, default=4)
            command.add_argument("--score-order", type=int, default=48)
            command.add_argument("--kinds", choices=KINDS, nargs="+", default=BASE_KINDS)
            command.add_argument("--compare-to", type=Path, help="Scores from other models on these same folds")
        if mode == "ppc":
            command.add_argument("--normal-trace", type=Path, required=True)
            command.add_argument("--robust-trace", type=Path, required=True)
            command.add_argument("--curved-trace", type=Path)
        if mode == "recovery":
            command.add_argument("--replicates", type=int, default=12)
            command.add_argument("--kinds", choices=KINDS, nargs="+", default=BASE_KINDS)
            command.add_argument("--size", type=int, help="Planets per simulated dataset, defaulting to catalogue size")
    args = parser.parse_args()
    if args.mode == "recovery" and (args.replicates < 1 or (args.size is not None and args.size < 1)):
        parser.error("Recovery needs positive replicate and sample counts.")
    args.output.mkdir(parents=True, exist_ok=True)
    if hasattr(args, "figures"):
        args.figures.mkdir(parents=True, exist_ok=True)
    frame = read_data(args.csv, args.cut)
    {"cv": cross_validate, "ppc": predictive_checks, "recovery": recovery}[args.mode](args, frame)


if __name__ == "__main__":
    main()
