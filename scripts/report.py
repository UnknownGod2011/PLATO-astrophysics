"""Summarise fitted population relations and generate the mass–radius figure."""

import argparse
import json
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from model import TAIL_SCALE, read_data


plt.switch_backend("Agg")
FIT_LABELS = {"normal": "Gaussian log scatter", "robust": "Two-width log scatter",
              "curved": "Curved trend and varying scatter"}
COLORS = {"normal": "#007C83", "robust": "#A14D25", "curved": "#65419A"}


def mass_quantiles(trace, radius, rng):
    alpha, beta, scatter = (trace[name].values.ravel()[:, None] for name in ("alpha", "beta", "scatter"))
    x = np.log(radius / 2)
    log_location = alpha + beta * x
    radius_scale = np.ones((1, len(x)))
    if "curvature" in trace:
        log_location += trace.curvature.values.ravel()[:, None] * x**2
        radius_scale = np.exp(trace.scatter_slope.values.ravel()[:, None] * x)
    width = scatter
    if "tail_fraction" in trace:
        draw_broad = rng.random((len(alpha), 192)) < trace.tail_fraction.values.ravel()[:, None]
        width = scatter * np.where(draw_broad, TAIL_SCALE, 1.0)
    draws = rng.standard_normal((len(alpha), 192)) * width
    median_band = np.exp(np.quantile(log_location, [.05, .50, .95], axis=0))
    predictive = np.empty((2, len(radius)))
    for i, (location, scale) in enumerate(zip(log_location.T, radius_scale.T)):
        predictive[:, i] = np.exp(np.quantile(draws * scale[:, None] + location[:, None], [.05, .95]))
    return median_band, predictive


def write_summary(fits, out):
    rows = []
    for folder in sorted(fits.iterdir()):
        if not (folder / "run.json").exists():
            continue
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        trace = az.from_netcdf(folder / "trace.nc").posterior
        row = {"scenario": folder.name, "n": run["sample_size"], **run["diagnostics"]}
        curvature = trace.get("curvature", 0)
        quantities = {
            "mass_at_1": np.exp(trace.alpha - np.log(2) * trace.beta + curvature * np.log(2)**2),
            "mass_at_2": np.exp(trace.alpha),
            "mass_at_3": np.exp(trace.alpha + np.log(1.5) * trace.beta + curvature * np.log(1.5)**2),
            "slope": trace.beta,
            "intrinsic_core_factor": np.exp(trace.scatter),
        }
        if "curvature" in trace:
            quantities["curvature"] = trace.curvature
            quantities["scatter_slope"] = trace.scatter_slope
        if "tail_fraction" in trace:
            quantities["broad_fraction"] = trace.tail_fraction
        for name, values in quantities.items():
            for label, value in zip(("p05", "median", "p95"), np.quantile(values, [.05, .5, .95])):
                row[f"{name}_{label}"] = value
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.7g")


def write_loo_comparison(fits, out):
    baseline = pd.read_csv(fits / "normal" / "psis.csv").set_index(["hostname", "pl_name"])
    rows = []
    for name in ("robust", "curved"):
        path = fits / name / "psis.csv"
        if not path.exists():
            continue
        candidate = pd.read_csv(path).set_index(baseline.index.names)
        if not candidate.index.equals(baseline.index):
            raise ValueError("PSIS comparison requires identical planets, in the same order")
        delta = candidate.loo_i - baseline.loo_i
        host_delta = delta.groupby(level="hostname").sum()
        rows.append({"model": name, "elpd_difference_vs_normal": delta.sum(),
                     "paired_planet_se": np.sqrt(len(delta) * delta.var()),
                     "paired_host_se": np.sqrt(len(host_delta) * host_delta.var()),
                     "largest_positive_contribution": delta.max(), "planet": delta.idxmax()[1]})
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.7g")


def write_prior_sensitivity(fits, out):
    rows = []
    for name in FIT_LABELS:
        path = fits / name / "trace.nc"
        if not path.exists():
            continue
        p = {key: value.values.ravel() for key, value in az.from_netcdf(path).posterior.data_vars.items()}
        residuals = [(p["alpha"] - np.log(5)), (p["beta"] - 1.5) / 1.25, p["scatter"] / .75,
                     p["radius_mu"] / .60, (np.log(p["radius_sd"]) - np.log(.42)) / .55]
        if name == "curved":
            residuals += [p["curvature"], p["scatter_slope"] / .8]
        # Posterior prior-ratio weights. Normalisation constants cancel within a fit.
        ratio = .5 * (1 - 1 / 1.7**2) * np.sum(np.square(residuals), axis=0)
        if name == "robust":
            ratio -= 5 * np.log1p(-p["tail_fraction"])
        log_weight, k = az.psislw(ratio)
        weight = np.exp(log_weight)
        values = {"median_mass_at_2": np.exp(p["alpha"]), "slope_at_2": p["beta"], "log_scatter_at_2": p["scatter"]}
        for key in ("curvature", "scatter_slope", "tail_fraction"):
            if key in p:
                values[key] = p[key]
        for key, draws in values.items():
            order = np.argsort(draws)
            quantiles = np.cumsum(weight[order]) - .5 * weight[order]
            low, median, high = np.interp([.05, .5, .95], quantiles, draws[order])
            rows.append({"model": name, "quantity": key, "default_median": np.median(draws),
                         "wide_p05": low, "wide_median": median, "wide_p95": high,
                         "pareto_k": float(k), "weight_ess": 1 / np.sum(weight**2)})
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.7g")


def plot_relation(fits, figures, seed):
    frame = read_data(Path("data/clean/ps-default.csv"), 4)
    radius = np.geomspace(frame.radius.min(), 4, 100)
    rng = np.random.default_rng(seed)
    names = [name for name in FIT_LABELS if (fits / name / "trace.nc").exists()]
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4.4), sharey=True, layout="constrained")
    for ax, name in zip(np.atleast_1d(axes), names):
        trace = az.from_netcdf(fits / name / "trace.nc").posterior
        band, prediction = mass_quantiles(trace, radius, rng)
        ax.set_title(FIT_LABELS[name], loc="left", fontsize=11, fontweight="bold")
        ax.fill_between(radius, *prediction, color=COLORS[name], alpha=.11, label="90% latent population prediction")
        ax.fill_between(radius, band[0], band[2], color=COLORS[name], alpha=.28, label="90% credible interval for median")
        ax.errorbar(frame.radius, frame.mass, xerr=frame[["radius_err_minus", "radius_err_plus"]].to_numpy().T,
                    yerr=frame[["mass_err_minus", "mass_err_plus"]].to_numpy().T,
                    fmt="none", ecolor="#454b52", elinewidth=.45, alpha=.20, rasterized=True)
        ax.scatter(frame.radius, frame.mass, s=5, color="#282c34", alpha=.36, edgecolors="none", rasterized=True)
        ax.plot(radius, band[1], color=COLORS[name], lw=1.8, label="Posterior median relation")
        ax.set(xscale="log", yscale="log", xlabel=r"Radius ($R_\oplus$)",
               xlim=(.9 * (frame.radius - frame.radius_err_minus).min(), 4.7))
        ax.set_xticks([.4, .6, 1, 2, 3, 4], labels=["0.4", "0.6", "1", "2", "3", "4"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", alpha=.16, linewidth=.55)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel(r"Mass ($M_\oplus$)")
    np.atleast_1d(axes)[-1].legend(loc="upper left", frameon=False, fontsize=7.7)
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"mass-radius-relation.{ext}", dpi=260)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=Path("results/fits"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--seed", type=int, default=53830)
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True, parents=True)
    write_summary(args.fits, args.fits.parent / "sensitivity.csv")
    write_loo_comparison(args.fits, args.fits.parent / "psis-comparison.csv")
    write_prior_sensitivity(args.fits, args.fits.parent / "prior-sensitivity.csv")
    radii = np.array([1., 1.5, 2., 3., 4.])
    rows = []
    for name in FIT_LABELS:
        path = args.fits / name / "trace.nc"
        if not path.exists():
            continue
        trace = az.from_netcdf(path).posterior
        band, prediction = mass_quantiles(trace, radii, np.random.default_rng(args.seed))
        for radius, (low, median, high), (p_low, p_high) in zip(radii, band.T, prediction.T):
            rows.append({"model": name, "radius": radius, "median_mass": median,
                         "median_ci05": low, "median_ci95": high, "predictive05": p_low, "predictive95": p_high})
    pd.DataFrame(rows).to_csv(args.fits.parent / "mass-predictions.csv", index=False, float_format="%.7g")
    plot_relation(args.fits, args.figures, args.seed)


if __name__ == "__main__":
    main()
