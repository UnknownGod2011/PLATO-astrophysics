"""Marginal PyMC errors-in-variables population models."""

import os
from functools import lru_cache

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor.compile.mode import Mode
from scipy.linalg import eigh_tridiagonal
from scipy.special import log_ndtr, logsumexp


TAIL_SCALE = 4.0
PARAMETERS = ("alpha", "beta", "scatter", "radius_mu", "radius_sd")
SHAPE_PARAMETERS = ("curvature", "scatter_slope")
LOG_2PI = np.log(2 * np.pi)


def read_data(path, cut, errors="endpoint", exclude=()):
    frame = pd.read_csv(path)
    frame = frame.loc[(frame.radius <= cut) & ~frame.pl_name.isin(exclude)].copy()
    if errors == "drop-zero":
        frame = frame.loc[(frame.radius > frame.radius_err_minus) & (frame.mass > frame.mass_err_minus)].copy()
    if frame.empty or frame.pl_name.duplicated().any() or frame.hostname.isna().any():
        raise ValueError("Expected a nonempty sample with unique planet names and identified hosts")
    for axis, column, pivot in [("x", "radius", 2), ("y", "mass", 1)]:
        central, lower, upper = frame[[column, f"{column}_err_minus", f"{column}_err_plus"]].to_numpy(dtype=float).T
        if not np.isfinite([central, lower, upper]).all() or np.any(np.array([central, lower, upper]) <= 0):
            raise ValueError(f"Expected positive finite reported {column} and both error magnitudes")
        frame[axis] = np.log(central / pivot)
        lo, hi = lower / central, upper / central
        valid = lo < 1
        frame[f"{column}_zero_endpoint"] = ~valid
        if errors in {"endpoint", "drop-zero"}:
            lo[valid] = -np.log1p(-lo[valid])
            hi = np.log1p(hi)
        elif errors == "symmetric":
            lo = hi = (lo + hi) / 2
        elif errors != "delta":
            raise ValueError(f"Unknown error rule {errors}")
        frame[f"s{axis}_lo"], frame[f"s{axis}_hi"] = lo, hi
    return frame.reset_index(drop=True)


@lru_cache(maxsize=None)
def half_normal_rule(order, efficient=False):
    size, upper = (128, 12) if efficient else (order, 9)
    node, weight = np.polynomial.legendre.leggauss(size)
    z = (node + 1) * upper / 2
    log_weight = np.log(weight * upper) - 0.5 * (z**2 + LOG_2PI)
    if not efficient:
        return z, log_weight
    # Compress the fine positive reference measure to a Gaussian quadrature rule.
    previous = np.zeros_like(z)
    total = logsumexp(log_weight)
    current = np.exp((log_weight - total) / 2)
    diagonal, off_diagonal = [], []
    for _ in range(order):
        residual = z * current
        diagonal.append(np.dot(current, residual))
        residual -= diagonal[-1] * current
        if off_diagonal:
            residual -= off_diagonal[-1] * previous
        off_diagonal.append(np.linalg.norm(residual))
        previous, current = current, residual / off_diagonal[-1]
    node, vectors = eigh_tridiagonal(diagonal, off_diagonal[:-1], lapack_driver="stev")
    return node, total + 2 * np.log(np.abs(vectors[0]))


def _normal_logpdf(value, mu, sd):
    return -0.5 * (((value - mu) / sd)**2 + LOG_2PI) - np.log(sd)


def _measurement_convolution(d, scatter, lo, hi, logcdf, log, logaddexp):
    # The product of the two Gaussian kernels leaves a one-sided Normal integral.
    v_lo = (scatter**2 + lo**2)**0.5
    v_hi = (scatter**2 + hi**2)**0.5
    part_lo = log(lo) + _normal_logpdf(d, 0, v_lo) + logcdf(d * lo / (scatter * v_lo))
    part_hi = log(hi) + _normal_logpdf(d, 0, v_hi) + logcdf(-d * hi / (scatter * v_hi))
    return logaddexp(part_lo, part_hi) + np.log(2) - log(lo + hi)


def _inputs(frame, order, efficient=False):
    z, log_weight = half_normal_rule(order, efficient)
    x, y, xlo, xhi, ylo, yhi = frame[["x", "y", "sx_lo", "sx_hi", "sy_lo", "sy_hi"]].to_numpy().T
    shift = np.concatenate((-xlo[:, None] * z, xhi[:, None] * z), axis=1)
    log_side = np.log(np.stack((xlo, xhi), axis=1) / (xlo + xhi)[:, None])
    log_weight = (log_side[:, :, None] + log_weight).reshape(len(x), -1)
    return shift, x[:, None] + shift, log_weight, y[:, None], ylo[:, None], yhi[:, None]


def _grouped_inputs(frame, order):
    groups = np.digitize(frame[["sx_lo", "sx_hi"]].max(axis=1), [.08, .16, .30])
    for group, degree in enumerate((10, 14, 18, 32)):
        use = groups == group
        if use.any():
            yield use, _inputs(frame.loc[use], min(order, degree), efficient=True)


def _log_likelihood(inputs, cut, alpha, beta, scatter, radius_mu, radius_sd, tail_fraction=None, shape=None):
    shift, x_true, log_weight, y, ylo, yhi = inputs
    radius_terms = _normal_logpdf(x_true, radius_mu, radius_sd) + log_weight
    radius_cut = logsumexp(log_ndtr((np.log(cut / 2) + shift - radius_mu) / radius_sd) + log_weight, axis=-1)
    d = y - alpha - beta * x_true
    if shape is not None:
        curvature, scatter_slope = shape
        d -= curvature * x_true**2
        scatter = scatter * np.exp(scatter_slope * x_true)
    mass = _measurement_convolution(d, scatter, ylo, yhi, log_ndtr, np.log, np.logaddexp)
    if tail_fraction is not None:
        tail = _measurement_convolution(d, TAIL_SCALE * scatter, ylo, yhi, log_ndtr, np.log, np.logaddexp)
        mass = np.logaddexp(mass + np.log1p(-tail_fraction), tail + np.log(tail_fraction))
    return logsumexp(radius_terms + mass, axis=-1) - radius_cut, logsumexp(radius_terms, axis=-1) - radius_cut


def _fit_likelihood(inputs, cut, alpha, beta, scatter, radius_mu, radius_sd, tail, shape=None):
    """Use density space for the NUTS graph, with a guard below floating-point range."""
    shift, x_true, log_weight, y, lo, hi = inputs
    weight = np.exp(log_weight)
    z = (x_true - radius_mu) / radius_sd
    d = y - alpha - beta * x_true
    if shape is not None:
        curvature, scatter_slope = shape
        d -= curvature * x_true**2
        scatter = scatter * pt.exp(scatter_slope * x_true)

    def cdf(z):
        return 0.5 * pt.erfc(-z / np.sqrt(2))

    def mass_pdf(width):
        v_lo, v_hi = pt.sqrt(width**2 + lo**2), pt.sqrt(width**2 + hi**2)
        z_lo, z_hi = d / v_lo, d / v_hi
        left = (lo / v_lo) * pt.exp(-0.5 * z_lo**2) * cdf(z_lo * lo / width)
        right = (hi / v_hi) * pt.exp(-0.5 * z_hi**2) * cdf(-z_hi * hi / width)
        return (left + right) * np.sqrt(2 / np.pi) / (lo + hi)

    mass = mass_pdf(scatter)
    if tail is not None:
        mass = (1 - tail) * mass + tail * mass_pdf(TAIL_SCALE * scatter)
    joint = (weight * pt.exp(-0.5 * z**2) * mass).sum(axis=1) / (np.sqrt(2 * np.pi) * radius_sd)
    accept = (weight * cdf((np.log(cut / 2) + shift - radius_mu) / radius_sd)).sum(axis=1)
    return (pt.log(pt.maximum(joint, 1e-300)) - pt.log(pt.maximum(accept, 1e-300))).sum()


def build_model(frame, cut, kind="normal", order=32, prior="default"):
    if kind not in {"normal", "robust", "curved"} or prior not in {"default", "wide"}:
        raise ValueError(f"Unknown model {kind} or prior {prior}")
    width = 1.7 if prior == "wide" else 1
    with pm.Model() as model:
        alpha = pm.Normal("alpha", np.log(5), width)
        beta = pm.Normal("beta", 1.5, 1.25 * width)
        scatter = pm.HalfNormal("scatter", 0.75 * width)
        radius_mu = pm.Normal("radius_mu", 0, 0.6 * width)
        radius_sd = pm.LogNormal("radius_sd", np.log(0.42), 0.55 * width)
        tail = pm.Beta("tail_fraction", 1, 4 if prior == "wide" else 9) if kind == "robust" else None
        shape = None
        if kind == "curved":
            shape = pm.Normal("curvature", 0, width), pm.Normal("scatter_slope", 0, .8 * width)
        logp = [_fit_likelihood(inputs, cut, alpha, beta, scatter, radius_mu, radius_sd, tail, shape)
                for _, inputs in _grouped_inputs(frame, order)]
        pm.Potential("marginal_observations", pt.stack(logp).sum())
    return model


def fit(frame, cut, kind="normal", draws=800, tune=800, chains=4, seed=53830,
        order=32, prior="default", cores=1, progress=False):
    sampler = os.environ.get("PLATO_NUTS", "numpyro")
    kwargs = {}
    if sampler == "pymc":
        mode = Mode(linker="vm", optimizer="fast_run").excluding("fusion")
        kwargs["compile_kwargs"] = {"mode": mode}
    else:
        initial = np.random.default_rng(seed).normal(size=(chains, 6))
        kwargs["initvals"] = [
            dict(alpha=np.log(5) + .25 * a, beta=1.5 + .4 * b, scatter=.5 * np.exp(.25 * s),
                 radius_mu=.15 * m, radius_sd=.42 * np.exp(.2 * r))
            | ({"tail_fraction": .12 * np.exp(.3 * t)} if kind == "robust" else {})
            | ({"curvature": .2 * b, "scatter_slope": .2 * t} if kind == "curved" else {})
            for a, b, s, m, r, t in initial
        ]
        kwargs["nuts_sampler_kwargs"] = {"chain_method": "sequential", "jitter": False}
    with build_model(frame, cut, kind, order, prior):
        idata = pm.sample(draws, tune=tune, chains=chains, cores=cores, random_seed=seed,
                          target_accept=0.92, progressbar=progress, blas_cores=1,
                          nuts_sampler=sampler, **kwargs)
    if sampler == "numpyro":
        import jax

        jax.clear_caches()
    return idata


def pointwise(frame, cut, kind, idata, order=48, efficient=False):
    groups = list(_grouped_inputs(frame, order)) if efficient else [(slice(None), _inputs(frame, order))]
    names = PARAMETERS + {"normal": (), "robust": ("tail_fraction",), "curved": SHAPE_PARAMETERS}[kind]
    chains, draws = (idata.posterior.sizes[key] for key in ("chain", "draw"))
    params = np.stack([idata.posterior[name].values.ravel() for name in names])
    joint = np.empty((chains * draws, len(frame)))
    radius = np.empty_like(joint)
    for keep, inputs in groups:
        for batch in range(0, chains * draws, 32):
            section = slice(batch, batch + 32)
            batch_params = params[:, section, None, None]
            extra = {"shape": batch_params[5:]} if kind == "curved" else {}
            shared = batch_params[:5] if kind == "curved" else batch_params
            joint[section, keep], radius[section, keep] = _log_likelihood(inputs, cut, *shared, **extra)
    return joint.reshape(chains, draws, -1), radius.reshape(chains, draws, -1)


def sampler_diagnostics(idata):
    summary = az.summary(idata, round_to="none")
    stats = idata.sample_stats
    return {
        "chains": int(stats.sizes["chain"]),
        "draws_per_chain": int(stats.sizes["draw"]),
        "divergences": int(stats.diverging.sum()),
        "max_rhat": float(summary.r_hat.max()),
        "min_bulk_ess": float(summary.ess_bulk.min()),
        "min_tail_ess": float(summary.ess_tail.min()),
        "max_relative_mcse_mean": float((summary.mcse_mean / summary.sd).max()),
        "min_bfmi": float(az.bfmi(idata).min()),
        "max_tree_depth": int(stats.tree_depth.max()),
        "tree_depth_10_or_more": int((stats.tree_depth >= 10).sum()),
    }, summary
