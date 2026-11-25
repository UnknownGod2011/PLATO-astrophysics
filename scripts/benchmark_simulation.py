"""Matched low-precision experiments on a frozen radius and uncertainty design."""

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm

from benchmark_model import TAIL_SCALE, latent_mass, pure_iron, radius_given_report, split_noise

TRUTHS = {
    "wrf": dict(alpha=np.log(2.5), beta=1.45, scatter=1.9),
    "normal": dict(alpha=np.log(5.7), beta=1.60, scatter=.32),
    "robust": dict(alpha=np.log(5.7), beta=1.60, scatter=.32, tail_fraction=.10),
    "curved": dict(alpha=np.log(5.7), beta=1.60, scatter=.32, curvature=-.70, scatter_slope=.65),
}


def _log_quantile(kind, x, p, q):
    if kind == "wrf":
        mu, sd = np.exp(p["alpha"]+p["beta"]*(x+np.log(2))), p["scatter"]
        cap = pure_iron(2*np.exp(x))
        return np.log(np.maximum(truncnorm.ppf(q, -mu/sd, (cap-mu)/sd, loc=mu, scale=sd), 1e-300))
    mu = p["alpha"]+p["beta"]*x
    sd = p["scatter"]
    if kind == "curved":
        mu = mu+p["curvature"]*x*x
        sd = sd*np.exp(p["scatter_slope"]*x)
    z = ndtri(q)
    if kind == "robust" and q != .5:
        f = p["tail_fraction"]
        left, right = np.full_like(f, -12.), np.full_like(f, 12.)
        for _ in range(35):
            z = (left+right)/2
            below = (1-f)*ndtr(z)+f*ndtr(z/TAIL_SCALE) < q
            left, right = np.where(below, z, left), np.where(below, right, z)
    return mu+sd*z


def functionals(kind, p):
    if kind != "wrf":
        return {"median_mass_at_2": np.exp(p["alpha"]), "log_slope_at_2": p["beta"],
                "log68_scatter_at_2": (_log_quantile(kind, 0, p, .84)-_log_quantile(kind, 0, p, .16))/2,
                "log_curvature_at_2": np.zeros_like(p["alpha"])+p.get("curvature", 0.),
                "log_scatter_slope_at_2": np.zeros_like(p["alpha"])+p.get("scatter_slope", 0.)}
    eps = .025
    low = _log_quantile(kind, -eps, p, .5)
    mid = _log_quantile(kind, 0., p, .5)
    high = _log_quantile(kind, eps, p, .5)

    def scatter(x):
        return (_log_quantile(kind, x, p, .84)-_log_quantile(kind, x, p, .16))/2

    return {"median_mass_at_2": np.exp(mid), "log_slope_at_2": (high-low)/(2*eps),
            "log68_scatter_at_2": scatter(0.), "log_curvature_at_2": (low-2*mid+high)/(2*eps**2),
            "log_scatter_slope_at_2": (np.log(scatter(eps))-np.log(scatter(-eps)))/(2*eps)}


def make_catalogue(rng, bank, kind, size, precision):
    sample = bank.iloc[rng.integers(len(bank), size=size)].copy().reset_index(drop=True)
    population = TRUTHS[kind]
    true_radius = radius_given_report(rng, sample)
    true_mass = latent_mass(rng, kind, np.log(true_radius/2), population)
    nominal_mass = np.exp(_log_quantile(kind, np.log(sample.radius.to_numpy()/2), population, .5))
    raw_widths = sample[["mass_err_minus", "mass_err_plus"]].to_numpy()
    reference_quality = bank.mass/bank[["mass_err_minus", "mass_err_plus"]].max(axis=1)
    quality = sample.mass.to_numpy()/raw_widths.max(axis=1)
    relative_quality = np.exp(np.clip(np.log(quality/np.median(reference_quality)), np.log(.55), np.log(1.8)))
    max_error = nominal_mass/(precision*relative_quality)
    widths = raw_widths * (max_error/raw_widths.max(axis=1))[:, None]
    sample["mass_err_minus"], sample["mass_err_plus"] = widths.T
    sample["mass"] = true_mass + split_noise(rng, *widths.T, true_mass.shape)
    sample["true_radius"], sample["true_mass"] = true_radius, true_mass
    sample["design_precision"] = nominal_mass/max_error
    return sample
