"""Conditional mass benchmark on a common, signed Earth-mass reporting scale."""

from functools import lru_cache

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import log_ndtr as jlogcdf, logsumexp as jlogsumexp
from numpyro.infer import MCMC, NUTS, init_to_value
from scipy.linalg import eigh_tridiagonal
from scipy.special import ndtr, ndtri, logsumexp, roots_legendre
from scipy.stats import truncnorm

jax.config.update("jax_enable_x64", True)

KINDS = ("normal", "robust", "curved", "wrf")
RMIN, RMAX = .17, 10.
TAIL_SCALE = 4.
LABELS = { "normal": "Gaussian log scatter", "robust": "Two-width log scatter",
          "curved": "Curved log scatter", "wrf": "Wolfgang additive scatter"}
MASS_FIELDS = ("mass", "mass_err_minus", "mass_err_plus")
RADIUS_FIELDS = ("radius", "radius_err_minus", "radius_err_plus")
LOG2PI = np.log(2 * np.pi)


def pure_iron(radius, xp=np):
    """The larger real root of Wolfgang et al. Eq. 5, in Earth masses."""
    a, b, c = .0975, .4938, .7932
    return 10**((2 * (radius - c)) / (b + xp.sqrt(b*b + 4*a*(radius-c))))


def split_noise(rng, lo, hi, shape):
    """Report minus truth: + uses the lower quoted width and - the upper."""
    positive = rng.random(shape) < lo / (lo + hi)
    return np.abs(rng.standard_normal(shape)) * np.where(positive, lo, -hi)


def _errors(frame, fields, errors):
    report, lo, hi = frame[list(fields)].to_numpy(dtype=float).T
    if not np.isfinite([report, lo, hi]).all() or (lo <= 0).any() or (hi <= 0).any():
        raise ValueError("Reports and error widths must be finite and both widths positive")
    if errors == "symmetric":
        lo = hi = (lo + hi) / 2
    elif errors != "archive":
        raise ValueError(f"Unknown error treatment: {errors}")
    return report, lo, hi


def radius_given_report(rng, frame, errors="archive", shape=None):
    report, lo, hi = _errors(frame, RADIUS_FIELDS, errors)
    shape = report.shape if shape is None else shape
    intervals = []
    for scale, left, right in ((lo, RMIN, np.minimum(report, RMAX)),
                               (hi, np.maximum(report, RMIN), RMAX)):
        qa, qb = ndtr((left-report)/scale), ndtr((right-report)/scale)
        intervals.append((qa, np.maximum(qb-qa, 0), scale))
    qa, a, sa = intervals[0]
    qb, b, sb = intervals[1]
    use_left = rng.random(shape) < a*sa/(a*sa+b*sb)
    probability = np.where(use_left, qa, qb) + rng.random(shape)*np.where(use_left, a, b)
    return report + np.where(use_left, sa, sb) * ndtri(np.clip(probability, 1e-15, 1-1e-15))


@lru_cache(maxsize=24)
def _rule(order):
    return roots_legendre(order)


def radius_rule(frame, errors, degree=8):
    report, lo, hi = _errors(frame, RADIUS_FIELDS, errors)
    z, w = _rule(max(48, 3*degree))
    nodes, weights = [], []
    common_scale = np.maximum(lo, hi)
    for scale, left, right in ((lo, RMIN, np.minimum(report, RMAX)),
                               (hi, np.maximum(report, RMIN), RMAX)):
        za = np.maximum((left-report)/scale, -10)
        zb = np.maximum(za, np.minimum((right-report)/scale, 10))
        u = (zb+za)[:, None]/2 + (zb-za)[:, None]/2*z
        nodes.append(u * (scale/common_scale)[:, None])
        weights.append(w*(zb-za)[:, None]*scale[:, None]*np.exp(-u*u/2))
    nodes, weights = np.concatenate(nodes, axis=1), np.concatenate(weights, axis=1)
    if (weights.sum(axis=1) <= 0).any():
        raise ValueError("A radius report has no support within ten error widths of the radius prior")
    weights /= weights.sum(axis=1, keepdims=True)
    # Gaussian quadrature of the conditional radius distribution from a dense reference rule.
    prev, cur = np.zeros_like(nodes), np.sqrt(weights)
    diagonal, off = [], []
    for _ in range(degree):
        res = nodes*cur
        diagonal.append((cur*res).sum(axis=1))
        res -= diagonal[-1][:, None]*cur
        if off:
            res -= off[-1][:, None]*prev
        off.append(np.linalg.norm(res, axis=1))
        prev, cur = cur, res/off[-1][:, None]
    rules = [eigh_tridiagonal(a, b[:-1], lapack_driver="stev") for a, b in zip(np.array(diagonal).T, np.array(off).T)]
    radius = report[:, None] + common_scale[:, None]*np.stack([q[0] for q in rules])
    weight = np.stack([q[1][0]**2 for q in rules])
    return np.log(radius/2), np.log(weight)


def radius_degree(kind, order, scoring=False):
    if kind == 'wrf':
        return max(40 if scoring else 32, order//2)
    return max(12 if scoring else 8, order//2)


def prepared(frame, errors="archive", radius_order=8):
    x, logw = radius_rule(frame, errors, radius_order)
    y, lo, hi = _errors(frame, MASS_FIELDS, errors)
    return x, logw, y[:, None], lo[:, None], hi[:, None]


def _log_interval(lo, hi, xp, logcdf):
    # Reflect positive-tail intervals before subtracting two Gaussian CDFs.
    a = xp.where(lo > 0, -hi, lo)
    b = xp.where(lo > 0, -lo, hi)
    log_b = logcdf(b)
    gap = xp.minimum(logcdf(a)-log_b, -1e-16)
    return log_b + xp.log(-xp.expm1(gap))


def _wolfgang(observed, lo, hi, x, p, xp, logcdf):
    mu = xp.exp(p["alpha"] + p["beta"]*(x+np.log(2)))
    sigma = p["scatter"]
    upper = pure_iron(2*xp.exp(x), xp)
    norm = _log_interval(-mu/sigma, (upper-mu)/sigma, xp, logcdf)
    parts = []
    for error, left, right in ((lo, xp.zeros_like(upper), xp.minimum(observed, upper)),
                               (hi, xp.maximum(observed, 0), upper)):
        width = xp.sqrt(sigma**2+error**2)
        conditional_mu = mu*(error/width)**2 + observed*(sigma/width)**2
        conditional_sd = sigma*error/width
        valid = right > left
        right = xp.where(valid, right, left+conditional_sd)
        lprob = _log_interval((left-conditional_mu)/conditional_sd,
                              (right-conditional_mu)/conditional_sd, xp, logcdf)
        lpdf = -.5*(((observed-mu)/width)**2+LOG2PI)-xp.log(width)
        parts.append(xp.where(valid, lpdf+lprob+xp.log(2*error/(lo+hi)), -1e300))
    peak = xp.maximum(*parts)
    return peak+xp.log(xp.exp(parts[0]-peak)+xp.exp(parts[1]-peak))-norm


def _log_population(kind, observed, lo, hi, x, p, order, xp):
    if xp is np:
        observed, lo, hi, x = np.broadcast_arrays(observed, lo, hi, x)
    mu = p["alpha"] + p["beta"]*x
    scatter = p["scatter"]
    if kind == "curved":
        mu += p["curvature"]*x*x
        scatter = scatter*xp.exp(p["scatter_slope"]*x)
    node, weight = _rule(order)
    scatter = scatter + xp.zeros_like(mu)
    anchors = xp.stack([xp.log(xp.maximum(v, 1e-50)) for v in
                        (observed-5*lo, observed, observed+5*hi)], axis=-1)
    zeros = xp.zeros_like(mu)[..., None]

    def convolve(sd):
        # Split in intrinsic standard deviations at the report and its two likelihood shoulders.
        edges = xp.sort(xp.concatenate((xp.clip((anchors-mu[..., None])/sd[..., None], -10, 10),
                                       zeros-10, zeros, zeros+10), axis=-1), axis=-1)
        mid = (edges[..., :-1]+edges[..., 1:])/2
        half = (edges[..., 1:]-edges[..., :-1])/2
        z = mid[..., None]+half[..., None]*node
        true_mass = xp.exp(mu[..., None, None]+sd[..., None, None]*z)
        residual = observed[..., None, None]-true_mass
        width = xp.where(residual >= 0, lo[..., None, None], hi[..., None, None])
        exponent = -.5*(z*z+(residual/width)**2)
        return ((xp.exp(exponent)*weight).sum(axis=-1)*half).sum(axis=-1)/(np.pi*(lo+hi))

    density = convolve(scatter)
    if kind == "robust":
        density = (1-p["tail_fraction"])*density+p["tail_fraction"]*convolve(TAIL_SCALE*scatter)
    return xp.log(xp.maximum(density, 1e-300))


def mass_logpdf(kind, observed, lo, hi, log_radius, parameters, order=12, xp=jnp, logcdf=jlogcdf):
    if kind not in KINDS:
        raise ValueError(f"Unknown mass family {kind}")
    if kind == "wrf":
        return _wolfgang(observed, lo, hi, log_radius, parameters, xp, logcdf)
    return _log_population(kind, observed, lo, hi, log_radius, parameters, order, xp)


def _pointwise(data, p, kind, order):
    x, logw, y, lo, hi = data
    return jlogsumexp(logw+mass_logpdf(kind, y, lo, hi, x, p, order), axis=1)


def _tensor_logcdf(value, pt):
    # Keep both branches finite so the unused branch has a finite derivative.
    left = pt.minimum(value, -20.)
    q = 1/left**2
    tail = -.5*(left**2+LOG2PI)-pt.log(-left)+pt.log1p(q*(-1+q*(3+q*(-15+q*(105-945*q)))))
    return pt.where(value < -20, tail, pt.log(.5*pt.erfc(-pt.maximum(value, -20.)/np.sqrt(2))))


def build_model(frame, kind="wrf", errors="archive", order=12, group_radius=False):
    """PyMC graph for the same marginal likelihood and population priors."""
    import pymc as pm
    import pytensor.tensor as pt

    radius_order = radius_degree(kind, order)
    groups = [(frame, radius_order)]
    if group_radius and kind == "wrf":
        radius, lo, hi = _errors(frame, RADIUS_FIELDS, errors)
        broad = (np.maximum(lo, hi)/radius > .10) | (radius < 1.)
        groups = [(frame.loc[~broad], 8), (frame.loc[broad], radius_order)]

    with pm.Model() as model:
        if kind == "wrf":
            p = dict(alpha=pm.Uniform("alpha", -3, 3), beta=pm.Normal("beta", 1, 1),
                     scatter=pm.Deterministic("scatter", 10**(.5*pm.Uniform("log10_variance", -4, 2))))
        else:
            p = dict(alpha=pm.Normal("alpha", np.log(5), 1), beta=pm.Normal("beta", 1.5, 1.25),
                     scatter=pm.HalfNormal("scatter", .75))
            if kind == "robust":
                p["tail_fraction"] = pm.Beta("tail_fraction", 1, 9)
            if kind == "curved":
                p.update(curvature=pm.Normal("curvature", 0, 1), scatter_slope=pm.Normal("scatter_slope", 0, .8))
        contributions = []
        for subset, degree in groups:
            if subset.empty:
                continue
            x, logw, y, lo, hi = map(pt.as_tensor_variable, prepared(subset, errors, degree))
            terms = logw+mass_logpdf(kind, y, lo, hi, x, p, order, pt, lambda x: _tensor_logcdf(x, pt))
            peak = terms.max(axis=-1, keepdims=True)
            contributions.append((peak[:, 0]+pt.log(pt.exp(terms-peak).sum(axis=-1))).sum())
        pm.Potential("observations", pt.stack(contributions).sum())
    return model


def _numpyro_model(data, kind, order):
    if kind == "wrf":
        p = dict(alpha=numpyro.sample("alpha", dist.Uniform(-3, 3)),
                 beta=numpyro.sample("beta", dist.Normal(1, 1)),
                 scatter=numpyro.deterministic("scatter", 10**(.5*numpyro.sample("log10_variance", dist.Uniform(-4, 2)))))
    else:
        p = dict(alpha=numpyro.sample("alpha", dist.Normal(np.log(5), 1)),
                 beta=numpyro.sample("beta", dist.Normal(1.5, 1.25)),
                 scatter=numpyro.sample("scatter", dist.HalfNormal(.75)))
        if kind == "robust":
            p["tail_fraction"] = numpyro.sample("tail_fraction", dist.Beta(1, 9))
        if kind == "curved":
            p["curvature"] = numpyro.sample("curvature", dist.Normal(0, 1))
            p["scatter_slope"] = numpyro.sample("scatter_slope", dist.Normal(0, .8))
    numpyro.factor("observations", _pointwise(data, p, kind, order).sum())


@lru_cache(maxsize=6)
def _sampler(kind, order, draws, tune, chains, target, progress):
    def model(data):
        return _numpyro_model(data, kind, order)

    start = dict(alpha=.7 if kind=="wrf" else np.log(5), beta=1.6, scatter=.4,
                 log10_variance=.5, tail_fraction=.08, curvature=-.4, scatter_slope=.3)
    kernel = NUTS(model, init_strategy=init_to_value(values=start), dense_mass=True, target_accept_prob=target)
    return MCMC(kernel, num_warmup=tune, num_samples=draws, num_chains=chains,
                chain_method="sequential", jit_model_args=True, progress_bar=progress)


def fit(frame, kind, draws=500, tune=400, chains=4, seed=53830, errors="archive", order=12,
        progress=False, target_accept=.92):
    sampler = _sampler(kind, order, draws, tune, chains, target_accept, progress)
    data = tuple(map(jnp.asarray, prepared(frame, errors, radius_degree(kind, order))))
    sampler.run(jax.random.PRNGKey(seed), data,
                extra_fields=("diverging", "energy", "num_steps", "accept_prob"))
    fields = sampler.get_extra_fields(group_by_chain=True)
    return az.from_dict(posterior={k: np.asarray(v) for k, v in sampler.get_samples(group_by_chain=True).items()},
                        sample_stats={"diverging": np.asarray(fields["diverging"]), "energy": np.asarray(fields["energy"]),
                                      "tree_depth": np.floor(np.log2(fields["num_steps"])).astype(int)+1,
                                      "acceptance_rate": np.asarray(fields["accept_prob"])})


def latent_mass(rng, kind, log_radius, p):
    if kind == "wrf":
        mu = np.exp(p["alpha"]+p["beta"]*(log_radius+np.log(2)))
        sd = p["scatter"]
        return truncnorm.rvs(-mu/sd, (pure_iron(2*np.exp(log_radius))-mu)/sd,
                             loc=mu, scale=sd, random_state=rng)
    mu = p["alpha"]+p["beta"]*log_radius
    sd = p["scatter"]
    shape = np.broadcast_shapes(np.shape(mu), np.shape(sd))
    if kind == "curved":
        mu += p["curvature"]*log_radius**2
        sd = sd*np.exp(p["scatter_slope"]*log_radius)
    if kind == "robust":
        sd = sd*np.where(rng.random(shape)<p["tail_fraction"], TAIL_SCALE, 1)
    return np.exp(mu+sd*rng.standard_normal(shape))


@lru_cache(maxsize=18)
def _score_batch(kind, order):
    f = lambda data, p: _pointwise(data, p, kind, order)
    return jax.jit(jax.vmap(f, in_axes=(None, 0)))


def posterior_arrays(idata, kind):
    names = ("alpha", "beta", "scatter")+{
        "wrf": (), "normal": (), "robust": ("tail_fraction",), "curved": ("curvature", "scatter_slope")}[kind]
    return {k: np.asarray(idata.posterior[k]).ravel() for k in names}


def predict(frame, kind, idata, errors="archive", order=20, rng=None, n_predictive=2000):
    p = posterior_arrays(idata, kind)
    count = len(p["alpha"])
    data = tuple(map(jnp.asarray, prepared(frame, errors, radius_degree(kind, order, scoring=True))))
    batch_size = 8
    total = np.full(len(frame), -np.inf)
    for i in range(0, count, batch_size):
        index = np.minimum(np.arange(i, i+batch_size), count-1)
        logp = np.asarray(_score_batch(kind, order)(data, {k: v[index] for k, v in p.items()}))
        total = np.logaddexp(total, logsumexp(logp[:min(batch_size, count-i)], axis=0))
    result = {"score_mass": total-np.log(count)}
    if n_predictive:
        rng = np.random.default_rng() if rng is None else rng
        index = rng.integers(count, size=(n_predictive, len(frame)))
        r = radius_given_report(rng, frame, errors, index.shape)
        generated = latent_mass(rng, kind, np.log(r/2), {key: value[index] for key, value in p.items()})
        observed, lo, hi = _errors(frame, MASS_FIELDS, errors)
        generated += split_noise(rng, lo, hi, generated.shape)
        result["lo"], result["med"], result["hi"] = np.quantile(generated, [.05, .5, .95], axis=0)
        result["pit"] = ((generated<=observed).sum(axis=0)+.5)/(n_predictive+1)
    return result
