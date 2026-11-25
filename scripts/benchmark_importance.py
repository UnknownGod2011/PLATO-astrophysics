"""Importance-sampled posteriors for replicated low-signal benchmark fits."""

from functools import lru_cache
from time import perf_counter

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
from jax.nn import log_sigmoid, sigmoid
from jax.scipy.special import log_ndtr
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import gammaln, logit, logsumexp

if __package__:
    from .benchmark_model import KINDS, _pointwise, prepared, radius_degree
else:
    from benchmark_model import KINDS, _pointwise, prepared, radius_degree


LOG2PI = np.log(2 * np.pi)
DEGREES_OF_FREEDOM = 7
BATCH = 8


def _normal_logpdf(x, mean, width):
    return -.5 * (((x - mean) / width) ** 2 + LOG2PI) - np.log(width)


def _transform(z, kind, normal_tail=False):
    """Map unconstrained coordinates to the benchmark's parameters and log prior."""
    alpha, beta, scatter = (z[..., i] for i in range(3))
    if kind == "wrf":
        log10_variance = -4 + 6 * sigmoid(scatter)
        parameters = {"alpha": -3 + 6 * sigmoid(alpha), "beta": beta,
                      "scatter": 10 ** (.5 * log10_variance), "log10_variance": log10_variance}
        log_prior = (_normal_logpdf(beta, 1, 1) + log_sigmoid(alpha) + log_sigmoid(-alpha)
                     + log_sigmoid(scatter) + log_sigmoid(-scatter))
        return parameters, log_prior

    sd = jnp.exp(scatter)
    parameters = {"alpha": alpha, "beta": beta, "scatter": sd}
    log_prior = (_normal_logpdf(alpha, np.log(5), 1) + _normal_logpdf(beta, 1.5, 1.25)
                 + _normal_logpdf(sd, 0, .75) + np.log(2) + scatter)
    if kind == "robust":
        tail = z[..., 3]
        if normal_tail:
            parameters["tail_fraction"] = -jnp.expm1(log_ndtr(-tail)/9)
            log_prior += _normal_logpdf(tail, 0, 1)
        else:
            parameters["tail_fraction"] = sigmoid(tail)
            log_prior += np.log(9) + log_sigmoid(tail) + 9 * log_sigmoid(-tail)
    if kind == "curved":
        curvature, scatter_slope = z[..., 3], z[..., 4]
        parameters.update(curvature=curvature, scatter_slope=scatter_slope)
        log_prior += _normal_logpdf(curvature, 0, 1) + _normal_logpdf(scatter_slope, 0, .8)
    return parameters, log_prior


def _log_target(z, data, kind, order, normal_tail=False):
    parameters, log_prior = _transform(z, kind, normal_tail)
    return _pointwise(data, parameters, kind, order).sum() + log_prior


@lru_cache(maxsize=12)
def _compiled(kind, order, normal_tail=False):
    def target(z, data):
        return _log_target(z, data, kind, order, normal_tail)

    return jax.jit(jax.value_and_grad(target)), jax.jit(jax.vmap(target, in_axes=(0, None)))


def _start(kind, normal_tail=False):
    if kind == "wrf":
        return np.array([logit((np.log(2.5) + 3) / 6), 1.6, logit((2 * np.log10(2) + 4) / 6)])
    shared = (np.log(5), 1.5, np.log(.4))
    extra = {"normal": (), "robust": (.3 if normal_tail else logit(.1),), "curved": (-.4, .3)}[kind]
    return np.asarray(shared + extra)


def _laplace(value_gradient, data, kind, fixed_tail=None, normal_tail=False):
    def objective(z):
        value, gradient = value_gradient(z, data)
        return -float(value), -np.asarray(gradient)

    start = _start(kind, normal_tail)
    if fixed_tail is None:
        result = minimize(objective, start, jac=True, method="BFGS",
                          options={"maxiter": 100, "gtol": 1e-5})
        mode = result.x
    else:
        def restricted(z):
            value, gradient = objective(np.r_[z, fixed_tail])
            return value, gradient[:-1]

        result = minimize(restricted, start[:-1], jac=True, method="BFGS",
                          options={"maxiter": 70, "gtol": 1e-5})
        mode = np.r_[result.x, fixed_tail]
    value, gradient = objective(mode)
    if not (np.isfinite(value) and np.isfinite(gradient).all()):
        raise FloatingPointError("Importance proposal optimisation returned a nonfinite posterior or gradient")
    # Finite differences of JIT gradients avoid compiling a separate Hessian graph.
    width = 4e-4 * (1 + np.abs(mode))
    steps = np.diag(width)
    hessian = np.column_stack([(objective(mode + step)[1] - objective(mode - step)[1]) / (2 * delta)
                               for step, delta in zip(steps, width)])
    eigenvalues, eigenvectors = np.linalg.eigh((hessian + hessian.T) / 2)
    floor = max(1e-3, 1e-6 * eigenvalues.max())
    precision = np.maximum(eigenvalues, floor)
    cholesky = np.linalg.cholesky((eigenvectors / precision) @ eigenvectors.T)
    diagnostics = {"optimizer_success": bool(result.success), "optimizer_iterations": int(result.nit),
                   "optimizer_evaluations": int(result.nfev), "optimizer_status": int(result.status),
                   "map_gradient_max": float(np.abs(gradient).max()), "map_log_target": -value,
                   "clipped_hessian_eigenvalues": int((eigenvalues < floor).sum()),
                   "hessian_condition": float(precision.max() / precision.min())}
    return mode, cholesky, diagnostics


def _propose(rng, locations, roots, n, proportions):
    dimension = locations.shape[1]
    df = DEGREES_OF_FREEDOM
    component = rng.choice(len(proportions), n, p=proportions)
    standardized = rng.standard_normal((n, dimension))*np.sqrt(df/rng.chisquare(df, n))[:, None]
    draws = locations[component]+np.einsum("nij,nj->ni", roots[component], standardized)
    constant = gammaln((df+dimension)/2)-gammaln(df/2)-dimension/2*np.log(df*np.pi)
    terms = []
    for center, root, weight in zip(locations, roots, proportions):
        whitened = solve_triangular(root, (draws-center).T, lower=True)
        distance = np.sum(whitened**2, axis=0)
        terms.append(np.log(weight)-np.log(np.diag(root)).sum()
                     -(df+dimension)/2*np.log1p(distance/df))
    return draws, constant+logsumexp(terms, axis=0)


def _adaptive_components(mode, cholesky, previous, weights, attempt):
    means = np.array([mode, mode])
    roots = np.array([cholesky, np.sqrt(4.)*cholesky])
    fractions = [.82, .18]
    if previous is not None:
        mean = weights @ previous
        centered = previous-mean
        cov = (centered.T*weights) @ centered
        root = np.linalg.cholesky(cov+.12*cholesky@cholesky.T)
        means = np.vstack((means, mean))
        roots = np.vstack((roots, [np.sqrt(1+.2*attempt)*root]))
        fractions = [.35, .15, .50]
    return means, roots, fractions


def _robust_components(value_gradient, data, means, roots, proportions, mode, root):
    # A narrow mode near zero tail fraction can hide a second, lower-scatter region.
    values = (mode[-1] - 1.6*root[-1,-1], mode[-1] + 1.6*root[-1,-1])
    locations, cholesky = [], []
    for value in values:
        location, candidate, _ = _laplace(value_gradient, data, "robust", fixed_tail=value)
        covariance = candidate @ candidate.T
        if np.diag(covariance).max() > 2*np.diag(root @ root.T).max():
            candidate = root
        locations.append(location)
        cholesky.append(candidate)
    return np.vstack((means, locations)), np.vstack((roots, cholesky)), [.65*v for v in proportions]+[.175,.175]


def _evaluate(batch_target, draws, data):
    count = len(draws)
    padded = np.pad(draws, ((0, (-count) % BATCH), (0, 0)), mode="edge")
    scores = [np.asarray(batch_target(batch, data)) for batch in padded.reshape(-1, BATCH, draws.shape[1])]
    return np.concatenate(scores)[:count]


def fit_importance(frame, kind, errors="archive", order=12, seed=53830, draws=512, proposals=512, robust_rescue=False, normal_tail=False):
    if kind not in KINDS or draws < 1 or proposals < 32:
        raise ValueError("Expected a benchmark family, positive draws and at least 32 importance proposals")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    data = tuple(map(jnp.asarray, prepared(frame, errors, radius_degree(kind, order))))
    value_gradient, batch_target = _compiled(kind, order, normal_tail)
    mode, cholesky, diagnostics = _laplace(value_gradient, data, kind, normal_tail=normal_tail)
    attempts = []
    candidate = weight = None
    counts = (proposals, 2*proposals, 4*proposals, 6*proposals) if kind=="robust" and robust_rescue else (proposals, 2*proposals, 4*proposals)
    for attempt, count in enumerate(counts):
        means, roots, fractions = _adaptive_components(mode, cholesky, candidate, weight, attempt)
        if kind=="robust" and attempt==3:
            means, roots, fractions = _robust_components(value_gradient, data, means, roots, fractions, mode, cholesky)
        candidate, log_proposal = _propose(rng, means, roots, count, fractions)
        log_weight = _evaluate(batch_target, candidate, data) - log_proposal
        log_weight = np.where(np.isfinite(log_weight), log_weight, -np.inf)
        if not np.isfinite(log_weight).any():
            raise FloatingPointError("No finite importance weights")
        smoothed, k = az.psislw(log_weight)
        weight = np.exp(smoothed)
        ess = 1 / np.sum(weight**2)
        good_k = min(.7, 1 - 1 / np.log10(count))
        passed = bool(np.isfinite(k) and k <= good_k and ess >= min(100, count / 4)
                      and diagnostics["map_gradient_max"] <= .01)
        attempts.append({"proposals": count, "proposal_components": len(fractions), "pareto_k": float(k) if np.isfinite(k) else None,
                         "good_k": float(good_k), "importance_ess": float(ess),
                         "raw_importance_ess": float(np.exp(2 * logsumexp(log_weight) - logsumexp(2 * log_weight))),
                         "max_smoothed_weight": float(weight.max()), "importance_passed": passed})
        if passed:
            break

    cumulative = np.cumsum(weight)
    cumulative[-1] = 1
    indices = np.searchsorted(cumulative, (np.arange(draws) + rng.random(draws)) / draws, side="right")
    rng.shuffle(indices)
    parameters = _transform(jnp.asarray(candidate[indices]), kind, normal_tail)[0]
    idata = az.from_dict(posterior={key: np.asarray(values)[None, :] for key, values in parameters.items()})
    diagnostics.update(attempts[-1], attempts=attempts, elapsed_seconds=perf_counter() - start)
    return idata, diagnostics
