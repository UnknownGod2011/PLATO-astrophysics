"""Independent numerical checks of the marginal mass–radius likelihood."""

import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr

from scripts.model import (TAIL_SCALE, _fit_likelihood, _grouped_inputs, _inputs, _log_likelihood,
                           _measurement_convolution, read_data)


def normal_density(value, center, width):
    return math.exp(-0.5 * ((value - center) / width)**2) / (math.sqrt(2 * math.pi) * width)


def measurement_density(reported, latent, lower, upper):
    width = lower if latent < reported else upper
    return math.sqrt(2 / math.pi) / (lower + upper) * math.exp(-0.5 * ((latent - reported) / width)**2)


def integrate_halves(fun, split):
    left = quad(fun, -np.inf, split, epsabs=1e-11, epsrel=1e-10)[0]
    right = quad(fun, split, np.inf, epsabs=1e-11, epsrel=1e-10)[0]
    return left + right


def mass_density_quad(reported, center, scatter, lower, upper):
    return integrate_halves(
        lambda latent: normal_density(latent, center, scatter)
        * measurement_density(reported, latent, lower, upper),
        reported,
    )


def mass_density(residual, scatter, lower, upper):
    return np.exp(_measurement_convolution(residual, scatter, lower, upper, log_ndtr, np.log, np.logaddexp))


def radius_acceptance_quad(cut_log, center, scatter, lower, upper):
    def integrand(latent):
        residual = latent - cut_log
        if residual >= 0:
            accepted = 2 * upper / (lower + upper) * ndtr(-residual / upper)
        else:
            accepted = 1 - 2 * lower / (lower + upper) * ndtr(residual / lower)
        return normal_density(latent, center, scatter) * accepted

    return integrate_halves(integrand, cut_log)


class MeasurementConvolutionTests(unittest.TestCase):
    def test_asymmetric_likelihood_matches_direct_integrals(self):
        for scatter, lower, upper in [(0.33, 0.09, 0.58), (0.15, 0.61, 0.07)]:
            for residual in [-1.1, -0.31, 0.0, 0.47, 1.0]:
                with self.subTest(scatter=scatter, lower=lower, upper=upper, residual=residual):
                    expected = mass_density_quad(residual, 0, scatter, lower, upper)
                    actual = mass_density(residual, scatter, lower, upper)
                    self.assertAlmostEqual(actual, expected, places=10)

    def test_equal_widths_reduce_to_gaussian_variance_sum(self):
        residuals = np.array([-2.0, -0.52, 0.0, 0.52, 2.0])
        scatter, error = 0.31, 0.48
        expected = [normal_density(r, 0, math.hypot(scatter, error)) for r in residuals]
        np.testing.assert_allclose(mass_density(residuals, scatter, error, error), expected, rtol=1e-13, atol=0)

    def test_asymmetric_normalization_and_moments(self):
        scatter, lower, upper = 0.27, 0.14, 0.63
        mean = math.sqrt(2 / math.pi) * (lower - upper)
        variance = scatter**2 + lower**2 - lower * upper + upper**2 - mean**2
        norm, first, centered_second = [
            integrate_halves(lambda r: stat(r) * mass_density(r, scatter, lower, upper), 0)
            for stat in (lambda r: 1, lambda r: r, lambda r: (r - mean)**2)
        ]
        self.assertAlmostEqual(norm, 1, places=9)
        self.assertAlmostEqual(first, mean, places=9)
        self.assertAlmostEqual(centered_second, variance, places=9)


class MarginalLikelihoodTests(unittest.TestCase):
    def test_fitting_graph_matches_high_order_log_space_reference(self):
        root = Path(__file__).resolve().parents[1]
        frame = read_data(root / "data/clean/ps-default.csv", 4)
        params = pt.dvector("population_parameters")
        graph = pt.stack([_fit_likelihood(inputs, 4, *(params[i] for i in range(6)))
                          for _, inputs in _grouped_inputs(frame, 32)]).sum()
        evaluate = pytensor.function([params], graph, mode="FAST_COMPILE")
        for setting in ([1.7, 1.9, .38, .19, .46, .05], [1.61, 2.2, .20, .05, .35, .20]):
            expected = _log_likelihood(_inputs(frame, 64), 4, *setting)[0].sum()
            self.assertAlmostEqual(evaluate(setting), expected, places=5)

    def test_marginals_and_measured_radius_cut_match_independent_integrals(self):
        frame = pd.DataFrame({
            "x": [0.58, -0.22], "y": [2.14, 0.89],
            "sx_lo": [0.08, 0.13], "sx_hi": [0.17, 0.03],
            "sy_lo": [0.33, 0.27], "sy_hi": [0.13, 0.39],
        })
        alpha, beta, scatter = 1.4, 1.8, 0.30
        radius_mu, radius_sd = 0.13, 0.36
        cut = 4

        for tail_fraction, shape in [(None, None), (0.11, None), (None, (-0.75, 0.5))]:
            joint, radius = np.exp(_log_likelihood(
                _inputs(frame, 32), cut, alpha, beta, scatter, radius_mu, radius_sd, tail_fraction, shape,
            ))
            for index, row in enumerate(frame.itertuples(index=False)):
                with self.subTest(tail_fraction=tail_fraction, shape=shape, row=index):
                    def radius_integrand(latent):
                        return normal_density(latent, radius_mu, radius_sd) * measurement_density(
                            row.x, latent, row.sx_lo, row.sx_hi,
                        )

                    def joint_integrand(latent):
                        center = alpha + beta * latent
                        width = scatter
                        if shape is not None:
                            center += shape[0] * latent**2
                            width *= math.exp(shape[1] * latent)
                        mass = mass_density_quad(row.y, center, width, row.sy_lo, row.sy_hi)
                        if tail_fraction is not None:
                            tail = mass_density_quad(row.y, center, width * TAIL_SCALE, row.sy_lo, row.sy_hi)
                            mass = (1 - tail_fraction) * mass + tail_fraction * tail
                        return radius_integrand(latent) * mass

                    selection = radius_acceptance_quad(math.log(cut / 2), radius_mu, radius_sd, row.sx_lo, row.sx_hi)
                    self.assertLess(selection, 0.99)
                    self.assertAlmostEqual(radius[index], integrate_halves(radius_integrand, row.x) / selection, places=9)
                    self.assertAlmostEqual(joint[index], integrate_halves(joint_integrand, row.x) / selection, places=9)

    def test_radius_quadrature_converges_for_catalogue_error_widths(self):
        path = Path(__file__).resolve().parents[1] / "data" / "clean" / "ps-default.csv"
        frame = read_data(path, 4)
        settings = [
            (math.log(6), 2.7, 0.35, 0.08, 0.45, None),
            (math.log(5), 2.2, 0.20, 0.05, 0.35, 0.20),
        ]
        for params in settings:
            with self.subTest(params=params):
                expected = _log_likelihood(_inputs(frame, 64), 4, *params)
                for order, tolerance in [(32, 4e-4), (48, 2e-7)]:
                    actual = _log_likelihood(_inputs(frame, order), 4, *params)
                    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


if __name__ == "__main__":
    unittest.main()
