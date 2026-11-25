"""Independent numerical checks of the original-unit mass likelihood."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.stats import truncnorm

from scripts.benchmark_model import mass_logpdf, pure_iron


def fortney_cap(radius):
    a, b, c = 0.0975, 0.4938, 0.7932
    return 10 ** ((-b + math.sqrt(b * b - 4 * a * (c - radius))) / (2 * a))


def observed_mass_reference(reported, lower, upper, radius, parameters, capped=True):
    """Integrate the reporting density over equal-probability latent-mass intervals."""
    location = math.exp(parameters["alpha"]) * radius ** parameters["beta"]
    scatter = parameters["scatter"]
    cap = fortney_cap(radius) if capped else math.inf
    latent = truncnorm(-location / scatter, (cap - location) / scatter, loc=location, scale=scatter)

    def report_logpdf(true_mass):
        width = lower if true_mass < reported else upper
        return -0.5 * ((reported - true_mass) / width) ** 2 + 0.5 * math.log(2 / math.pi) - math.log(lower + upper)

    peak = report_logpdf(np.clip(reported, 0, cap))
    cusp = latent.cdf(reported)
    points = [cusp] if 0 < cusp < 1 else None
    integral, _ = quad(lambda u: math.exp(report_logpdf(latent.ppf(u)) - peak), 0, 1,
                       points=points, epsabs=3e-12, epsrel=3e-10, limit=200)
    return peak + math.log(integral)


def observed_mass_logpdf(reports, lower, upper, radius, parameters):
    reports = np.asarray(reports, dtype=float)
    return np.asarray(mass_logpdf("wrf", reports, lower, upper, math.log(radius / 2), parameters, order=16))


class WolfgangLikelihoodTests(unittest.TestCase):
    def test_cap_uses_base_ten_increasing_branch(self):
        # Exact forward polynomial values at log10(mass) = -2, 0, and 2.
        np.testing.assert_allclose(
            pure_iron(np.array([0.1956, 0.7932, 2.1708])), [0.01, 1.0, 100.0], rtol=1e-12, atol=0,
        )
        low = np.asarray(pure_iron(np.array([0.17, 0.18])))
        self.assertTrue(np.all((low > 0) & (low < 0.01)))
        self.assertGreater(low[1], low[0])

    def test_convolution_matches_independent_capped_integrals(self):
        parameters = {"alpha": math.log(4), "beta": 1.3, "scatter": 1.1}
        radius = 1.02
        cap = fortney_cap(radius)
        measures = [-0.8, 0.0, 0.5, cap, 5.0]
        for lower, upper in [(0.55, 1.10), (1.10, 0.55), (0.8, 0.8)]:
            with self.subTest(lower=lower, upper=upper):
                expected = [observed_mass_reference(m, lower, upper, radius, parameters) for m in measures]
                actual = observed_mass_logpdf(measures, lower, upper, radius, parameters)
                np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)

    def test_inactive_cap_matches_positive_only_distribution(self):
        parameters = {"alpha": math.log(0.4), "beta": 1.3, "scatter": 2.0}
        radius = 4.0
        measures = [-1.4, 0.0, 0.8, 3.7, 8.0]
        expected = [observed_mass_reference(m, 0.6, 0.9, radius, parameters, capped=False) for m in measures]
        actual = observed_mass_logpdf(measures, 0.6, 0.9, radius, parameters)
        np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)

    def test_normalization_over_signed_measurements(self):
        parameters = {"alpha": math.log(3), "beta": 1.4, "scatter": 1.2}
        radius, lower, upper = 0.87, 0.4, 0.9
        cap = fortney_cap(radius)
        nodes, weights = roots_legendre(128)
        integral = 0.0
        for left, right in [(-12 * upper, 0), (0, cap), (cap, cap + 12 * lower)]:
            values = (left + right) / 2 + (right - left) / 2 * nodes
            density = np.exp(observed_mass_logpdf(values, lower, upper, radius, parameters))
            integral += (right - left) / 2 * (density @ weights)
        self.assertAlmostEqual(integral, 1, places=8)

    def test_signed_and_upper_tail_logs_remain_finite(self):
        parameters = {"alpha": math.log(30), "beta": 0.7, "scatter": 0.08}
        radius, lower, upper = 0.35, 0.55, 0.41
        measures = [-20, 0, 20]
        expected = [observed_mass_reference(m, lower, upper, radius, parameters) for m in measures]
        actual = observed_mass_logpdf(measures, lower, upper, radius, parameters)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0)

    def test_density_is_continuous_at_reporting_breaks(self):
        parameters = {"alpha": math.log(3), "beta": 1.4, "scatter": 1.2}
        radius = 0.93
        for point in [0, fortney_cap(radius)]:
            with self.subTest(point=point):
                values = observed_mass_logpdf(point + np.array([-1e-7, 0, 1e-7]), 0.3, 0.85, radius, parameters)
                np.testing.assert_allclose(values, values[1], atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
