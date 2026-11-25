"""Independent checks of the common linear reporting kernels and radius rule."""

import unittest
from functools import partial

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

from scripts.benchmark_model import RMIN, RMAX, mass_logpdf, radius_rule


def reference(observed, lo, hi, x, a, b, sigma, curvature=0, slope=0):
    mu = a+b*x+curvature*x*x
    sd = sigma*np.exp(slope*x)
    split = (np.log(observed)-mu)/sd if observed>0 else -12
    cuts = sorted([-12., 12., np.clip(split, -12, 12)])

    def f(z):
        residual = observed-np.exp(mu+sd*z)
        width = lo if residual>=0 else hi
        return norm.pdf(z)*np.sqrt(2/np.pi)/(lo+hi)*np.exp(-.5*(residual/width)**2)

    return sum(quad(f, left, right, epsabs=1e-13)[0] for left, right in zip(cuts[:-1], cuts[1:]))


class BenchmarkLogTests(unittest.TestCase):
    def test_independent_split_convolutions(self):
        p = {"alpha": 1.7, "beta": 1.6, "scatter": .32}
        cases = [(-2., 2., 3., -.6), (0., .6, 1., -.4), (3., .7, 2., .2),
                 (7., .08, .15, .25), (1., .02, .012, -.65), (22., 3., 8., .62)]
        for y, lo, hi, x in cases:
            for kind in ("normal", "robust", "curved"):
                with self.subTest(kind=kind, observation=y):
                    pars = p.copy()
                    conv = partial(reference, y, lo, hi, x, p["alpha"], p["beta"])
                    if kind=="curved":
                        pars.update(curvature=-.9, scatter_slope=.65)
                        expected = conv(p["scatter"], -.9, .65)
                    elif kind=="robust":
                        pars["tail_fraction"] = .10
                        expected = .9*conv(p["scatter"])+.1*conv(4*p["scatter"])
                    else:
                        expected = conv(p["scatter"])
                    estimate = mass_logpdf(kind, y, lo, hi, x, pars, order=24, xp=np)
                    np.testing.assert_allclose(np.exp(estimate), expected, rtol=2e-6, atol=1e-12)

    def test_conditional_radius_rule_moments(self):
        frame = pd.DataFrame({"radius": [.65, 2.1, 3.95], "radius_err_minus": [.1, .02, .4],
                              "radius_err_plus": [.2, .15, 2.]})
        x, logw = radius_rule(frame, "archive", 8)
        for idx, row in enumerate(frame.itertuples()):
            def integral(power):
                return sum(quad(lambda r: r**power*np.exp(-.5*((r-row.radius)/e)**2), a, b)[0]
                           for e, a, b in [(row.radius_err_minus, RMIN, row.radius),
                                           (row.radius_err_plus, row.radius, RMAX)])
            for power in (0, 1, 2, 4):
                actual = np.sum(np.exp(logw[idx])*(2*np.exp(x[idx]))**power)
                self.assertAlmostEqual(actual, integral(power)/integral(0), places=9)


if __name__ == "__main__":
    unittest.main()
