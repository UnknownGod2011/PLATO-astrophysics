"""Summarize prior draws for the Wolfgang population and signed mass reports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

from benchmark_model import build_model, latent_mass, pure_iron, radius_given_report, split_noise
from fit_wolfgang import INPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark-wrf/prior-quantiles.csv"))
    parser.add_argument("--seed", type=int, default=5383032)
    parser.add_argument("--draws", type=int, default=4096)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    frame = pd.read_csv(INPUT).query("radius<=4").reset_index(drop=True)
    with build_model(frame.iloc[:1]) as model:
        draws = pm.draw([model[name] for name in ("alpha", "beta", "scatter")],
                        draws=args.draws, random_seed=args.seed)
    parameters = dict(zip(("alpha", "beta", "scatter"), draws))
    rows = []
    for reference_radius in (1., 2., 3., 4.):
        index = np.abs(frame.radius-reference_radius).nsmallest(50).index
        sample = frame.loc[rng.choice(index, size=args.draws)].reset_index(drop=True)
        exact = latent_mass(rng, "wrf", np.log(reference_radius/2), parameters)
        radius = radius_given_report(rng, sample)
        measured = latent_mass(rng, "wrf", np.log(radius/2), parameters)
        measured += split_noise(rng, sample.mass_err_minus.to_numpy(),
                                sample.mass_err_plus.to_numpy(), measured.shape)
        for quantity, values in (("latent", exact), ("mass_report", measured)):
            p05, p50, p95 = np.quantile(values, [.05, .5, .95])
            rows.append(dict(radius=reference_radius, quantity=quantity, p05=p05, p50=p50, p95=p95,
                             negative=np.mean(values<0), pure_iron=pure_iron(reference_radius),
                             draws=args.draws, seed=args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
