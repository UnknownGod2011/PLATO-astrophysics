# Hierarchical Bayesian mass–radius modelling of small exoplanets

An exploratory PyMC study motivated by a modelling exercise Professor Ryan Cloutier suggested in connection with a Mitacs GRI project 53830 application. It asks how true planet mass varies with true radius among characterised small exoplanets, accounting for the unequal and often asymmetric measurement errors on both axes.

The primary sample uses one published-confirmed default solution per planet from the NASA Exoplanet Archive Planetary Systems table, with reported radius at most four Earth radii. The initial comparison uses a power-law median with Gaussian or heavier-tailed log-mass scatter. A predictive discrepancy motivated a third model with a curved median and radius-dependent scatter. All three integrate over latent mass and radius. The result describes the characterised archive sample under the adopted selection and likelihood assumptions. Inferring occurrence rates requires discovery and follow-up completeness information. [NASA Planetary Systems](https://doi.org/10.26133/NEA12)

Across 503 planets around 333 hosts, the median precision proxy is 24.6 for radius and 5.2 for mass. The curved model improves the aggregate held-out score and reproduces the median and spread of reported masses in the 3–4 Earth-radius bin. At two Earth radii it estimates a median of **6.39 Earth masses**, with a central 90% prediction interval of **3.43–11.88 Earth masses** for a new true mass. It still misses structure at the smallest radii and in the marginal radius distribution. [Research summary](docs/results.md)

![Three fitted mass–radius relations with their uncertainty bands and asymmetric measurements](figures/mass-radius-relation.png)

## Reading guide

| Question | Where to look |
|---|---|
| How does the approach relate to Bowler et al. and earlier mass–radius studies? | [Scientific question and literature review](docs/literature.md) |
| Which archive rows entered the model, and how precise are their measurements? | [Data audit](docs/data-audit.md), [machine-readable audit](data/clean/audit.json), and [snapshot manifest](data/raw/manifest.json) |
| What assumptions and likelihood are used? | [Model design](docs/models.md) and [PyMC implementation](scripts/model.py) |
| How are predictions, recovery and numerical accuracy checked? | [Validation methods](docs/validation.md) and [likelihood tests](tests/test_model.py) |
| What does the fitted relation reveal and where does it fall short? | [Results and discussion](docs/results.md) |

## Follow-up benchmark

The [low-SNR benchmark](docs/benchmark.md) adds the Wolfgang, Rogers & Ford additive-scatter law, an original-unit observation model shared across the four families, and repeated recovery and nested host validation. Benchmark inputs, run manifests, and outputs use separate paths. The original fit and validation files remain available at the paths below.

## Reproduce from the frozen snapshot

Run commands from the repository root with Python 3.12. On Windows PowerShell, create and activate the virtual environment with the first two commands. On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTENSOR_FLAGS = 'cxx='
$env:JAX_PLATFORMS = 'cpu'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:XLA_FLAGS = '--xla_cpu_multi_thread_eigen=false'
```

Rebuild the clean tables and data figure from the archived TAP responses and run the numerical likelihood tests. Data preparation uses the frozen responses in [`data/raw`](data/raw) by default.

```text
python scripts/data.py --figures figures
python -m unittest discover -s tests -v
```

The recorded fits use the NumPyro NUTS backend through PyMC. The PowerShell variables above select CPU execution and constrain numerical-library threading. Use the same variables with `export` on macOS or Linux if needed. The primary fits and validation checks use the following settings.

```text
python scripts/fit.py normal robust curved --draws 800 --tune 450
python scripts/validate.py ppc --normal-trace results/fits/normal/trace.nc --robust-trace results/fits/robust/trace.nc --curved-trace results/fits/curved/trace.nc
python scripts/validate.py cv --folds 3 --draws 150 --tune 180 --chains 3
python scripts/validate.py cv --kinds curved --folds 3 --draws 150 --tune 180 --chains 3 --output results/refinement --figures figures/refinement --compare-to results/cv_planets.csv
python scripts/validate.py recovery --replicates 6 --size 160 --draws 150 --tune 150 --chains 2
python scripts/validate.py recovery --kinds curved --replicates 6 --size 160 --draws 150 --tune 150 --chains 2 --output results/refinement
python scripts/fit.py radius-3 radius-5 deprojected expanded-ps composite asymmetric-delta --draws 160 --tune 200 --chains 3
python scripts/fit.py curved-radius-3 curved-radius-5 curved-no-nominal curved-delta curved-wide curved-expanded --draws 160 --tune 200 --chains 3
python scripts/fit.py include-brown-dwarf symmetric-delta --draws 160 --tune 200 --chains 3
python scripts/report.py
```

Full reproduction includes repeated NUTS fits and can take tens of minutes on a laptop. Run them serially when memory is limited. Fits, sampler diagnostics, and evaluation tables are written to `results/`. Figures are written to `figures/` as PNG and PDF. The fitting and validation commands use fixed seeds by default.

## Retrieve a fresh snapshot

Set `--download-to` to fetch current TAP responses into a new directory, then pass that directory to the audit. The frozen files remain available for reproducing the original fits. The [ADQL queries](data/queries) and [snapshot manifest](data/raw/manifest.json) record the source, retrieval times and hashes. [NASA TAP documentation](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html)

```text
python scripts/data.py --download-to scratch/refresh/raw
python scripts/data.py --snapshot scratch/refresh/raw --audit-to scratch/refresh/clean
```
