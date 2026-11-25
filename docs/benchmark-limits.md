# Can the catalogued mass limits enter a censoring likelihood?

The frozen Planetary Systems (`PS`) catalogue identifies published mass bounds, but its limit flag does not identify the observation that produced the bound. The confirmed-default sample with reported radius at most 4 Earth radii contains **109 `pl_masselim=+1` rows**. After the other mass-provenance and radius-quality checks, 102 remain. Two of those rows are point detections according to their original papers. The other 100 have no usable paired mass errors. The benchmark does not include an archive-wide censoring likelihood. [NASA PS column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_TD_columns.html) · [Frozen snapshot](../data/raw/manifest.json)

## Audit of the frozen inputs

This audit uses `pl_masse` and `pl_masselim`; it retains `pl_bmasse`, its flag and provenance for cross-checking. For this snapshot `+1` denotes an upper bound and `−1` a lower bound, verified against entries rendered as `<636` for the Orosz et al. 2012 solution for Kepler-47 b and `>954` for the Marcy et al. 2014 solution for Kepler-93 c. The PS flag cannot capture whether that bound reflects a nondetection, posterior percentile or dynamical prior. [Kepler-47 archive entry](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-47) · [Kepler-93 archive entry](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-93)

Across all 40,428 rows, including repeated planets, PS contains 386 upper and 12 lower direct-mass flags. Published-confirmed defaults contain 152 and 9 respectively. There are no flagged lower direct-mass bounds in the three small-planet radius selections below. A row passes metadata checks if it is a published-confirmed default, its radius is positive, unflagged and has both finite correctly signed errors, and the direct mass field is positive finite with best-mass provenance `Mass`. The field holds the archive's limit or estimate as stored. This filter does not assess whether a source observation is usable for a censoring likelihood.

| Reported upper radius cut ($R_\oplus$) | Upper flags among confirmed defaults | Upper flags passing metadata checks | Source confirms point detection | Remaining bound-like rows |
|---:|---:|---:|---:|---:|
| 3 | 96 | 91 | 0 | 91 |
| 4 | 109 | 102 | 2 | 100 |
| 5 | 113 | 105 | 2 | 103 |

The 102 rows at the main cut span 73 hosts and 48 references. Seven rows fail the metadata checks because their same-reference radius uncertainties are missing. The median numerical threshold among the 100 remaining bound-like rows is 8.05 Earth masses, covering values from 0.76 Earth masses to more than 2,000. That spread mixes different types of constraint and should not be interpreted as variation in instrument sensitivity. Of these 100 rows, 44 were assigned a source-method category in this audit and 56 await original-source review. Archive fields alone provide neither an object-specific detection rule nor its recovery probability in either group. [`ps-limit-audit.json`](../data/benchmark/ps-limit-audit.json)

## What the primary sources report

| Data reported by the source | Examples in the frozen snapshot | Consequence for the likelihood |
|---|---|---|
| Posterior upper quantile | Bonomo et al. report the 68.27th percentile for RV parameters consistent with zero (17 flagged rows at the main cut). Marcy et al. use the 95th MCMC percentile (six). Hori et al. report 2σ upper posterior boundaries (four), and Fukui et al. give photodynamical 95% bounds (three). [Bonomo, §3.2 and Table 10](https://arxiv.org/html/2304.05773) · [Marcy, Table 2](https://doi.org/10.1088/0067-0049/210/2/20) · [Hori, §3.4.3 and Table 5](https://arxiv.org/html/2405.12637) · [Fukui, §3.5 and Table 7](https://arxiv.org/html/2107.05430) | A posterior percentile depends on the observed data and prior. By itself it gives neither a noise scale nor a threshold fixed for a future observation. |
| Other RV or TTV upper constraints | Borucki et al. combine information from RV and TTV fits for the five Kepler-62 planets. Polanski et al. report five other 3σ bounds in this group after identifying the HIP 9618 b flag discrepancy. [Borucki, Table 1 and Supplement Table S4](https://doi.org/10.1126/science.1234702) · [Polanski, §§III and V and Table 4](https://arxiv.org/html/2405.14786) | The single number loses the original fitting and reporting procedure. A stated confidence level alone cannot supply the sampling likelihood. |
| A bound under dynamical assumptions | Fabrycky et al. give dynamical stability caps for Kepler-31 d and Kepler-32 b/c. The six radius-error failures from Steffen et al. 2013 are nominal TTV masses plus their 1σ errors under a zero-free-eccentricity assumption. The paper gives distinct and much weaker stability caps for those planets. [Fabrycky, §4.1 and Table 3](https://arxiv.org/html/1201.5415) · [Steffen, §3.4 and Table 5](https://arxiv.org/html/1208.3499) | These constraints arise from orbital dynamics or a limiting modelling assumption. They cannot be pooled as a common mass nondetection event. |
| Recovery curve at a known orbital period | DiTomasso et al. report a radial-velocity nondetection for GJ 341 b and simulate 500 recoveries per injected mass. Recovery is 71.4% at 2.9 and 99.8% at 4.0 Earth masses. The archive stores the latter mass. [DiTomasso, §5.2 and Figure 7](https://ntrs.nasa.gov/api/citations/20250003492/downloads/DiTomasso.pdf) | This is a candidate for a source-specific nondetection likelihood $1-p_{\rm rec}(M)$. Recovering the grid and checking the effect of the adopted noise model and fixed orbital parameters would allow a dedicated analysis. |

The only two metadata-eligible flagged rows with both mass error bars are **HD 28109 d** and **HIP 9618 b**. Barone et al. report $5.8^{+0.9}_{-1.1}\,M_\oplus$ from a TTV dynamical fit for HD 28109 d (TOI-282 d), alongside an upper limit on its RV-only semi-amplitude. Polanski et al. report HIP 9618 b (TOI-1471.01) at $8.3\pm1.7\,M_\oplus$, while HIP 9618 c carries the upper bound. The audit preserves both frozen rows and records the disagreement. The matched benchmark uses the frozen 503 detections. Additional publication-based corrections would define a different sample. [Barone, Table 2 and §5](https://doi.org/10.1051/0004-6361/202556791) · [Polanski, Table 4](https://arxiv.org/html/2405.14786)

The opposite discrepancy also occurs. Kepler-47 b at the main radius cut and KOI-94 c at the 5-Earth-radius cut have `pl_masselim=0`, but their source measurements are consistent with zero and are reported as upper constraints. Their independently documented exclusions already apply to the frozen fit inputs. They remain in the audit as explicitly reviewed entries with flag zero, outside the counts of +1 flags. [Orosz et al. 2019](https://doi.org/10.3847/1538-3881/ab0ca0) · [Weiss et al. 2013](https://doi.org/10.1088/0004-637X/768/1/14) · [Original exclusion record](../data/exclusions.csv)

## When a censored likelihood is justified

Suppose a survey records a nondetection when a signed estimator $\widehat M_i$ falls below a known threshold $c_i$, and conditional on true mass $M_i>0$ the estimator is Normal with mean $M_i$ and known standard deviation $s_i$. The likelihood contribution before integrating over the population is then

$$
p(D_i=0\mid M_i,c_i,s_i)=\Phi\!\left(\frac{c_i-M_i}{s_i}\right).
$$

A calibrated detection probability as a function of mass gives a corresponding nondetection probability directly. The frozen catalogue does not carry the thresholds and sampling laws needed for the first construction or the recovery functions needed for the second. Choosing `s_i` as a fraction of the archived bound would introduce an unverified generative assumption. Using the numeric bound as a hard truncation would also discard the probability of missing a planet that could have produced a higher measured signal. A survey-specific analysis could combine signed RV likelihoods and a documented detection rule, or reweight full joint posterior draws using their interim priors. Either approach also needs a clear sample and follow-up process before supporting occurrence claims. [Kelly 2007, §5.2](https://arxiv.org/html/0705.2774#S5.SS2) · [Bowler et al. 2020, §4.3](https://arxiv.org/html/1911.10569#S4.SS3)

## Reproduce the audit

```sh
python scripts/audit_limits.py
```

The script uses the existing hash-checked snapshot loader. It writes [`ps-limit-audit.csv`](../data/benchmark/ps-limit-audit.csv) and [`ps-limit-audit.json`](../data/benchmark/ps-limit-audit.json) from the frozen inputs and the curated [`limit-source-review.csv`](../data/benchmark/limit-source-review.csv). `source_row` is the one-based parsed PS data-record number, excluding the CSV header. The CSV retains the unaltered flag, signed errors, mass fields, publication links, and source-specific judgment. It is an audit table, with no required numerical censoring inputs for the benchmark models.
