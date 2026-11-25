# NASA Exoplanet Archive data audit

The primary sample contains 503 planets from 333 host systems with a reported radius at most 4 Earth radii. Each row uses the mass and radius from one default, published-confirmed solution in the NASA Exoplanet Archive Planetary Systems table (`PS`). It is a sample of characterised planets that met the rules below. Mass follow-up, mass publication and catalogue curation can all change which planets enter it. [Planetary Systems](https://doi.org/10.26133/NEA12) · [Archive column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_TD_columns.html)

## Retrieval and record identity

The two TAP downloads completed on 25 November 2026 at 20:49 UTC (26 November at 02:19 IST). The unmodified CSV responses for the selected columns are archived as lossless gzip files in [`data/raw`](../data/raw). The queries cover all rows. [`manifest.json`](../data/raw/manifest.json) records the exact ADQL, encoded URLs, UTC timestamps and SHA-256 digests of the uncompressed response bytes. Independent TAP `COUNT(*)` queries agreed with both CSV row counts. [TAP documentation](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html)

```text
python scripts/data.py --figures figures
python scripts/data.py --download-to data/raw/new-snapshot
python scripts/data.py --snapshot data/raw/new-snapshot --audit-to data/clean/new-snapshot
```

The first command uses the frozen snapshot without a network connection. The second and third commands retrieve and audit a fresh snapshot separately. The archive changes over time, so reproducibility of the reported fits depends on the frozen inputs. [`audit.json`](../data/clean/audit.json) records counts, missingness, precision, limit flags and endpoint warnings for every cut and sample.

| Catalogue scope | Rows | Names | Missing radius | Missing direct mass | Missing best mass |
|---|---:|---:|---:|---:|---:|
| PS, all solutions | 40,428 | 6,473 | 12,529 | 35,191 | 32,724 |
| PS, default solutions | 6,473 | 6,473 | 1,632 | 4,257 | 3,265 |
| PS, published-confirmed defaults | 6,400 | 6,400 | 1,632 | 4,184 | 3,192 |
| PSCompPars | 6,473 | 6,473 | 50 | — | 31 |

Of the 6,473 PS names, 5,537 have multiple rows. There are 33,955 rows beyond the first row per name, 612 rows beyond the first per name and publication reference, and 85 identical rows in the downloaded column projection. All 6,473 names have exactly one `default_flag=1` row. Seventy-three defaults carry mission candidate solution types (69 Kepler and four TESS). The primary uses only `soltype='Published Confirmed'`. `pl_name` identifies the planet and `hostname` identifies the system for grouped validation. `pl_refname` (including its bibliography link), `pl_pubdate`, `releasedate` and `rowupdate` remain in the downloadable PS records and the filtered samples. The default balances completeness and precision in one publication and may omit measurements that are available elsewhere. [Archive FAQ on default parameters](https://exoplanetarchive.ipac.caltech.edu/docs/faq.html)

## Mass provenance and limits

`pl_masse` is the reported planet mass in Earth masses. `pl_bmasse` is the archive's best available field and `pl_bmassprov` specifies how it was obtained. In PS the populated provenance labels are `Mass` (5,237 rows), `Msini` (2,439) and `Msin(i)/sin(i)` (28). Among default solutions these counts are 2,216, 982 and 10. At the 4-Earth-radius cut there are 616 `Mass`, six `Msini`, two deprojected and 2,903 missing-provenance rows among the 3,527 published-confirmed defaults with positive catalogued radii. In that group the 616 `Mass` cases have identical `pl_masse` and `pl_bmasse` central values and limit flags. Selection explicitly requires `pl_bmassprov='Mass'` and uses `pl_masse` in the primary. The archive's `Msini` represents a minimum mass. It requires inclination information or an inclination model to yield a likelihood in true mass. [Archive column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_TD_columns.html)

The archive has separate `*err1`, `*err2` and `*lim` columns for each value. The pipeline requires the expected signs on both finite nonzero errors and converts each negative lower error to a positive magnitude for downstream use. The clean files preserve the two sides and both reported central values in Earth units. Zero flag denotes a point entry. Positive one and negative one encode upper and lower limits respectively in this PS snapshot, as verified against the companion summaries for Kepler-47 b and Kepler-93 c. The primary requires zero in both `pl_masselim` and `pl_radelim`. Among all PS rows there are 386 `+1` and 12 `−1` direct-mass flags and one `+1` and eight `−1` radius flags. The published-confirmed default rows with radii in range include 109 `+1` direct-mass and two `−1` radius flags before applying other quality filters. Some rows have a limit flag without a numeric value, and some are missing both. The fits omit flagged limits and do not infer a censoring likelihood. [Kepler-47 system](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-47) · [Kepler-93 system](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-93)

| Sequential requirement for the primary | Rows left |
|---|---:|
| Published-confirmed defaults | 6,400 |
| Positive reported radius at most 4 Earth radii | 3,527 |
| Radius flag 0 | 3,525 |
| Both radius error sides valid | 3,174 |
| Best-mass provenance `Mass` | 607 |
| Positive finite direct mass | 607 |
| Direct-mass flag 0 | 505 |
| Both mass error sides valid | 505 |
| Literature vetting | 503 |

The source-specific decisions in [`exclusions.csv`](../data/exclusions.csv) apply before all fits. Cañas et al. identify KOI-2513.01 as a grazing brown dwarf of about 23 Jupiter masses. Its archive point radius of 2.802 Earth radii has an upper uncertainty of 22.418 Earth radii, so a radius-only cut admits a distinctly different object. Orosz et al. give a one-sided range of 0 to 25.8 Earth masses at one sigma for Kepler-47 b. Weiss et al. explicitly report only an upper mass limit for KOI-94 c, whose default radius of 4.32 Earth radii enters the wider cut. Both mass summaries have catalogue flag 0. The override applies only to the cited solutions in these two cases, so KOI-94 c can enter the expanded PS sample with a published paired TTV mass and radius. These checks address specific published dispositions and limit interpretations. They are a targeted audit, with no claim that every catalogue solution has been checked against its originating analysis. [Cañas et al. 2023, Section 6.1](https://doi.org/10.3847/1538-4365/acbcbe) · [Orosz et al. 2019](https://doi.org/10.3847/1538-3881/ab0ca0) · [Weiss et al. 2013](https://doi.org/10.1088/0004-637X/768/1/14)

## Radius and provenance comparisons

Four Earth radii is close to Neptune's scale and covers terrestrial planets, super-Earths and many sub-Neptunes. It is close to the strict less-than-four reported-radius cut in the baseline RV sample of Wolfgang et al., who also examined cuts at 1.6 and 8 Earth radii. The 3 and 5 Earth-radius cuts here show sensitivity to removing or adding planets near the upper end. The cut uses the reported central radius, so planets near the edge can have true radii on either side. There is no mass precision threshold and no blanket mass cut in the primary. The filter requires positive point values. The snapshot has no nonpositive point value for mass or radius with flag zero, which may reflect publication or archive selection. [Wolfgang et al. 2016, Table 1 and Section 5.2](https://arxiv.org/html/1504.07557)

| Clean file stem | 3 Earth radii | 4 Earth radii | 5 Earth radii |
|---|---:|---:|---:|
| `ps-default` | 414 | 503 | 537 |
| `ps-expanded` | 504 | 613 | 656 |
| `ps-deprojected` | 415 | 505 | 539 |
| `pscomppars` | 499 | 604 | 647 |
| `ps-brown-dwarf-stress` | 415 | 504 | 538 |

`ps-expanded` selects one eligible PS solution per name up to 5 Earth radii, prioritising a qualifying default and then the newest publication, release and update dates in that order. Reference and numeric fields deterministically break ties. The 3 and 4 Earth-radius cuts use the selected row's radius. This comparison relaxes archive choice of publication while preserving same-row mass and radius. `ps-deprojected` adds two explicitly identified PS default `pl_cmasse` estimates, for K2-266 b and c, which use `M sin(i)/sin(i)` with an inclination estimate and archive-reported errors. K2-266 b has a lower error larger than its mass and its deprojection is sensitive to the reported inclination. Its raw summary stays intact. All pure `Msini` entries are excluded from the model inputs. `ps-brown-dwarf-stress` adds only KOI-2513.01 back to the primary selection.

`pscomppars` is a separate comparison and retains both per-parameter reference links. `PSCompPars` uses each default PS row as a starting point and can fill in missing values from another paper or calculate them. Of the 3,929 composite rows with positive radius at most 4 Earth radii, 2,817 have a mass tagged `M-R relationship`. Including them would fit an input mass–radius relation back to itself. The cleaned comparison uses only `Mass` measurements with known non-calculated references and applies the same flag, sign and uncertainty rules. The 604 comparable rows include all 503 primary planets at identical central values and 101 additional planets whose mass and radius references differ. Its comparison therefore probes the effect of added mixed-source systems as well as increased coverage. It cannot independently validate the primary fit. [PSCompPars](https://doi.org/10.26133/NEA13) · [Archive compilation rules](https://exoplanetarchive.ipac.caltech.edu/docs/pscp_about.html)

## How precise are the measurements?

![Mass–radius measurements and precision distributions](../figures/data-audit.png)

The precision proxy is the reported value divided by its larger quoted error. It uses both sides and is numerically comparable to signal-to-noise when the interval corresponds to one Gaussian standard deviation. Across publications the catalogue summaries need not have that interpretation. The points and intervals in the left panel show the reported estimates and asymmetric errors. The dashed line marks the 4 Earth-radius cut. The right panel gives the empirical cumulative distributions with reference lines at 2 and 10.

| Primary sample precision proxy | Radius | Mass |
|---|---:|---:|
| Median, using lower error only | 26.55 | 5.40 |
| Median, using upper error only | 24.69 | 5.29 |
| Median, using larger error | 24.56 | 5.21 |
| 10th to 90th percentile, using larger error | 11.00–55.93 | 2.21–13.36 |
| Fraction at least 10 | 92.45% | 18.09% |
| Fraction at most 2 | 0.20% | 8.15% |
| Fraction between 1.5 and 2.5 | 1.79% | 11.33% |
| Fraction with asymmetric quoted errors | 46.32% | 51.69% |

The difference in precision is clear. The typical radius precision exceeds 10, and mass precision around 2 describes the noisier tail rather than the median. Excluding flagged or otherwise identified limits makes these estimates conditional on the characterised pair sample. The 503 planets all have transit flags. The overlapping radial-velocity and TTV flags occur on 394 and 139 planets respectively and are planet-level detection indicators. They do not identify which method supplied every selected mass estimate. Some extreme values remain after vetting, including the broad Kepler-415 b TTV mass summary (119.9 +102.1/−87.4 Earth masses at 1.21 Earth radii). Quoted errors summarize heterogeneous original analyses. The available catalogue columns do not encode the joint likelihood, stellar error correlations across planets or the definition of every published interval. [Hadden & Lithwick 2014](https://doi.org/10.1088/0004-637X/787/1/80)
