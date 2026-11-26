# Repeated host-held-out benchmark

## Frozen procedure

The benchmark uses the 503 planets around 333 hosts in the frozen, vetted Planetary Systems sample with reported radius at most four Earth radii. It compares the Gaussian log-scatter power law, the two-width log-scatter power law, the curved median with radius-dependent log scatter, and the Wolfgang-style additive-scatter power law. All four score the same held-out catalogue centres. The curved family was devised after inspecting the catalogue in the earlier exercise. Freezing the structure now and nesting the next selection step still leaves that earlier use of the archive in the study history. A fresh independently accrued sample would test the discovered structure. [Previous predictive checks](validation.md) · [Varma & Simon (2006)](https://doi.org/10.1186/1471-2105-7-91) · [Cawley & Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html)

Each of two seeded partitions assigns every host to one of three outer folds. Planet counts are balanced by assigning the largest systems first and breaking ties with a seeded shuffle of hosts. For each outer fold, two separate host-grouped inner folds split only its training data. Each candidate is fit once per inner split. The inner folds select the model with the largest summed conditional mass log score, with exact ties resolved by the order in the plan. Each family is then independently fit on the complete outer training data. The outer evaluation reports all four fixed families and the family selected by the inner rule. The selected row reuses the corresponding outer prediction and requires no additional fit. All 72 planned training fits use host-disjoint validation sets. [Protocol and data checksum](../results/benchmark-cv/plan.json) · [Host assignments](../results/benchmark-cv/fold_assignments.csv) · [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881)

Each split estimates its own training posterior. The default uses a multivariate Student-t proposal centred on the posterior mode, with a covariance from the local posterior Hessian. A wider component and an adaptive proposal handle departures from the local approximation. The fit is accepted only if its Pareto shape diagnostic is below the sample-size threshold, its importance-weight ESS is large enough, and the mode gradient is small. Failed proposal checks trigger a four-chain NUTS refit using the same likelihood. Training-only NUTS checks target no divergences or depth hits, rank-normalized R-hat at most 1.01, bulk and tail ESS of at least 400, and BFMI of at least 0.3. The held-out masses never inform this escalation. The reported NUTS cross-checks compare both posterior summaries and test scores against importance estimates. [Pareto-smoothed importance sampling](https://www.jmlr.org/papers/v25/19-556.html) · [R-hat and ESS](https://doi.org/10.1214/20-BA1221)

## What is scored

The response is the reported mass in Earth masses for a planet whose host was absent from training. The prediction supplies its measured radius and quoted measurement-error design. Each family uses the same asymmetric two-piece Normal observation kernel on both axes in Earth units and the same working prior for the true radius. The posterior predictive mass density integrates the held-out latent mass and radius and is evaluated per Earth mass. The score compares conditional mass families under a common likelihood. The benchmark conditions on the archive error design and evaluates the positive reports that met the catalogue rules. The working kernel permits signed mass reports for all families, and the archive selection process for such reports remains unknown. Because the benchmark conditions on each measured radius, the explicit cut on that same radius adds no further information to this conditional target. [Wolfgang et al. (2016), Section IV](https://arxiv.org/html/1504.07557#S4) · [Latent-variable predictive integration](https://doi.org/10.1007/s11336-019-09679-0)

Report the sum of held-out log scores, central 50% and 90% coverage, tail rates, interval width and median absolute error, with breakdowns by planet radius and mass precision. The precision proxy is the mass centre divided by its larger quoted error. Precision strata depend on the realised outcome, so their coverage is a descriptive check on the same subset for each model. Nominal coverage within an outcome-selected stratum would require forecasts that also condition on that selection. Report each outer partition separately and the average of the two. Each planet contributes once per partition to each fixed family and to the selected rule. Comparisons average repeat-level contributions for each host before computing the descriptive paired host standard error. Training sets overlap and both partitions reuse the same catalogue, so these errors and repeat-to-repeat disagreement describe variation rather than a formal independent-replication interval. [Cross-validation uncertainty](https://doi.org/10.1080/01621459.2023.2197686)

## Results on held-out hosts

All 72 split fits passed their posterior checks. The initial importance proposal failed for one robust inner fit. A broader proposal and attempted NUTS escalation were investigated. Re-expressing the Beta mixture weight in Normal probability coordinates preserved its prior and produced a satisfactory importance fit for this fold. The accepted run had Pareto \(k=0.440\), importance-weight ESS 1,100 and the same held-out assignment. The checkpoint record identifies which fits preceded the proposal change. [Fit diagnostics](../results/benchmark-cv/fit_diagnostics.csv) · [Execution record](../results/benchmark-cv/execution-tail-retry.json)

| Model | Mean held-out log score, 503 planets | Difference vs Gaussian (host SE) | 90% coverage, all | 90% coverage, precision ≤2 |
|---|---:|---:|---:|---:|
| Gaussian log scatter | −1324.85 | reference | 90.9% | 87.8% |
| Two-width log scatter | −1321.49 | +3.36 (5.14) | 89.9% | 87.8% |
| Curved log scatter | −1295.24 | +29.61 (14.75) | 88.9% | 85.4% |
| Wolfgang additive scatter | −1458.78 | −133.93 (28.42) | 95.0% | 90.2% |

Inner training chose the curved family in every outer fold. Its aggregate gain over Gaussian scatter was +32.00 and +27.23 in the two partitions, and each of the six fold-level contrasts was positive. Of the average +29.61 units, +24.40 (host SE 11.67) came from the 266 planets whose precision proxy exceeded five. The 41 weakest reports supplied just +0.13 (host SE 1.83). The curved model's weak-report coverage was lower than the two power laws by one report's worth on average. This subgroup cannot distinguish their average predictive scores. Wolfgang's higher coverage came with wider intervals over the full sample and a lower density at observed masses. It is also affected by the iron cap and historical priors in addition to additive population scatter. [All strata](../results/benchmark-cv/calibration.csv) · [Paired contrasts](../results/benchmark-cv/contrasts.csv) · [Precision contrasts](../results/benchmark-cv/precision_contrasts.csv) · [Training-only selections](../results/benchmark-cv/selections.csv)

![Predictive rank calibration and paired differences for two host fold assignments](../figures/benchmark/benchmark-cv.png)


## Reproduce

```text
python scripts/benchmark_cv.py --plan-only
python scripts/benchmark_cv.py --figures figures/benchmark
```

The first command writes the frozen sample digest and partition files without fitting. The full run resumes from completed fits under `scratch/benchmark-cv`. It writes conditional predictions, inner selection scores, diagnostics and paired summaries to `results/benchmark-cv`. Run one benchmark process at a time on memory-limited systems.
