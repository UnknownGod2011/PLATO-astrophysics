# Benchmarking mass–radius inference near the mass measurement noise floor

How reliably do hierarchical population models recover a typical mass, slope and intrinsic dispersion when radii are well measured and individual mass estimates have a precision near two? This follow-up runs a common measurement model across four population families, checks recovery with signed synthetic reports, and evaluates model selection on host-disjoint archive folds. The [initial analysis](results.md), inputs and results are frozen.

**Main result.** At 2σ, the curved and two-width models predicted noisy mass reports about equally well. In the independent 503-planet simulations the curved model recovered the population median more accurately, while the two-width model recovered intrinsic spread more accurately. Both models' nominal 90% intervals missed the true local slope in roughly a third of those simulations. On the real catalogue the curved model had the best overall held-out score, with little measurable score advantage among the 41 weakest reports.

## Models on a common reporting scale

All four fits condition on each planet's measured radius and quoted uncertainty widths. Conditional true radius follows a continuous two-piece Normal kernel about that radius, restricted to the shared working prior support of 0.17–10 Earth radii. Its Gaussian quadrature rule is obtained from the truncated measurement law. Because the scored density conditions on the measured radius, the catalogue cut applied to that same radius cancels. This design gives up the earlier model for the marginal radius distribution and focuses on predicting mass given radius.

True masses remain positive in all families. The original Gaussian log-mass power law, the two-width log-mass mixture and the curved log-mass law retain their original population priors. The fourth family is the Wolfgang, Rogers & Ford additive-scatter law, with a mass in Earth units distributed as a Normal around \(C R^\gamma\), conditional on \(0<M<U_{\rm Fe}(R)\). Its historical population priors and pure-iron equation are retained. The 0.17 Earth-radius floor follows the authors' predictive code and keeps the cap real. The truncated law's median need not equal \(C R^\gamma\). The common score is a density per Earth mass for a possibly negative noisy report. [Literature and exact distribution](benchmark-literature.md)

For asymmetric errors the reported-minus-true residual uses the lower quoted width when positive and the upper quoted width when negative. That orientation uses each quoted error on its own side of the latent value relative to the catalogue centre. The split density is continuous at zero with probability allocated to each side in proportion to its width. The symmetric sensitivity takes the arithmetic average of the two widths on each axis and fits and scores the identical reports again. The likelihood assumes independent measurement errors conditional on the true values and quoted widths. Individual posterior quantiles or stellar-parameter covariance cannot be reconstructed from the archive. Holding mass-signal reporting data fixed defines a conditional predictive comparison. It leaves publication and follow-up selection unresolved.

The Wolfgang likelihood integrates over each capped Gaussian mass branch in closed form. The log-scale population models instead integrate their positive latent masses against the same linear observation law by deterministic quadrature. The PyMC Wolfgang graph uses the same conditional radii and mass density as the reusable NumPyro likelihood. Independent tests use SciPy integration for the truncated distribution and each new measurement convolution. For the grid we're comparing whole model specifications, since the caps and prior shapes also differ from the log-mass families. [Wolfgang tests](../tests/test_wolfgang.py) · [Shared kernel tests](../tests/test_benchmark_log.py)

## The Wolfgang fit on the frozen archive

The historical priors allow a broad range of true masses. In 4,096 prior draws at two Earth radii, the median draw was 2.88 Earth masses and the middle 90% spanned 0.13–35.12. With uncertainty widths resampled from nearby archive planets, about 11% of prior mass reports near that radius were negative. At four Earth radii the latent 95th percentile was about 130 Earth masses. The iron bound there extrapolates beyond the calibrated composition fit. The broad prior and signed reporting are deliberate features of this benchmark. [Prior-draw quantiles and fixed seed](../results/benchmark-wrf/prior-quantiles.csv) · [Historical cap and domain](benchmark-literature.md#wolfgang-rogers--ford-2016)

A direct four-chain PyMC fit with the historical capped Normal mass population and asymmetric reported errors gave an intrinsic kernel width of about **6.82 Earth masses**. The raw power-law exponent had a posterior mean of **2.87**. Its **local slope of the truncated median** at two Earth radii was only **0.76**, with a central 90% interval of 0.58–0.91. The conditional median mass there was **5.97 Earth masses** (90% credible interval 5.54–6.40). The additive kernel width and raw power-law exponent have different interpretations from the latent log-scale spread and log–log slope, particularly when the lower mass bound is active. The historical study used different planets and an RV-only primary comparison. [Direct PyMC fit](../results/benchmark-wrf/archive/fit.json) · [Population functionals](../results/benchmark-wrf/archive/population.csv)

The direct fit had no divergences, maximum R-hat 1.0075 and minimum bulk/tail ESS of 725/603. Against the full-radius-order importance calculation, its median functionals differed by at most 0.030 posterior standard deviations. A separate weak-signal check at 160 simulated planets crossed the curved model's importance posterior with four-chain NUTS. That fit had no divergences, maximum R-hat 1.0091 and minimum bulk/tail ESS of 1,406/1,111. The mean absolute difference in per-report log score was 0.0036, and the higher-order quadrature changed the log score by a mean absolute \(10^{-8}\) in this check. These are numerical checks at specified datasets and settings. They cannot certify every repeated fit. [Curved weak-signal computation check](../results/benchmark-computation/weak/curved/run.json)

A separate direct PyMC fit averaged each pair of error widths to approximate the original paper's symmetric observation model on the same archive rows. It gave a median of 5.98 Earth masses and a local median slope of 0.72 at two Earth radii. It had no divergences, maximum R-hat 1.0046 and minimum tail ESS 349. Its interpretation is a sensitivity to the reporting approximation on this sample. [Symmetric fit](../results/benchmark-wrf/symmetric/fit.json) · [Symmetric population functionals](../results/benchmark-wrf/symmetric/population.csv)

## Controlled low-precision design

The synthetic experiment draws a catalogue radius and its uncertainty profile with replacement, then draws a hidden true radius from the corresponding conditional radius law. It draws an independent positive latent mass from a known population at the hidden radius. The quoted mass error is designed using the population median at the **reported radius**, rather than the individual hidden mass or its noisy report. This avoids giving the fitter hidden information in the error widths. The design retains the resampled lower-to-upper error ratio and the empirical variation in mass precision, with the latter clipped to 0.55–1.8 times the target as a defined stress-test range. The reported mass then receives signed additive error, and negative reports remain in both training and testing. The typical radius precision stays near the archive's 25. Each simulated training dataset has its own independent 64-report test set with the same design.

The development pilot checks the precision-2 setup and informs numerical effort. A replay with the frozen benchmark settings accepted 31 of 32 fits across eight generated datasets. Its four datasets per size give noisy calibration estimates and never enter selection. [Pilot ledger](../results/benchmark-synthetic/pilot/fits.csv) · [Pilot coverage](../figures/benchmark/synthetic-pilot.pdf)

The screening grid varies target precision over 1.5, 2, 3 and 5 and size over 160 and 503. The four injected populations are balanced across repetitions. This checks each model both under matching structure and under structural misspecification. At precision 2, the symmetric approximation is tested on the same datasets as the asymmetric likelihood. The first-stage grid selects two finalists using mean log score on paired grid test sets, with both sample sizes represented. The finalist experiment uses disjoint seeds. Its log scores and interval calibration are reported separately from grid selection. The design does not simulate the selection of archive detections.

Across families the common latent recovery targets are median mass at two Earth radii, local log–log slope there, half the 16th-to-84th-percentile span of log mass, and local changes in median slope and scatter. For a matched-truth fit the output also records the model-specific injected parameters. For example, the Wolfgang scatter is reported in Earth masses and the robust mixture weight has no counterpart in the homogeneous log-Normal law. Recovery bias, RMSE and nominal 90% interval inclusion use independent datasets as the replication unit. Wilson intervals are a working uncertainty measure for the balanced mixture of truths. For prediction, uncertainty in mean score differences uses paired, independent simulated datasets. An importance fit with poor convergence diagnostics is retained in the run ledger and excluded from primary recovery summaries unless recovered with NUTS. Conditional-on-success summaries can be optimistic when failures recur in a particular family or signal regime.

### Screening results

The grid generated 96 independent training and test pairs and attempted 480 fits, including the symmetric reruns at target precision two. Quality gates accepted 472. Rejections were concentrated in the two-width model (six), with one each for the Gaussian log-scatter and Wolfgang fits. The run ledger retains all eight failures. Comparisons use matched pairs where both fits passed, and the finalist rule uses only cells with all four candidate fits accepted. The 11 qualifying datasets at each sample size selected **curved** and **two-width** log scatter for independent evaluation. Their paired-grid mean log scores were −2.831 and −2.839 per report, against −2.844 for Gaussian log scatter and −2.987 for Wolfgang. That ranking belongs to the screening data. [Grid fit ledger](../results/benchmark-synthetic/grid/fits.csv) · [Frozen selection](../results/benchmark-synthetic/selection.json)

At \(n=503\) and design precision two, the Wolfgang family had the best mean score of the four on Wolfgang-generated datasets. It scored much lower on data generated with the broad intrinsic component. There are only three datasets per generating family in a grid cell, so this separates useful case studies from precise within-family comparisons. The mixed-truth experiment tests the entire historical specification, including its pure-iron cap and prior. It cannot attribute the differences to additive scatter alone. [Scores by generating family](../results/benchmark-synthetic/grid/prediction-by-truth.csv)

Paired screening log scores below give the difference from Gaussian log scatter per held-out report, with the simulation SE in parentheses. Each comparison uses 10–12 datasets on which both fits passed. Curved's difference was larger at 5σ than at 1.5σ at both sizes. The lower-precision grid is too small to rank the two log-scatter alternatives reliably. The balanced four-family mixture and fixed injected parameters are part of the benchmark design. [Paired scores](../results/benchmark-synthetic/grid/paired-scores.csv)

| Training planets | Target precision | Curved | Two-width | Wolfgang |
|---:|---:|---:|---:|---:|
| 160 | 1.5σ | −0.003 (0.016) | +0.011 (0.014) | −0.552 (0.367) |
| 160 | 2σ | +0.012 (0.010) | +0.001 (0.004) | −0.054 (0.032) |
| 160 | 3σ | +0.021 (0.020) | +0.016 (0.012) | −0.217 (0.157) |
| 160 | 5σ | +0.044 (0.020) | +0.027 (0.012) | −0.130 (0.061) |
| 503 | 1.5σ | +0.010 (0.004) | +0.034 (0.026) | −0.189 (0.153) |
| 503 | 2σ | +0.018 (0.008) | +0.009 (0.013) | −0.206 (0.125) |
| 503 | 3σ | +0.044 (0.016) | +0.008 (0.005) | −0.107 (0.051) |
| 503 | 5σ | +0.051 (0.018) | +0.040 (0.023) | −0.342 (0.267) |

![Interval coverage by design precision, sample size, and population functional](../figures/benchmark/synthetic-grid.png)

### Independent evaluation near 2σ

The finalist phase used 32 new training datasets at each sample size, eight from each generating family. The median design mass precision was about 2.01–2.03, median radius precision about 24.7 and about 6% of training mass reports were negative. Of 256 fits, 252 passed the diagnostics. The four failures involved the two-width model on Wolfgang-generated data, including three asymmetric fits. The following table reports the asymmetric fits that passed. The prediction contrast uses the same simulated datasets for both finalists. [Fit and diagnostic ledger](../results/benchmark-synthetic/final/fits.csv) · [Population recovery with uncertainty](../results/benchmark-synthetic/final/recovery.csv) · [Paired prediction](../results/benchmark-synthetic/final/paired-scores.csv)

| Training planets | Family | 90% predictive coverage | Median mass bias / RMSE (Earth masses) | 90% median mass coverage | 90% local slope coverage | Log-mass spread RMSE | 90% spread coverage |
|---:|---|---:|---:|---:|---:|---:|---:|
| 160 | Curved | 90.8% | −0.034 / 0.441 | 28/32 | 20/32 | 0.085 | 24/32 |
| 160 | Two-width | 90.2% | −0.318 / 0.501 | 19/31 | 20/31 | 0.065 | 26/31 |
| 503 | Curved | 88.2% | +0.011 / 0.253 | 25/32 | 22/32 | 0.091 | 23/32 |
| 503 | Two-width | 87.7% | −0.270 / 0.496 | 15/30 | 18/30 | 0.040 | 24/30 |

Two-width minus curved mean log score per report was **+0.009**, with simulation SE 0.016 across 31 paired datasets at 160 planets, and **+0.015**, with SE 0.017 across 30 pairs at 503 planets. The scores do not distinguish the two families at either size. The matched pairs at 503 preserve the recovery contrast. Curved versus two-width RMSE was 0.243 versus 0.496 Earth masses for the median and 0.093 versus 0.040 for log spread. Counting both failed 503-planet two-width fits as median interval successes would give 17/32 versus 25/32 for curved. The observed report intervals can be near nominal even when intervals for latent population quantities are too narrow or miscentred.

The local slope at two Earth radii had positive average bias for both families across the generating populations. At 503 planets its RMSE was 0.180 for curved and 0.164 for two-width. For matched generating structure, curved recovered the injected curvature inside its 90% intervals in 8/8 datasets at either size. Its radius–scatter slope was covered in 6/8 at 160 planets and 8/8 at 503. The two-width model recovered its injected broad-component fraction in 8/8 and 7/8. Eight datasets per generating family leave wide coverage uncertainty. [Intervals for each simulated population](../results/benchmark-synthetic/final/intervals.csv)

Averaging the asymmetric error widths reduced mean held-out log scores by 0.005–0.009 per report across the four model-size comparisons, with simulation SEs of 0.003–0.004. Matched predictive coverage changed by less than half a percentage point in each. At 503 planets the symmetric-fit median RMSE was 0.248 Earth masses for curved and 0.502 for two-width, close to their asymmetric-fit values. Larger effects remain possible with stronger asymmetry or a different observation process. [Symmetric sensitivity and paired uncertainty](../results/benchmark-synthetic/final/paired-scores.csv) · [Recovery by likelihood](../results/benchmark-synthetic/final/recovery.csv)

On a separate 160-planet 2σ dataset the Gaussian and two-width models also agreed with four-chain NUTS. The first two-width NUTS run fell short on tail ESS. Increasing it to 750 draws per chain and target acceptance 0.97 gave zero divergences, maximum R-hat 1.0030 and minimum bulk/tail ESS 1,017/679. The mean absolute per-report log-score difference from importance sampling was 0.0058. This check and the earlier curved-model check support the sampling approximation on the tested datasets. The flagged fits remain explicit in the screening and finalist summaries. [Two-width sampler check](../results/benchmark-computation/weak/robust/run.json) · [Gaussian sampler check](../results/benchmark-computation/weak/normal/run.json)

![Coverage of 90% latent population intervals in the independent 2 sigma simulations, with Wilson intervals](../figures/benchmark/synthetic-final.png)

## Archive validation and limits

The real-data comparison uses two assignments of three outer host folds, with two inner host folds inside each training set. All four families and the selected rule predict the same 503 planets. Earlier full-catalogue exploration informed the curved family. Nesting protects the new decision rule from outer scores but cannot undo that prior model development on this archive. [Nested validation](benchmark-validation.md)

Flagged mass limits remain separate. The archive records bounds from several incompatible conventions, as well as apparent point estimates with bound flags. No generic Gaussian censoring threshold is identified. Source-specific completeness for a well-characterised survey or individual analysis could be modelled separately. [Censoring and source audit](benchmark-limits.md)

## Interpretation for the project

For conditional mass prediction across the characterised archive sample, the curved family has the strongest evidence of the four candidates. Its +29.61 held-out log-score gain over Gaussian scatter has a descriptive host SE of 14.75. The corresponding gain for the 41 weakest mass reports is +0.13 (host SE 1.83). The controlled evaluation identifies a different trade-off. At 2σ, which model is preferable depends on the target: the curved model is better supported for the median in these simulations, and the two-width model is better supported for intrinsic spread. Neither provides uniformly calibrated latent 90% intervals across the four injected populations.

The contribution is an empirical comparison of established model families on a frozen archive cohort and a controlled weak-measurement design. The comparison leaves the magnitude of a scatter-scale effect by itself unresolved. The historical Wolfgang model also changes the prior and imposes an iron cap. On real data mass measurement covariance, heterogeneous publication rules and follow-up selection remain unknown. The fitted relationships describe characterised planets conditional on measured radius and quoted errors. Occurrence inference for the underlying exoplanet population would need a selection model and richer measurement products. [Literature comparison](benchmark-literature.md) · [Nested validation](benchmark-validation.md) · [Archive limits](benchmark-limits.md)

## Reproduce

Use Python 3.12 and the pinned environment in the [repository instructions](../README.md). The original results remain at their previous paths. Use fresh output and checkpoint paths to replicate the benchmark alongside the checked-in artifacts.

```text
python -m unittest discover -s tests -v
python scripts/audit_limits.py --out scratch/reproduction/limits
python scripts/benchmark_prior.py --output scratch/reproduction/wrf/prior-quantiles.csv
python scripts/fit_wolfgang.py --draws 500 --tune 350 --output scratch/reproduction/wrf
python scripts/benchmark_cv.py --output scratch/reproduction/cv --checkpoints scratch/reproduction/cv-cache --figures scratch/reproduction/figures
python scripts/benchmark_recovery.py pilot --replicates 4 --output scratch/reproduction/synthetic --scratch scratch/reproduction/synthetic-cache --figures scratch/reproduction/figures
python scripts/benchmark_recovery.py grid --replicates 12 --output scratch/reproduction/synthetic --scratch scratch/reproduction/synthetic-cache --figures scratch/reproduction/figures
python scripts/benchmark_recovery.py final --replicates 32 --output scratch/reproduction/synthetic --scratch scratch/reproduction/synthetic-cache --figures scratch/reproduction/figures
python scripts/benchmark_computation.py --design weak --kinds curved normal robust --draws 450 --warmup 360 --output scratch/reproduction/computation
```

Run the longer fits serially when memory is limited. Plot files are written in PNG and PDF. The input SHA-256, truth and split seeds, run configurations and diagnostics are saved with the corresponding result. Host splits and generated reports can be regenerated from the frozen catalogue and recorded seeds. Numerical-library versions and CPU differences can cause small posterior Monte Carlo and quadrature differences. Proposal checks were tightened during the pilot. The final benchmark uses a diagnostic-only retry path rather than choosing a proposal from its held-out score.
