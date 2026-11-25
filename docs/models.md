# Model design

## Candidates considered before fitting

| Candidate | Interpretation | Main limitations and cost |
|---|---|---|
| Wolfgang-style power law with additive mass scatter | One spread in Earth masses at every radius. A positive truncation keeps latent masses physical. | Constant absolute scatter is restrictive across a wide dynamic range. The positivity boundary affects summaries for small planets. A direct PyMC implementation needs local latent variables or an additional convolution. |
| Gaussian intrinsic scatter in log mass | Power-law conditional median with a constant multiplicative spread. A population distribution for true log radius models errors in the predictor. | Symmetric log scatter may understate extreme densities or obscure structure around the radius valley. The Gaussian convolution permits fast marginalisation. |
| Shared median with two log-mass widths | Most intrinsic residuals occupy a narrow core. A broad component accommodates tails through one extra weight. | The width ratio is fixed for identifiability. The broad component is phenomenological and may absorb model misspecification alongside unusual planets. Its convolution is nearly as simple as the baseline. |
| Broken slope, spline, or composition mixture | Allows changes in trend, scatter, or multimodality across radii. | Breakpoints, flexible functions, or classes need more information than a single power law. Heterogeneous follow-up may mimic structure, and physically interpreting groups requires covariates. The first comparison prioritises whether a single relation and different residual tails predict the same held-out planets. |

## Implemented hierarchy

Write `x = ln(R / (2 R_earth))` and `y = ln(M / M_earth)` for the true values. True `x` has a Normal distribution with mean `radius_mu` and width `radius_sd`. This is a working model for the covariate distribution in the characterised sample. Conditional on `x`, true log mass has location `alpha + beta*x`. The Gaussian baseline uses width `scatter`. The robust alternative has the same location, widths `scatter` and `4*scatter`, and weights `1 - tail_fraction` and `tail_fraction`. The two components share a median and their labels are fixed. `exp(alpha)` is the median Earth mass at two Earth radii and `exp(scatter)` is the intrinsic one-standard-deviation factor of the core. An interval for future masses includes population variation in addition to uncertainty in the median.

The default priors are Normal(log 5, 1) for `alpha`, Normal(1.5, 1.25) for `beta`, HalfNormal(0.75) for `scatter`, Normal(0, 0.6) for `radius_mu`, LogNormal(log 0.42, 0.55) for `radius_sd`, and Beta(1, 9) for the robust weight. Normal scale arguments here are standard deviations. The wide-prior sensitivity expands those scale arguments by 1.7 and uses Beta(1, 4). These scales allow a range of trends and scatters within the operational small-planet domain.

### Refinement after predictive checks

Both initial candidates predicted too high a median mass and too narrow a residual distribution among the observed 3–4 Earth-radius planets. The curved candidate adds `curvature * x²` to the log-mass location and lets intrinsic log scatter change smoothly as `scatter * exp(scatter_slope * x)`. It retains Gaussian residuals. The new terms have centred Normal priors with standard deviations 1 and 0.8 respectively. `beta` is now the local log–log slope at two Earth radii and `scatter` is the local log-mass standard deviation there. Zero for both coefficients recovers the original Gaussian relation. Treat the quadratic as a local descriptive model within the fitted domain. Its extrapolation can turn over rapidly.

The refinement was motivated by discrepancies in the full-sample predictive check. Held-out refits can compare its predictive behaviour on the same host folds, but that comparison remains exploratory because the full sample informed the choice of model form.

### Measurement model

The NASA values are heterogeneous published summaries. For each coordinate, transform the central value and each positive interval endpoint, preserving separate distances in log units. We interpret those distances as likelihood curvature widths on either side of the reported centre. A measured-minus-true residual uses the **upper** archive width when negative and the **lower** archive width when positive. The resulting two-piece Normal has density `sqrt(2/pi)/(s_lo + s_hi)` at zero residual. A published percentile interval from an asymmetric or constrained posterior generally does not identify this sampling density. We approximate independence between the two axes and between planets in the fit. Shared stellar parameters and correlated errors remain plausible.

At a nonpositive lower endpoint a finite log width cannot be computed. We use the one-sided local derivative `lower error / central value` for that endpoint and list affected rows in each fit manifest. All primary endpoints are positive. The delta sensitivity uses the local derivative on both sides for all planets. The symmetric sensitivity averages those two local widths by explicit design. Positive reports arise by exponentiating log measurements. This supports the positive detections modelled here, and the approximation can miss skewness and behaviour near zero mass.

For a catalogue cut `R_reported <= C`, each marginal likelihood is divided by `P(log(R_reported/2) <= log(C/2) | radius_mu, radius_sd, quoted errors)`. It is a normalisation for our measured-radius cut with the error widths held fixed. Discovery, follow-up, publication, reported error widths and the presence of a default solution depend on additional undocumented processes. This cut correction covers only the explicit analysis boundary.

### Marginal likelihood

For a selected row with catalogue pair $(x_o,y_o)$, let $g_x$ and $g_y$ be its two-piece observation densities and let $p_x,p_{y|x}$ be the latent population densities. With the quoted error design fixed, its contribution is

$$L_i(\theta) = \frac{\int p_x(x\mid\theta)g_x(x_o-x)\int p_{y|x}(y\mid x,\theta)g_y(y_o-y)\,dy\,dx}{\Pr_\theta(X_o\leq\log(C/2))}.$$

The latent mass integral is a sum of two products of Gaussian densities, split at the measured log mass. Each integrates to a Normal convolution density times a Normal CDF for the appropriate half-line. The robust likelihood is a weighted sum of the two convolved intrinsic widths. For radius, integrate against the two half-Normal observation-error branches. The fit uses positive Gaussian quadrature in standardised error units with 10, 14, 18 or 32 nodes per side depending on the larger log-radius error. The rule comes from a dense reference grid on 0–12 standard deviations. Independent Gauss–Legendre integration to nine standard deviations in log space checks that approximation and provides the scoring likelihood. These rules place nodes near the reported radii even when their measurements are precise. The fit samples just the population hyperparameters with PyMC NUTS using the NumPyro backend. Held-out scores integrate over the new planet's local values and use a ratio of posterior predictive densities for the joint and the radius alone. See the validation results for numerical and predictive checks.

The radius prior and mass relation define a joint latent density for this working sample. Interpret conditional mass predictions principally in the supported radius range. The archive cannot identify the occurrence distribution, joint true mass and radius for all planets, or composition classes from this analysis alone.
