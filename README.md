# Carreau–Yasuda fitting without starting values by the consistency-determinant method

Python and browser implementations of the method of

> Y. Wang, "Fitting the Carreau–Yasuda model without starting values and identifying the measurements that are missing," submitted to the *Journal of Rheology* (2026).

which extends the determinant method of G. Mullineux for the Herschel–Bulkley model (*Appl. Math. Modelling* **32** (2008) 2538–2551, https://doi.org/10.1016/j.apm.2007.09.010) to the five-parameter Carreau–Yasuda model

$$\eta(\dot\gamma) = \eta_\infty + (\eta_0 - \eta_\infty)\left[1 + (\lambda\dot\gamma)^{a}\right]^{(n-1)/a}.$$

In the code, $\eta_0$, $\eta_\infty$, $\lambda$ and $\dot\gamma$ are written `eta0`, `etainf`, `lam` and `gd`.

Fitting this model to a flow curve is a five-parameter non-linear least-squares problem; gradient methods need starting values and stochastic searches need search intervals. Here the two viscosities enter linearly and are eliminated exactly (variable projection). At fixed exponents $(a, n)$ the least-squares time constant $\lambda$ is then a root of a 3×3 consistency determinant $F(\lambda)$, found by bisection without a starting value. $F$ equals the derivative of the profiled residual with respect to $\ln\lambda$ multiplied by a positive factor, so its sign brackets the optimum, and a missing root identifies the power-law (Sisko) limit, in which $\eta_0$ and $\lambda$ are not determined separately. A grid over the two bounded exponents locates the minimum within the bounds (an independent brute-force search confirmed it to be the global one for the two real and 120 synthetic data sets of the paper) and gives the profiled residual at every node: the identifiability map, from which likelihood-based confidence regions follow. The only inputs are the data and bounds on $a$ and $n$.

Version 1.0.0 (release tag `v1.0.0`) is the code and data submitted with the paper in December 2026. Versions 1.0.1–1.0.4 refine edge cases of profile intervals, flat-corner bound handling, noise-free data, input checks, and missing-measurement reporting (see [Changes](#changes)); no conclusion of the paper changes.

## Try it in the browser

The fitting app needs no installation — it is a single HTML file that runs entirely in your browser (nothing is uploaded anywhere):

- **Live app:** https://ktwyw.github.io/carreau-yasuda-determinant-fit/web/carreau_yasuda_fit.html (served by GitHub Pages from this repository)
- **Offline:** download [`web/carreau_yasuda_fit.html`](web/carreau_yasuda_fit.html) and open it in any browser.

The app is set up for polymeric liquids: the synthetic defaults resemble a polymer melt, and the Paste panel has three built-in examples, a synthetic melt master curve (the default; the paper's polystyrene fit with 3% noise), a synthetic polymer solution, and a blood-like curve with a narrow window that shows what happens when the data do not determine $\lambda$ and $a$. Large viscosities are shown in scientific notation.

Generate synthetic data, or upload/paste a CSV of shear rate (1/s) and viscosity; the app returns the fit, the determinant $F(\lambda)$ with its root, the profiled residual, the identifiability map over $(a, n)$, 95% profile and linearized intervals, goodness-of-fit statistics, a comparison with simpler models, residual diagnostics (runs test, Durbin–Watson) and the band of the tube flow rate over the 95% profile set. Results, the map and the data can be downloaded as CSV/JSON.

## Contents

- `cyfit/core.py` — the method: elimination of the viscosities with the edge rule, the scaled determinant $F(\lambda)$ and its identity, the grid and root search, the local refinement, exact one-parameter profile intervals, linearized intervals, the tube flow rate, and the comparison methods of the paper (bounded and unbounded Levenberg–Marquardt, a simplified Monte Carlo search).
- `cyfit/api.py` — `fit_carreau_yasuda`, which returns a result object with a summary, residual diagnostics, intervals and the map.
- `cyfit/metrics.py` — goodness-of-fit statistics and the comparison with simpler models (Newtonian, power law, Sisko, Cross, Carreau).
- `cyfit/data.py`, `cyfit/cli.py` — synthetic flow curves, a tolerant CSV reader, and command-line fitting of a CSV file.
- `web/carreau_yasuda_fit.html` — the browser app described above (no server, no build step, no external libraries).
- `reproduce_paper.py`, `scripts/` — reproduce every result, figure and table of the paper; one script per stage. The figures are drawn from the archived results and, where they show measured values, from the data in `data/`.
- `results/` — archived results (JSON, NPZ); they hold no measured values, since the input data are third-party data and are not redistributed. `figures/` — the figures of the paper (PDF and PNG).
- `notebooks/tutorial.ipynb` — executed tutorial: the determinant (also computed by hand with NumPy), the map, the intervals, the flow rate, a check of the residuals and three exercises. Without `data/ps285k.txt` it runs on a synthetic melt-like flow curve instead.
- `tests/` — pytest suite (77 tests, run on every push by GitHub Actions): the determinant identity, goodness-of-fit statistics and model comparison, analytical limits of the flow rate, numerical edge cases, input checks, and a comparison of the browser app's JavaScript with the Python code (needs Node.js).
- `data/` — input data, see [`data/README.md`](data/README.md) for sources and conditions.

## Quick start

```bash
pip install -r requirements.txt          # or: pip install -e .   (adds the `cyfit` command)
python -m cyfit.cli my_flow_curve.csv --intervals --plot fit.png --json fit.json
python -m pytest -q
python reproduce_paper.py --quick         # real data and figures; needs data/ps285k.txt, see data/README.md
python scripts/make_figures.py fig2 fig6  # figures that need no measured values run on a fresh clone
```

In Python:

```python
from cyfit import fit_carreau_yasuda, synthetic_data

gd, eta = synthetic_data(eta0=100, etainf=0.1, lam=1, a=2, n=0.3, gd_min=0.01, decades=5, noise=0.02, seed=1)
fit = fit_carreau_yasuda(gd, eta)          # inputs: data and bounds on a and n (defaults [0.3, 4] and [0, 0.9])
print(fit.summary())                       # parameters, flags at bounds, residual diagnostics, log-residual polish
print(fit.gof.table())                     # goodness of fit: S_w, RMS error, R2 of log10(eta), AICc, BIC, Durbin-Watson
print(fit.compare_models().table())        # Newtonian, power law, Sisko, Cross, Carreau against the full fit
print(fit.profile_intervals())             # exact 95% profile intervals; None marks an open end
print(fit.wald_intervals())                # linearized intervals, for comparison
M = fit.identifiability_map()              # profiled residual over the (a, n) grid
print(fit(gd[:3]), fit.flow_rate([1.0]))   # fitted viscosity; 4Q/(pi R^3) of tube flow at a wall shear stress
```

The CSV reader accepts an optional header row; comma, semicolon, tab or space delimiters; and decimal commas. Columns are picked by header name (`--rate-col`, `--visc-col`) or default to the first two numeric columns.

## What is reproduced

| Topic | Here | Result |
|---|---|---|
| the method on a polymer melt | `figures/fig1_method_ps285k` | polystyrene melt (PS 285k): $\eta_0 = 3.921\times10^{8}$ Pa·s, $\eta_\infty = 37013$ Pa·s, $\lambda = 4039$ s, $a = 1.194$, $n = 0.1434$; the root of $F$ is the minimum of the profiled residual |
| identifiability maps | `figures/fig2_maps` | one well-defined minimum for the melt; a valley across the whole box for the blood data of Skalak et al. |
| residuals | `figures/fig3_residuals` | relative residuals: correlated along the melt's master curve (9 runs against 30 expected), uncorrelated for the blood data; Monte Carlo fits whose box excludes the optimum |
| truncation test | `figures/fig4_truncation`, `scripts/truncation_study.py` | which measurements are missing: when the lowest shear-rate points of the melt data are removed, the band of curves allowed at 95% opens where the data stop; the intervals of $\eta_0$ and $\lambda$ are open above once the data begin at $\dot\gamma_{\min}\lambda \approx 6.7$, and they contain the full-data values at every step |
| blood data, table of intervals | `figures/fig5_blood`, `scripts/make_numbers.py` | the best published fit is reproduced; only $\eta_\infty$ is determined, $\lambda$ has only a lower bound, $a$ is not determined; a slice understates the uncertainty |
| synthetic study | `figures/fig6_synthetic` | 2400 synthetic data sets: the method always reached the lowest residual found; identifiability against the width of the measured window; coverage of the 95% regions |
| tube flow rate | `figures/fig7_flow` | ratio of the largest to the smallest flow rate at the same wall shear stress over the 95% profile set; for the blood data at least 25 one decade below the lowest measured shear rate |
| Monte Carlo comparison | `scripts/real_data.py` | Monte Carlo search with different boxes: residuals 25–46 times the minimum when the box excludes the optimum, with a coefficient of determination still close to one |
| robustness checks | `scripts/robustness_checks.py` | brute-force search confirms the minimum (2 real, 120 synthetic data sets); unbounded Levenberg–Marquardt fails from `curve_fit`'s default start on the synthetic data; block bootstrap widens the melt intervals 1.5–2.0-fold (blocks of 4, 6 and 8 residuals); profile intervals of all five parameters cover the truth in 87–100% of synthetic realizations; 400 blood-like data sets that begin at or beyond the onset of shear thinning (truncated windows); map values at nodes without a root against the Sisko limit |

Blood is included as a case in which the data do not support the full model, not as an endorsement of the Carreau–Yasuda model for blood: blood is also viscoelastic and thixotropic, and a viscosity function alone is not generally accepted as a description of its rheology (Beris et al., Soft Matter 17 (2021) 10591, https://doi.org/10.1039/D1SM01212F).

A one-panel summary of the method is `figures/graphical_abstract`. On exact synthetic data the method recovers the parameters to $10^{-6}$ relative; on noisy data it reaches the same minimum as bounded least squares started from the true parameters (`tests/test_core.py`).

Reproduce everything (about 20 min on 4 cores), or each stage separately:

```
python reproduce_paper.py                 # all stages below, in order, stops at the first error
python scripts/get_data.py                # blood data (Gallagher et al. 2019); the PS data: see data/README.md
python scripts/real_data.py               # PS 285k and blood: fits, maps, profiles, comparisons, flow bands
python scripts/figure_data.py             # extra arrays for the figures
python scripts/synthetic_study.py         # 2400 synthetic fits (about 5 min on 4 cores)
python scripts/robustness_checks.py       # brute-force check, unbounded LM, bootstrap, interval coverage, flow-band check (about 10 min)
python scripts/truncation_study.py        # truncation test on the melt data (about 3 min)
python scripts/make_figures.py            # figures/fig1-fig7
python scripts/graphical_abstract.py      # figures/graphical_abstract
```

## Goodness of fit

Both implementations report the same statistics for the fitted curve (`fit.gof` in Python, the "Goodness of fit" block in the app, the CLI and both JSON exports). With $m$ data points, $k$ model parameters ($k = 5$ for the Carreau–Yasuda model) and relative residuals $r_i = \eta(\dot\gamma_i)/\eta_i - 1$, where $\eta(\dot\gamma_i)$ is the fitted and $\eta_i$ the measured viscosity:

| Statistic | Definition | How to read it |
|---|---|---|
| $S_{\rm w}$ | $\sum_i r_i^2$ | the quantity the fit minimizes |
| $E$ (RMS relative error) | $\sqrt{S_{\rm w}/m}$ | typical relative deviation of the curve from the data |
| $s$ (residual standard error) | $\sqrt{S_{\rm w}/(m-k)}$ | estimate of the relative measurement noise, if the model is adequate |
| mean and largest $\lvert r_i\rvert$ | | outliers show up in the largest value |
| $R^2$ of $\log_{10}\eta$ | $1 - S_{\log}\big/\sum_i(y_i-\bar y)^2$, with $y_i = \log_{10}\eta_i$, $\bar y$ the mean of the $y_i$ and $S_{\log} = \sum_i[\log_{10}(\eta(\dot\gamma_i)/\eta_i)]^2$ | close to 1 for any smooth monotone curve: necessary, not sufficient (the paper shows wrong fits with $R^2 > 0.99$) |
| adjusted $R^2$ | $1 - (1-R^2)(m-1)/(m-k)$ | as $R^2$, with a penalty for the number of parameters |
| AIC, AICc, BIC | $\mathrm{AIC} = m\thinspace\ln(S_{\rm w}/m) + 2k$; $\mathrm{AICc} = \mathrm{AIC} + 2k(k+1)/(m-k-1)$; $\mathrm{BIC} = m\thinspace\ln(S_{\rm w}/m) + k\thinspace\ln m$ | only differences between models fitted to the *same* data mean anything |
| Durbin–Watson statistic | $\sum_{i\ge2}(r_i-r_{i-1})^2/S_{\rm w}$ | close to 2 for independent residuals; well below 2 when residuals of the same sign come in runs |
| runs test, lag-one autocorrelation | number of runs of equal sign against the number expected for independent errors; correlation of neighboring $r_i$ | a runs-test p-value below 0.05 means correlated residuals, and then the confidence intervals are too narrow |

None of these numbers says whether the parameters are *determined*: a fit can be excellent and still leave $\eta_0$ and $\lambda$ open. That is what the identifiability map and the profile intervals are for.

### Is the full model needed?

The Carreau–Yasuda model contains simpler models as special cases or limits. `fit.compare_models()` (Python), the "Simpler models" table (app) and the CLI fit all of them on the same relative residuals, without starting values, and test each against the full fit with the extra-sum-of-squares F-test,

$$F_{\rm test} = \frac{(S_{\rm reduced} - S_{\rm full})/(k_{\rm full} - k_{\rm reduced})}{S_{\rm full}/(m - k_{\rm full})},$$

where $S$ is the minimized $S_{\rm w}$ of each model and $k$ its number of parameters, together with AICc and BIC:

| Model | Parameters | Relation to Carreau–Yasuda |
|---|---|---|
| Newtonian | $\eta_0$ | $\lambda \to 0$ |
| Power law | $K, n$ | $\lambda \to \infty$ at fixed $K = (\eta_0-\eta_\infty)\lambda^{n-1}$, with $\eta_\infty = 0$ |
| Sisko | $\eta_\infty, K, n$ | $\lambda \to \infty$ at fixed $K = (\eta_0-\eta_\infty)\lambda^{n-1}$ |
| Cross | $\eta_0, \eta_\infty, \lambda, n$ | $a = 1 - n$ |
| Carreau | $\eta_0, \eta_\infty, \lambda, n$ | $a = 2$ |

In these limits the power-law and Sisko models are $\eta = K\dot\gamma^{n-1}$ and $\eta = \eta_\infty + K\dot\gamma^{n-1}$. A p-value above 0.05 means that the data do not justify the extra parameters. For the polystyrene melt of the paper both four-parameter models are rejected ($p = 2\times10^{-5}$ and $8\times10^{-8}$), so the Yasuda exponent is needed. For the blood data none of the Sisko, Cross and Carreau models is rejected ($p = 0.55$, $0.44$, $0.94$) and the Sisko model has the lowest AICc: the data do not support a zero-shear plateau, in agreement with the open profile intervals. The F-test is approximate here, because the Sisko model is a limit of the family and a fit with a parameter at a bound has fewer effective parameters than five. `tests/test_metrics.py` checks that Carreau data do not justify the Yasuda exponent and that power-law data are recognized.

```
python -m cyfit.cli my_flow_curve.csv          # fit, goodness of fit and the table of simpler models
```

## Implementation notes

- **Objective.** Relative least squares, $S_{\rm w} = \sum_i[\eta(\dot\gamma_i)/\eta_i - 1]^2$, which is quadratic in $\eta_\infty$ and $\Delta\eta = \eta_0 - \eta_\infty$; a local polish on the residuals of $\log_{10}\eta$ ($S_{\log}$) is optional (`fit.fit_log`).
- **Edge rule.** If the unconstrained solution has $\eta_\infty < 0$ or $\Delta\eta < 0$, the constrained minimum lies on an edge, which is a one-parameter linear problem. On the edge $\eta_\infty = 0$ the determinant becomes the 2×2 determinant $F_0$, which has the same sign as the slope of the profiled residual; on the edge $\Delta\eta = 0$ the model is Newtonian, the residual does not depend on $\lambda$, and $F$ is set to zero.
- **Flags.** A fitted $\lambda$, $a$ or $n$ at a search bound, and a map whose lowest node has no interior root (`fit.no_interior_root`), mean that the data do not determine the parameter: treat it as not identified. At nodes without an interior root the map holds the value at the upper end of the $\lambda$ window, an upper bound of the infimum over larger $\lambda$.
- **Grid and window.** $a$ is log-spaced and $n$ uniform within their bounds (default 41 × 46 nodes); $\lambda$ is scanned over 161 log-spaced values in the window $10^{-2}/\dot\gamma_{\max} \le \lambda \le 10^{2}/\dot\gamma_{\min}$, and the sign change of $F$ next to the grid minimum is refined by bisection. A node whose minimum lies at an end of the window has no interior root and is labeled, not reported as a value. Coarser and finer grids and wider windows give the same minimum for the data of the paper.
- **Refinement.** A bounded trust-region step on $(\ln\lambda, \ln a, n)$, with the viscosities eliminated at every evaluation, is started from each of the lowest local minima of the map among the nodes with an interior root (at most five, `n_refine`), and the lowest result is kept, so that a second basin of nearly equal depth is not missed.
- **Intervals.** Confidence sets use the likelihood-ratio bound $S_{\rm p} \le S_{\min}\left[1 + \frac{p}{m-5} f_{0.95}(p, m-5)\right]$, where $S_{\rm p}$ is the residual minimized over the parameters not held fixed, $S_{\min}$ its overall minimum and $f_{0.95}$ the 95% quantile of the Fisher distribution: $p = 2$ for the joint $(a, n)$ region, $p = 1$ for one-parameter profile intervals. The profile intervals are computed by continuation from the optimum, comparing the continuation start with a coarse-grid start at every step and during the bisection on the crossing. If the fit lies on the constraint $\eta_\infty = 0$, or the profile stays below the bound down to it, the lower end of the $\eta_\infty$ interval is that constraint. An end is reported as open if the profile stays below the bound up to a search limit, and marked as set by the search bounds (†) if it moves by more than 0.1% when the bounds are widened (lower bound of $a$ halved and upper bound doubled, upper bound of $n$ raised to 0.999, $\lambda$ window one decade wider at each end; `fit.bound_dependence()`). The intervals assume independent errors; check the residuals.
- **Flow rate.** The apparent wall shear rate $4Q/(\pi R^3)$ follows from $Q = (\pi R^3/\sigma_{\rm w}^3)\int_0^{\sigma_{\rm w}} \sigma^2\thinspace\dot\gamma(\sigma)\thinspace\mathrm{d}\sigma$, with $\sigma_{\rm w}$ the wall shear stress and $\dot\gamma(\sigma)$ the inverse of the flow curve $\sigma = \eta(\dot\gamma)\dot\gamma$, by quadrature in the shear-rate variable; where a wall shear stress lies outside the stresses reached on the shear-rate grid, the grid is widened, and an error is raised if the flow curve never reaches it (a stress plateau), so that the interpolation is never clamped silently. The band is the range over parameter sets sampled from the 95% profile set on a grid, an inner estimate of the range.
- **Numerics.** The shape function $[1 + (\lambda\dot\gamma)^a]^{(n-1)/a}$ and its derivative are evaluated in log space, so that large arguments cannot overflow; the residual is kept non-negative where the closed form rounds below zero; the log-residual polish is parametrized so that $\eta_\infty \ge 0$ and $\eta_0 - \eta_\infty \ge 0$; input data are checked (finite, positive, equal lengths, at least six points).
- **Platform.** The archived results were computed with Python 3.10, NumPy 2.2.6 and SciPy 1.15.3. All identified parameters of the present method reproduce on other versions to about $10^{-7}$ relative; in flat, unidentified corners without an interior root (truncated curves after the low-shear plateau is lost), $S_{\rm w}$ reproduces to $10^{-10}$ and the fit is pinned to the search boundary when the edge agrees within rounding. The success rates of the unbounded Levenberg–Marquardt baseline (`robustness_checks.py`, part `baseline`) do not reproduce across SciPy versions: MINPACK runs from poor starts are sensitive to the SciPy version (for the polystyrene data, 24% of random starts reach the minimum with SciPy 1.15.3 and 79% with SciPy 1.18.1). The baseline codes the model as a user would for `curve_fit`; the same runs with overflow-safe evaluation of the model are stored under `baseline.overflow_safe`, and the whole baseline repeated with SciPy 1.18.1 in `results/robustness_baseline_scipy-1.18.1.json` (`ROBUSTNESS_FILE=... python scripts/robustness_checks.py baseline`). The paper quotes both versions.
- **Browser app.** The app implements the same arithmetic in JavaScript (elimination with the edge rule, determinant, bisection, refinement, profile intervals, linearized intervals, flow band). It reproduces the Python fits, profile intervals and † marks to about $10^{-6}$ relative (checked on synthetic and edge-case flow curves in `tests/test_web.py`).

## Changes

**1.0.4** (December 2026). No conclusion of the paper changes.

- Global grid-start safeguard for $\eta_0$ and $\eta_\infty$ profile intervals (Python and app): `grid_start` previously returned `None` for $\eta_0$ and $\eta_\infty$, relying on continuation alone. Both implementations now precompute coarse $(\lambda, a, n)$ shape-function sums once per profile call and compare continuation against the global coarse-grid start at every step and during bisection, preventing short upper $\eta_0$ bounds on unidentified curves with minimal runtime cost.
- Flat-corner consistency without an interior root (Python and app): when the refinement ends near a $\lambda$ search bound in a flat Sisko/Newtonian corner, the exact bound is refined and kept if $S_{\rm w}$ agrees within $10^{-10}$, and the `at_*_bound` tolerances are matched so fits and flags stay consistent across SciPy versions.
- Multi-column CSVs (`rate, stress, viscosity`): both `read_csv` and the browser app now match shear-rate and viscosity headers when more than two numeric columns are present; the app also clears stale results and flags after an input error, and `CYFit.summary()` notes when data are noise-free ($S_{\rm w} \le 10^{-20} m$).
- Packaging: `requires-python` updated to `>=3.10` to match CI.

**1.0.3** (December 2026). No conclusion of the paper changes: every fitted parameter, macro, and polystyrene interval is unchanged; on the Skalak blood data under default bounds ($a \in [0.3, 4]$), checking the exact boundary $n = 0$ changes the lower end of $n$ from `open` to `0.00415†` ($S_{\rm p}(0) = 1.007 \times \text{threshold}$ at $a = 0.3$, flagged `†` as set by the lower bound of $a$ and open as soon as $a$ is widened).

- Missing low-shear measurements (app and CLI): when the upper end of the 95% profile interval of $\lambda$ is open (or set by the search bounds) and its lower bound $\lambda_{\text{lo}}$ is finite, the app and CLI now state the shear rate $\dot\gamma \approx 1/\lambda_{\text{lo}}$ below which further measurements are needed to determine $\eta_0$ and $\lambda$, and export it as `shear_rate_needed_below` in JSON.
- Profile-interval boundary check (Python and app): when an outward continuation step overshoots a search bound, the final step is clamped to the bound and evaluated there before declaring the interval open, so crossings close to a bound are not stepped over.
- High-level `CYFit.threshold()` and `CYFit.identifiability_map()` use the positive floor `S_min` from `fit_cy` (matching `core.py` and the app), preventing a division by zero in `cyfit.cli --plot` on exact Newtonian data.
- `Data` (Python) and the browser app require at least five distinct shear rates for a five-parameter fit.

**1.0.2** (December 2026). None of these changes affects a result of the paper: its $\eta_\infty$ intervals have finite, positive ends, and the polystyrene and blood intervals are reproduced to $10^{-8}$.

- Profile interval of $\eta_\infty$ (Python and app): when the fitted $\eta_\infty$ is positive but the data do not exclude $\eta_\infty = 0$, the lower end was reported as open; it is now the constraint $\eta_\infty = 0$. A fitted $\eta_\infty$ within rounding of zero is treated like the constraint itself, and the upper end of $\eta_\infty$ is searched up to ten times the largest measured viscosity instead of six decades above the estimate.
- The app's identifiability map stays defined when map values round to zero (exact Newtonian data).
- `fit_cy` requires the upper bound of $n$ to be at most 0.999, the bound used by the refinement.

**1.0.1** (December 2026). None of these changes affects a result of the paper; the polystyrene, blood and truncated fits have $\eta_\infty > 0$, and the coverage study evaluates the profiled residual at the true values.

- Profile interval of $\eta_\infty$ when the fit lies on $\eta_\infty = 0$ (Python and app): it was reported as open at both ends, because the search started at $10^{-12}\eta_{\min}$ and stopped six decades higher; the lower end is now the constraint and the upper end is found.
- Noise-free data: $S_{\min}$ is the smallest positive residual, so the map and the profiled residual stay defined, and the app says that the uncertainty displays carry no information for such data.
- The app reports the flow-rate ratio one decade below the lowest measured shear rate, as in the paper; its download function has no platform-specific code.
- Input checks: search bounds and grid sizes (`fit_cy`), positive wall stresses, and in the CSV reader quoted fields, `nan`/`inf` values, equal or unknown column names. The command-line JSON output writes `null` for undefined values.
- Smaller numerical guards (zero residuals, vanishing columns) and a $t$ quantile without an upper limit in the app; the number of model parameters is `k` in the tables and JSON exports.

## Citing

If you use this code or the browser app, please cite the paper (the citation will be updated when it is published):

> Y. Wang, "Fitting the Carreau–Yasuda model without starting values and identifying the measurements that are missing," submitted to the *Journal of Rheology* (2026).

and the method it extends:

> G. Mullineux, "Non-linear least squares fitting of coefficients in the Herschel–Bulkley model," *Applied Mathematical Modelling* **32** (2008) 2538–2551. <https://doi.org/10.1016/j.apm.2007.09.010>

To cite the software itself, use the **Cite this repository** button on this page (from [`CITATION.cff`](CITATION.cff)), or:

```bibtex
@software{Wang2026cyfit,
  author  = {Wang, Yanwei},
  title   = {cyfit: least-squares fitting of the {Carreau--Yasuda} model without starting values by a consistency determinant},
  version = {1.0.4},
  year    = {2026},
  url     = {https://github.com/ktwyw/carreau-yasuda-determinant-fit}
}
```

## Author

**Yanwei Wang**, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan · yanwei.wang@nu.edu.kz · [GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

Related: [herschel-bulkley-determinant-fit](https://github.com/ktwyw/herschel-bulkley-determinant-fit), [carreau-yasuda-pipe-flow](https://github.com/ktwyw/carreau-yasuda-pipe-flow), [hassager2021-filament-stretching](https://github.com/ktwyw/hassager2021-filament-stretching)

## License

- Code (`cyfit/`, `scripts/`, `web/`, `tests/`, `reproduce_paper.py`): MIT, see [`LICENSE`](LICENSE).
- Generated data in `results/`, the figures and the text of the notebook: CC BY 4.0, see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- Third-party input data: under the conditions of the original sources, see [`data/README.md`](data/README.md).
