"""Goodness-of-fit statistics and comparison with simpler models for flow-curve fits.

Conventions
-----------
``m`` data points, ``p`` fitted parameters, relative residuals
``r_i = eta_fit(gd_i)/eta_i - 1`` and ``S_w = sum r_i^2``, the quantity the fit
minimises.  The information criteria use the Gaussian likelihood of the
relative residuals with the error variance profiled out, ``m ln(S_w/m) + const``;
the constant cancels in differences between models fitted to the same data,
which is the only way the criteria should be used.

The simpler models are special cases or limits of the Carreau-Yasuda model, all
fitted on the same objective ``S_w`` without starting values:

    Newtonian   eta = eta0                                   (1 parameter)
    power law   eta = K gd^(n-1)                             (2)
    Sisko       eta = eta_inf + K gd^(n-1)   (lam -> infinity) (3)
    Cross       a = 1 - n                                    (4)
    Carreau     a = 2                                        (4)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.optimize import least_squares, minimize_scalar

from . import core

P_FULL = 5


@dataclass(frozen=True)
class GoodnessOfFit:
    m: int
    p: int
    S_w: float
    """Sum of squared relative residuals, the quantity the fit minimises."""
    rms_relative: float
    """E = sqrt(S_w/m)."""
    residual_std_error: float
    """s = sqrt(S_w/(m-p)): estimate of the relative standard deviation of the noise."""
    mean_abs_relative: float
    max_abs_relative: float
    S_log: float
    """Sum of squared residuals of log10(eta)."""
    r_squared_log: float
    """Coefficient of determination of log10(eta)."""
    adjusted_r_squared_log: float
    aic: float
    aicc: float
    bic: float
    durbin_watson: float
    """Near 2 for independent residuals; well below 2 means runs of same-sign residuals."""
    runs: int
    runs_expected: float
    runs_p_value: float
    lag1_autocorrelation: float
    residuals: np.ndarray = field(repr=False)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "residuals"}
        d["relative_residuals"] = self.residuals.tolist()
        return d

    def table(self) -> str:
        return "\n".join([
            f"  S_w (sum of squared relative residuals)   {self.S_w:.6g}",
            f"  RMS relative error E = sqrt(S_w/m)        {100 * self.rms_relative:.3g} %",
            f"  residual std. error s = sqrt(S_w/(m-p))   {100 * self.residual_std_error:.3g} %",
            f"  mean / largest |relative residual|        {100 * self.mean_abs_relative:.3g} % / {100 * self.max_abs_relative:.3g} %",
            f"  R^2 of log10(eta), adjusted               {self.r_squared_log:.6f}, {self.adjusted_r_squared_log:.6f}",
            f"  AICc, BIC                                 {self.aicc:.2f}, {self.bic:.2f}",
            f"  Durbin-Watson                             {self.durbin_watson:.2f}",
            f"  runs of equal sign (expected), p          {self.runs} ({self.runs_expected:.1f}), {self.runs_p_value:.2g}",
        ])


def information_criteria(S: float, m: int, p: int) -> tuple[float, float, float]:
    """Gaussian AIC, AICc and BIC with the variance profiled out."""
    if S <= 0.0:
        return float("-inf"), float("-inf"), float("-inf")
    ll = m * np.log(S / m)
    aic = ll + 2.0 * p
    aicc = aic + 2.0 * p * (p + 1.0) / (m - p - 1.0) if m - p - 1 > 0 else float("inf")
    return float(aic), float(aicc), float(ll + p * np.log(m))


def goodness_of_fit(gd, eta, predicted, p: int = P_FULL) -> GoodnessOfFit:
    """Statistics of a fitted curve; ``predicted`` are the model viscosities at ``gd``."""
    from .api import residual_diagnostics       # local import: api imports this module

    eta = np.asarray(eta, float).ravel()
    f = np.asarray(predicted, float).ravel()
    m = eta.size
    r = f / eta - 1.0
    S = float(r @ r)
    rl = np.log10(f / eta)
    S_log = float(rl @ rl)
    y = np.log10(eta)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - S_log / ss if ss > 0 else float("nan")
    adj = 1.0 - (1.0 - r2) * (m - 1) / (m - p) if m > p and ss > 0 else float("nan")
    aic, aicc, bic = information_criteria(S, m, p)
    d = residual_diagnostics(r) if S > 0 else None
    nan = float("nan")
    return GoodnessOfFit(m=m, p=p, S_w=S, rms_relative=float(np.sqrt(S / m)),
                         residual_std_error=float(np.sqrt(S / (m - p))) if m > p else nan,
                         mean_abs_relative=float(np.mean(np.abs(r))), max_abs_relative=float(np.max(np.abs(r))),
                         S_log=S_log, r_squared_log=r2, adjusted_r_squared_log=adj, aic=aic, aicc=aicc, bic=bic,
                         durbin_watson=d.durbin_watson if d else nan, runs=d.runs if d else 0,
                         runs_expected=d.runs_expected if d else nan, runs_p_value=d.runs_p_value if d else nan,
                         lag1_autocorrelation=d.lag1_autocorrelation if d else nan, residuals=r)


# --------------------------------------------------------------------------- simpler models
@dataclass(frozen=True)
class ModelFit:
    name: str
    parameters: dict
    p: int
    S_w: float
    rms_relative: float
    r_squared_log: float
    aicc: float
    bic: float
    predicted: np.ndarray = field(repr=False, compare=False)


def _make(name, params, p, D, f) -> ModelFit:
    g = goodness_of_fit(D.gd, D.eta, f, p)
    return ModelFit(name, {k: float(v) for k, v in params.items()}, p, g.S_w, g.rms_relative, g.r_squared_log, g.aicc, g.bic, f)


def fit_newtonian(D) -> ModelFit:
    u = 1.0 / D.eta
    c = u.sum() / (u @ u)
    return _make("Newtonian", {"eta0": c}, 1, D, np.full(D.m, c))


def _one_dim(S_of_n, n_bounds, ngrid=181):
    grid = np.linspace(n_bounds[0], n_bounds[1], ngrid)
    k = int(np.argmin([S_of_n(v) for v in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, ngrid - 1)]
    return float(minimize_scalar(S_of_n, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).x)


def fit_power_law(D, n_bounds=(0.0, 1.0)) -> ModelFit:
    def sol(n):
        v = D.gd ** (n - 1.0) / D.eta
        K = v.sum() / (v @ v)
        return K, float(np.sum((K * v - 1.0) ** 2))
    n = _one_dim(lambda q: sol(q)[1], n_bounds)
    K = sol(n)[0]
    return _make("Power law", {"K": K, "n": n}, 2, D, K * D.gd ** (n - 1.0))


def _sisko_solve(D, n):
    """Non-negative least squares for (eta_inf, K) at fixed n."""
    u, v = 1.0 / D.eta, D.gd ** (n - 1.0) / D.eta
    A = np.c_[u, v]
    c = np.linalg.lstsq(A, np.ones(D.m), rcond=None)[0]
    if c.min() < 0:
        cands = [(0.0, max(0.0, v.sum() / (v @ v))), (max(0.0, u.sum() / (u @ u)), 0.0)]
        c = np.array(min(cands, key=lambda q: np.sum((A @ np.array(q) - 1.0) ** 2)))
    return c, float(np.sum((A @ c - 1.0) ** 2))


def fit_sisko(D, n_bounds=(0.0, 1.0)) -> ModelFit:
    """The limit lam -> infinity of the Carreau-Yasuda model."""
    n = _one_dim(lambda q: _sisko_solve(D, q)[1], n_bounds)
    (ei, K), _ = _sisko_solve(D, n)
    return _make("Sisko (λ → ∞)", {"eta_inf": ei, "K": K, "n": n}, 3, D, ei + K * D.gd ** (n - 1.0))


def _fit_fixed_a(D, name, a_of_n, n_bounds, nn=46, nlam=161) -> ModelFit:
    """Four-parameter member of the family with a = a_of_n(n): grid over n, lambda by the root of F, refinement."""
    hi = min(n_bounds[1], 0.999)
    ng = np.linspace(n_bounds[0], hi, nn)
    LW = D.lam_window()
    L = np.linspace(*LW, nlam)
    best = (np.inf, None)
    for n in ng:
        a = a_of_n(n)
        Sg, *_ = core.scan_lambda(D, a, np.array([n]), L)
        lnl, S, *_ = core.root_lambda(D, np.array([a]), np.array([n]), L, Sg)
        if S[0] < best[0]:
            best = (S[0], (lnl[0], n))
    lb, ub = [LW[0], n_bounds[0]], [LW[1], hi]
    th0 = np.clip(best[1], np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    r = least_squares(lambda th: core.vp_residual(D, (th[0], np.log(a_of_n(th[1])), th[1])), th0, bounds=(lb, ub),
                      method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    lnlam, n = r.x
    a = a_of_n(n)
    V = core.g_fun(np.exp(lnlam) * D.gd, a, n) / D.eta
    _, ei, dd, *_ = core._linsolve(D, V[None, :])
    pars = {"eta0": ei[0] + dd[0], "eta_inf": ei[0], "lam": np.exp(lnlam), "n": n}
    return _make(name, pars, 4, D, core.cy_eta(D.gd, pars["eta0"], pars["eta_inf"], pars["lam"], a, n))


def fit_carreau(D, n_bounds=(0.0, 0.9)) -> ModelFit:
    return _fit_fixed_a(D, "Carreau (a = 2)", lambda n: 2.0, n_bounds)


def fit_cross(D, n_bounds=(0.0, 0.9)) -> ModelFit:
    return _fit_fixed_a(D, "Cross (a = 1 − n)", lambda n: 1.0 - n, n_bounds)


@dataclass(frozen=True)
class NestedTest:
    reduced: str
    F: float
    df1: int
    df2: int
    p_value: float

    @property
    def extra_parameters_justified(self) -> bool:
        return bool(self.p_value < 0.05)


def extra_sum_of_squares_test(S_reduced, p_reduced, S_full, p_full, m, reduced="reduced") -> NestedTest:
    """F-test of a simpler model against the full model (extra sum of squares)."""
    df1, df2 = p_full - p_reduced, m - p_full
    if df1 <= 0 or df2 <= 0 or S_full <= 0:
        return NestedTest(reduced, float("nan"), df1, df2, float("nan"))
    F = max(0.0, (S_reduced - S_full) / df1) / (S_full / df2)
    return NestedTest(reduced, float(F), df1, df2, float(stats.f.sf(F, df1, df2)))


@dataclass(frozen=True)
class ModelComparison:
    models: list
    tests: list

    @property
    def lowest_aicc(self) -> ModelFit:
        return min(self.models, key=lambda mf: mf.aicc)

    def as_dict(self) -> dict:
        t = {x.reduced: x for x in self.tests}
        return {"lowest_aicc": self.lowest_aicc.name, "models": [
            dict(name=mf.name, p=mf.p, parameters=mf.parameters, S_w=mf.S_w, rms_relative=mf.rms_relative,
                 r_squared_log=mf.r_squared_log, aicc=mf.aicc, bic=mf.bic,
                 **({"F": t[mf.name].F, "df1": t[mf.name].df1, "df2": t[mf.name].df2, "p_value": t[mf.name].p_value}
                    if mf.name in t else {})) for mf in self.models]}

    def table(self) -> str:
        best = self.lowest_aicc
        lines = [f"{'model':<20}{'p':>2}{'S_w':>12}{'RMS %':>8}{'R2 log':>10}{'AICc':>10}{'BIC':>10}  parameters"]
        for mf in self.models:
            pars = ", ".join(f"{k}={v:.4g}" for k, v in mf.parameters.items())
            lines.append(f"{mf.name:<20}{mf.p:>2}{mf.S_w:>12.5g}{100 * mf.rms_relative:>8.3g}{mf.r_squared_log:>10.5f}"
                         f"{mf.aicc:>10.2f}{mf.bic:>10.2f}  {pars}{'  <- lowest AICc' if mf is best else ''}")
        for t in self.tests:
            verdict = "justified" if t.extra_parameters_justified else "NOT justified at the 5 % level"
            lines.append(f"  F-test {t.reduced} -> Carreau-Yasuda: F({t.df1},{t.df2}) = {t.F:.3g}, p = {t.p_value:.3g}: "
                         f"extra parameter(s) {verdict}")
        return "\n".join(lines)


def compare_nested_models(gd, eta, cy_params, n_bounds=(0.0, 0.9)) -> ModelComparison:
    """Fit the simpler models on S_w and test each against the Carreau-Yasuda fit.

    ``cy_params`` = (eta0, eta_inf, lam, a, n) of the full fit.  The F-tests are
    approximate: the Sisko model is a limit, not an interior point, of the
    Carreau-Yasuda family, and a fit with a parameter on a bound has fewer
    effective parameters than five.
    """
    D = core.Data(gd, eta)
    e0, ei, lam, a, n = (float(v) for v in cy_params)
    full = _make("Carreau–Yasuda", {"eta0": e0, "eta_inf": ei, "lam": lam, "a": a, "n": n}, P_FULL, D,
                 core.cy_eta(D.gd, e0, ei, lam, a, n))
    pl_bounds = (n_bounds[0], 1.0)
    simple = [fit_newtonian(D), fit_power_law(D, pl_bounds), fit_sisko(D, pl_bounds), fit_cross(D, n_bounds), fit_carreau(D, n_bounds)]
    tests = [extra_sum_of_squares_test(mf.S_w, mf.p, full.S_w, P_FULL, D.m, reduced=mf.name) for mf in simple]
    return ModelComparison(simple + [full], tests)
