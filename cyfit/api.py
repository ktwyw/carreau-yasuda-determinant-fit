"""High-level interface: one call fits a flow curve and returns a result object."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from . import core, metrics

PARAMS = ("eta0", "etainf", "lam", "a", "n")
LABELS = {"eta0": "eta_0", "etainf": "eta_inf", "lam": "lambda", "a": "a", "n": "n"}


@dataclass
class Diagnostics:
    """Residual diagnostics of a fit (relative residuals r_i = eta_model/eta_i - 1)."""

    residuals: np.ndarray
    rms: float
    max_abs: float
    runs: int
    runs_expected: float
    runs_p_value: float
    lag1_autocorrelation: float
    durbin_watson: float

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "residuals"}
        d["residuals"] = self.residuals.tolist()
        return d


def residual_diagnostics(r: np.ndarray) -> Diagnostics:
    """Runs test (Wald-Wolfowitz), lag-one autocorrelation and Durbin-Watson statistic."""
    r = np.asarray(r, float)
    s = np.sign(r)
    s = s[s != 0]
    npos, nneg = int(np.sum(s > 0)), int(np.sum(s < 0))
    N = npos + nneg
    runs = 1 + int(np.sum(s[1:] != s[:-1])) if N else 0
    if npos and nneg:
        mu = 2 * npos * nneg / N + 1
        var = 2 * npos * nneg * (2 * npos * nneg - N) / (N ** 2 * (N - 1))
        p = float(2 * norm.sf(abs(runs - mu) / np.sqrt(var))) if var > 0 else float("nan")
    else:
        mu, p = float("nan"), float("nan")
    rc = r - r.mean()
    lag1 = float(np.sum(rc[1:] * rc[:-1]) / np.sum(rc ** 2)) if np.any(rc) else float("nan")
    return Diagnostics(residuals=r, rms=float(np.sqrt(np.mean(r ** 2))), max_abs=float(np.abs(r).max()),
                       runs=runs, runs_expected=float(mu), runs_p_value=p, lag1_autocorrelation=lag1,
                       durbin_watson=float(np.sum(np.diff(r) ** 2) / np.sum(r ** 2)) if np.any(r) else float("nan"))


@dataclass
class CYFit:
    """Result of :func:`fit_carreau_yasuda`.  Calling it evaluates the fitted viscosity."""

    eta0: float
    etainf: float
    lam: float
    a: float
    n: float
    S: float
    m: int
    a_bounds: tuple
    n_bounds: tuple
    at_bound: dict
    eta_inf_active: bool
    no_interior_root: bool
    fit_log: dict | None
    diagnostics: Diagnostics
    raw: dict = field(repr=False)

    def __call__(self, gd):
        return core.cy_eta(gd, self.eta0, self.etainf, self.lam, self.a, self.n)

    @property
    def params(self) -> np.ndarray:
        return np.array([self.eta0, self.etainf, self.lam, self.a, self.n])

    @property
    def data(self) -> core.Data:
        return self.raw["D"]

    @property
    def gof(self) -> "metrics.GoodnessOfFit":
        """Goodness-of-fit statistics of the fitted curve (see cyfit.metrics)."""
        D = self.data
        return metrics.goodness_of_fit(D.gd, D.eta, self(D.gd), p=5)

    def compare_models(self) -> "metrics.ModelComparison":
        """Newtonian, power-law, Sisko, Cross and Carreau fits to the same data, each tested against this fit."""
        D = self.data
        return metrics.compare_nested_models(D.gd, D.eta, self.params, self.n_bounds)

    def threshold(self, p: int = 1, level: float = 0.95) -> float:
        """Likelihood-ratio bound on S_w for p profiled parameters."""
        return float(core.thresholds(self.raw["S_min"], self.m, p, level=level))

    def profile_intervals(self, level: float = 0.95, which=PARAMS) -> dict:
        """Exact one-parameter profile intervals; None marks an end that is open up to the search bound."""
        fw = {k: getattr(self, k) for k in PARAMS}
        fw["S"] = self.S
        thr = self.threshold(1, level)
        out = {}
        for k in which:
            lo, hi, olo, ohi, _ = core.profile_interval(self.data, k, fw, thr, self.a_bounds, self.n_bounds)
            out[k] = (lo, hi)
        return out

    def bound_dependence(self, intervals: dict | None = None, level: float = 0.95) -> dict:
        """Whether each finite end of the profile intervals moves when the search bounds are widened.

        True means that the end is set by the search bounds of the other parameters
        (lower bound of a halved and upper bound doubled, n up to 0.999, lam window one decade wider at each end), not by the data;
        open ends are reported as False.  ``intervals`` from profile_intervals(level)
        are reused if given.
        """
        fw = {k: getattr(self, k) for k in PARAMS}
        fw["S"] = self.S
        iv = intervals if intervals is not None else self.profile_intervals(level)
        thr = self.threshold(1, level)
        return {k: core.bound_dependence(self.data, k, fw, thr, iv[k], self.a_bounds, self.n_bounds) for k in iv}

    def wald_intervals(self, level: float = 0.95) -> dict:
        """Linearized (Wald) intervals, for comparison with the profile intervals (nan where undefined)."""
        fw = {k: getattr(self, k) for k in PARAMS}
        try:
            _, _, ci, _ = core.wald_intervals(self.data, fw, level)
        except np.linalg.LinAlgError:      # singular Jacobian, or the fitted n on its bound n = 0
            return {k: (float("nan"), float("nan")) for k in PARAMS}
        return {k: (float(ci[i, 0]), float(ci[i, 1])) for i, k in enumerate(PARAMS)}

    def identifiability_map(self) -> dict:
        """The residual profiled over (lambda, eta0, eta_inf) on the (a, n) grid."""
        R = self.raw
        return dict(a=R["a_grid"], n=R["n_grid"], S=R["Smap"], no_interior_root=R["flag_map"] != 0,
                    S_min=float(R["S_min"]), threshold_joint=self.threshold(2))

    def flow_rate(self, tau_w) -> np.ndarray:
        """Apparent wall shear rate 4Q/(pi R^3) of tube flow at wall shear stresses tau_w."""
        return core.apparent_shear_rate(self.params[None, :], np.atleast_1d(tau_w))[0]

    def summary(self) -> str:
        lines = [f"Carreau-Yasuda fit (no starting values, relative least squares), m = {self.m} points",
                 f"  eta0    = {self.eta0:.6g}",
                 f"  eta_inf = {self.etainf:.6g}" + ("   (constraint eta_inf >= 0 active)" if self.eta_inf_active else ""),
                 f"  lambda  = {self.lam:.6g}",
                 f"  a       = {self.a:.6g}",
                 f"  n       = {self.n:.6g}",
                 f"  S_w     = {self.S:.6g}"]
        flags = [k for k, v in self.at_bound.items() if v]
        if flags:
            lines.append("  at a search bound: " + ", ".join(flags) + " (treat as not identified)")
        if self.no_interior_root:
            lines.append("  the lowest node of the map has no interior root: the power-law limit fits at least as well;\n"
                         "  treat eta0 and lambda as not identified")
        if self.S <= 1e-20 * self.m:
            lines.append("  note: the data are fitted to rounding error (noise-free data), so the map and intervals\n"
                         "  carry no information about uncertainty")
        d = self.diagnostics
        lines.append(f"  residuals: rms {100 * d.rms:.2f}%, max {100 * d.max_abs:.2f}%, runs {d.runs} "
                     f"(expected {d.runs_expected:.1f}, p = {d.runs_p_value:.2g}), Durbin-Watson {d.durbin_watson:.2f}")
        if self.fit_log:
            fl = self.fit_log
            lines.append(f"  log polish: eta0 {fl['eta0']:.6g}, eta_inf {fl['etainf']:.6g}, lambda {fl['lam']:.6g}, "
                         f"a {fl['a']:.6g}, n {fl['n']:.6g} (S_log = {fl['S_log']:.6g})")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        from . import __version__
        return dict(software=f"cyfit {__version__}", method="consistency-determinant fit without starting values", eta0=self.eta0, eta_inf=self.etainf,
                    lam=self.lam, a=self.a, n=self.n, S_w=self.S, m=self.m, a_bounds=list(self.a_bounds),
                    n_bounds=list(self.n_bounds), at_bound=self.at_bound, eta_inf_active=self.eta_inf_active,
                    no_interior_root=self.no_interior_root, fit_log=self.fit_log,
                    diagnostics=self.diagnostics.as_dict(),
                    goodness_of_fit={k: v for k, v in self.gof.as_dict().items() if k != "relative_residuals"})


def fit_carreau_yasuda(gd, eta, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), grid=(41, 46, 161),
                       log_polish: bool = True, window=(1e-2, 1e2)) -> CYFit:
    """Least-squares fit of the Carreau-Yasuda model without starting values.

    Inputs are the data (shear rate, viscosity) and bounds on the exponents a and n.
    ``grid`` = (number of a values, number of n values, number of lambda values).
    """
    na, nn, nlam = grid
    R = core.fit_cy(gd, eta, a_bounds=a_bounds, n_bounds=n_bounds, na=na, nn=nn, nlam=nlam,
                    log_polish=log_polish, window=window)
    fw = R["fit_w"]
    D = R["D"]
    p = np.array([fw["eta0"], fw["etainf"], fw["lam"], fw["a"], fw["n"]])
    diag = residual_diagnostics(core.cy_eta(D.gd, *p) / D.eta - 1.0)
    fl = None
    if log_polish:
        fl = {k: float(v) if not isinstance(v, (bool, np.bool_)) else bool(v) for k, v in R["fit_log"].items()}
    return CYFit(eta0=float(fw["eta0"]), etainf=float(fw["etainf"]), lam=float(fw["lam"]), a=float(fw["a"]),
                 n=float(fw["n"]), S=float(fw["S"]), m=int(D.m), a_bounds=tuple(a_bounds), n_bounds=tuple(n_bounds),
                 at_bound=dict(lam=bool(fw["at_lam_bound"]), a=bool(fw["at_a_bound"]), n=bool(fw["at_n_bound"])),
                 eta_inf_active=bool(fw["eta_inf_active"]),
                 no_interior_root=bool(not R["any_interior"] or R["global_best_is_edge"]),
                 fit_log=fl, diagnostics=diag, raw=R)
