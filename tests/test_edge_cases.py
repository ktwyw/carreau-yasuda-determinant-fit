"""Numerical edge cases and input checks (see the audit notes in the README)."""
import numpy as np
import pytest

import cyfit
from cyfit import Data, determinant, fit_cy, g_fun, psi_fun, synthetic_data


def test_shape_function_does_not_overflow_for_large_arguments() -> None:
    x, a, n = 1e80, 4.0, 0.3
    with np.errstate(over="raise", invalid="raise"):     # underflow inside logaddexp is harmless
        g, psi = g_fun(x, a, n), psi_fun(x, a, n)
    assert np.isclose(g, x ** (n - 1.0), rtol=1e-12)          # power-law asymptote
    assert np.isclose(psi, (n - 1.0) * g, rtol=1e-12)
    assert g_fun(0.0, a, n) == 1.0 and psi_fun(0.0, a, n) == 0.0


def test_shape_function_agrees_with_the_direct_formula() -> None:
    x = np.geomspace(1e-6, 1e6, 200)
    for a, n in ((0.3, 0.0), (2.0, 0.3), (4.0, 0.9)):
        u = x ** a
        assert np.allclose(g_fun(x, a, n), (1 + u) ** ((n - 1) / a), rtol=1e-13)
        assert np.allclose(psi_fun(x, a, n), (n - 1) * u * (1 + u) ** ((n - 1) / a - 1), rtol=1e-12)


def test_newtonian_data_give_a_non_negative_residual() -> None:
    gd = np.geomspace(0.1, 100, 20)
    R = fit_cy(gd, np.full(gd.size, 10.0), log_polish=False)
    assert R["S_min"] >= 0 and np.all(R["Smap"] >= 0)
    assert cyfit.thresholds(R["S_min"], 20, 1) >= 0


def test_determinant_vanishes_on_the_newtonian_edge() -> None:
    # slightly shear-thickening data: at most nodes the optimum is the Newtonian edge Delta = 0
    gd = np.geomspace(0.1, 100, 20)
    eta = 10.0 * gd ** 0.02
    D = Data(gd, eta)
    L = np.linspace(*D.lam_window(), 201)
    x = np.exp(L)[:, None] * D.gd
    newt = cyfit.core._linsolve(D, g_fun(x, 2.0, 0.3) / D.eta)[-1]
    assert newt.any()
    F = determinant(D, L, 2.0, 0.3)[0]
    assert np.all(F[newt] == 0.0)


def test_log_polish_stays_admissible() -> None:
    gd = np.geomspace(0.1, 100, 20)
    eta = 10.0 * gd ** 0.02 * (1 + 0.01 * np.random.default_rng(0).standard_normal(20))
    fl = fit_cy(gd, eta)["fit_log"]
    assert fl["etainf"] >= 0 and fl["eta0"] >= fl["etainf"]


def test_flow_rate_refuses_wall_stresses_outside_the_grid() -> None:
    # n = 0 and eta_inf = 0: the stress saturates at eta0 / lam, so larger wall stresses are not reached
    P = np.array([[1.0, 0.0, 1.0, 2.0, 0.0]])
    with pytest.raises(ValueError, match="outside the range"):
        cyfit.apparent_shear_rate(P, np.array([0.5, 2.0]))
    with pytest.raises(ValueError, match="outside the range"):
        cyfit.wall_shear_rate(P, np.array([2.0]))
    assert np.all(np.isfinite(cyfit.apparent_shear_rate(P, np.array([0.1, 0.5]))))


def test_power_law_limit_of_the_flow_rate() -> None:
    # eta = K gd^(n-1) far above 1/lam (eta_inf = 0): 4Q/(pi R^3) = 4n/(3n+1) gd_w
    K, n = 1.0, 0.4
    P = np.array([[1e8, 0.0, 1e8 ** (1 / (1 - n)), 2.0, n]])      # K = eta0 lam^(n-1) = 1
    gw = np.geomspace(1e2, 1e5, 5)
    tau = K * gw ** n
    q = cyfit.apparent_shear_rate(P, tau)[0]
    assert np.allclose(q, 4 * n / (3 * n + 1) * gw, rtol=1e-3)


@pytest.mark.parametrize("gd, eta, msg", [
    ([1, 2, 3, 4, 5, 6], [1, 2, 3], "differ in length"),
    ([1, 2, 3, 4, 5, np.nan], [6, 5, 4, 3, 2, 1], "finite"),
    ([0, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1], "positive"),
    ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], "at least 6 points"),
    ([1, 1, 2, 2, 3, 3], [6, 5.9, 4, 4.1, 2, 2.1], "distinct shear rates"),
])
def test_invalid_data_are_rejected(gd, eta, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        Data(gd, eta)


def test_confidence_bounds_need_more_points_than_parameters() -> None:
    with pytest.raises(ValueError):
        cyfit.thresholds(1.0, 5, 1)


def test_ends_of_well_determined_intervals_do_not_depend_on_the_bounds() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=1e-3, lam=1.0, a=2.0, n=0.3, noise=0.01, seed=11)
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    iv = fit.profile_intervals(which=("lam", "n"))
    dep = fit.bound_dependence(iv)
    assert dep == {"lam": (False, False), "n": (False, False)}


def test_profile_end_lies_on_the_bound() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=1e-3, lam=1.0, a=2.0, n=0.3, noise=0.02, seed=3)
    R = fit_cy(gd, eta, log_polish=False)
    D, fw = R["D"], dict(R["fit_w"])
    thr = cyfit.thresholds(R["S_min"], D.m, 1)
    lo, hi, *_ = cyfit.profile_interval(D, "n", fw, thr)
    for v in (lo, hi):
        S = cyfit.profile_value_global(D, "n", v, cyfit._th_from_fit("n", fw))[0]
        assert abs(S / thr - 1) < 1e-4


def test_flow_rate_widens_the_grid_instead_of_clamping() -> None:
    # power law far below the default shear-rate grid: 4Q/(pi R^3) = 4n/(3n+1) gd_w
    n = 0.4
    P = np.array([[1e30, 0.0, 1e30 ** (1 / (1 - n)), 2.0, n]])     # K = eta0 lam^(n-1) = 1
    gw = np.array([1e-20, 1e-16])
    q = cyfit.apparent_shear_rate(P, gw ** n)[0]
    assert np.allclose(q, 4 * n / (3 * n + 1) * gw, rtol=1e-3)
    assert np.allclose(cyfit.wall_shear_rate(P, gw ** n)[0], gw, rtol=1e-3)


def test_map_minima_finds_separate_basins() -> None:
    S = np.array([[3.0, 2.0, 3.0, 4.0], [3.0, 2.5, 3.0, 1.0], [5.0, 4.0, 3.0, 2.0]])
    ok = np.ones_like(S, bool)
    assert cyfit.map_minima(S, ok) == [(1, 3), (0, 1)]
    ok[1, 3] = False                       # without that node its neighbors compete
    assert cyfit.map_minima(S, ok)[0] == (0, 1)


def test_refinement_from_several_basins_is_never_worse() -> None:
    # blood-like data that start at the transition: two basins of nearly equal depth
    rng = np.random.default_rng([84, 10, 50, 11])
    gd = np.logspace(0, 3, 25)
    eta = cyfit.cy_eta(gd, 1.0, 3.03 / 89.8, 1.0, 2.15, 0.339) * (1 + 0.05 * rng.standard_normal(25))
    one = fit_cy(gd, eta, na=25, nn=19, nlam=121, log_polish=False, n_refine=1)["fit_w"]["S"]
    five = fit_cy(gd, eta, na=25, nn=19, nlam=121, log_polish=False, n_refine=5)["fit_w"]["S"]
    assert five < one * 0.99


def test_linearized_intervals_are_undefined_on_the_bound_n_zero() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=0.0, lam=1.0, a=2.0, n=0.0, decades=3, noise=0.0)
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    assert fit.n < 1e-9
    assert all(np.isnan(v[0]) for v in fit.wald_intervals().values())


def test_eta_inf_interval_on_the_constraint_is_closed() -> None:
    # data without a high-shear plateau: the fit lies on eta_inf = 0; the lower end of the
    # eta_inf interval is the constraint and the upper end is finite (version 1.0.1)
    gd, eta = synthetic_data(eta0=1e4, etainf=0.0, lam=1.0, a=1.5, n=0.2, noise=0.02, seed=2)
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    assert fit.etainf == 0.0
    lo, hi = fit.profile_intervals(which=("etainf",))["etainf"]
    assert lo == 0.0 and hi is not None and 0.02 < hi < 0.04
    S = cyfit.profile_value_global(fit.data, "etainf", hi * 1.05, cyfit._th_from_fit("etainf", {k: getattr(fit, k) for k in ("eta0", "etainf", "lam", "a", "n")}),
                                   fit.a_bounds, fit.n_bounds)[0]
    assert S > fit.threshold(1)                     # just beyond the end, the residual exceeds the bound


def test_noise_free_data_give_a_positive_minimum() -> None:
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.0, n=0.3, noise=0.0)
    R = fit_cy(gd, eta, na=11, nn=11, nlam=81, log_polish=False)
    assert R["S_min"] > 0 and R["fit_w"]["S"] < 1e-20


def test_durbin_watson_of_zero_residuals_is_nan_without_warning() -> None:
    with np.errstate(all="raise"):
        d = cyfit.residual_diagnostics(np.zeros(10))
    assert np.isnan(d.durbin_watson)


@pytest.mark.parametrize("kw", [dict(a_bounds=(0.0, 4.0)), dict(a_bounds=(4.0, 0.3)), dict(n_bounds=(-0.1, 0.9)),
                                dict(n_bounds=(0.0, 1.0)), dict(n_bounds=(0.9995, 0.9999)), dict(na=1), dict(nlam=2), dict(window=(1e2, 1e-2))])
def test_invalid_search_settings_are_rejected(kw) -> None:
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.0, n=0.3, noise=0.01, seed=1)
    with pytest.raises(ValueError):
        fit_cy(gd, eta, **kw)


def test_flow_rate_rejects_non_positive_wall_stress() -> None:
    with pytest.raises(ValueError, match="positive"):
        cyfit.apparent_shear_rate([[100.0, 0.1, 1.0, 2.0, 0.3]], [0.0, 1.0])


def test_eta_inf_interval_reaching_the_constraint_is_closed() -> None:
    # fitted eta_inf > 0, but the data do not exclude eta_inf = 0: the lower end is the
    # constraint, not an open end (version 1.0.2)
    k = np.arange(41)
    gd = 0.01 * 10 ** (k / 8)
    eta = 1e4 * (1 + gd ** 1.5) ** ((0.2 - 1) / 1.5) * (1 + 0.02 * np.sin(7 * k))
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    assert fit.etainf > 0
    lo, hi = fit.profile_intervals(which=("etainf",))["etainf"]
    assert lo == 0.0 and hi is not None and hi > fit.etainf


def test_eta_inf_interval_of_a_fit_just_above_the_constraint() -> None:
    # a fitted eta_inf within rounding of zero is treated like the constraint itself: closed
    # lower end at 0 and the same upper end as for eta_inf = 0 (version 1.0.2)
    gd, eta = synthetic_data(eta0=1e4, etainf=0.0, lam=1.0, a=1.5, n=0.2, noise=0.02, seed=2)
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    fw = {k: getattr(fit, k) for k in ("eta0", "etainf", "lam", "a", "n")}
    thr = fit.threshold(1)
    lo0, hi0, *_ = cyfit.profile_interval(fit.data, "etainf", fw, thr, fit.a_bounds, fit.n_bounds)
    lo1, hi1, *_ = cyfit.profile_interval(fit.data, "etainf", dict(fw, etainf=1e-10), thr, fit.a_bounds, fit.n_bounds)
    assert lo0 == lo1 == 0.0 and hi0 is not None and abs(hi1 / hi0 - 1) < 1e-6


def test_profile_interval_checks_exact_bound_before_declaring_open() -> None:
    # Crossing lies inside [3.65, 4.0]: clamping the overshooting continuation step to a = 4.0
    # finds the closed upper end instead of falsely declaring the interval open (version 1.0.3)
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.85, n=0.3, gd_min=0.05, decades=4.0,
                             points_per_decade=6, noise=0.04, seed=7)
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    lo, hi = fit.profile_intervals(which=("a",))["a"]
    assert lo is not None and hi is not None and fit.a < hi < fit.a_bounds[1]
    fw = {k: getattr(fit, k) for k in ("eta0", "etainf", "lam", "a", "n")}
    S_at_hi = cyfit.profile_value_global(fit.data, "a", hi, cyfit._th_from_fit("a", fw), fit.a_bounds, fit.n_bounds)[0]
    assert abs(S_at_hi / fit.threshold(1) - 1) < 1e-4


def test_high_level_api_uses_positive_S_min_on_exact_newtonian_data() -> None:
    gd = np.geomspace(0.01, 100.0, 20)
    fit = cyfit.fit_carreau_yasuda(gd, np.full(gd.size, 10.0), grid=(11, 11, 81), log_polish=False)
    assert fit.threshold(1) > 0 and fit.threshold(2) > 0
    M = fit.identifiability_map()
    assert M["S_min"] > 0 and M["threshold_joint"] > M["S_min"]
    assert "noise-free data" in fit.summary()


def test_grid_start_supports_eta0_and_etainf() -> None:
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=1.5, n=0.25, gd_min=0.05, decades=4.0, noise=0.02, seed=4)
    D = Data(gd, eta)
    for which, v in (("eta0", 150.0), ("etainf", 0.2), ("etainf", 0.0)):
        th = cyfit.grid_start(D, which, v)
        assert th is not None and th.shape == (3,) and np.all(np.isfinite(th))
        lb, ub = cyfit._bounds(D, which, (0.3, 4.0), (0.0, 0.9))
        assert np.all(th >= np.array(lb) - 1e-12) and np.all(th <= np.array(ub) + 1e-12)


def test_flat_corner_without_interior_root_pins_to_lambda_bound() -> None:
    # Sisko / power-law data have no interior root: refinement must land reproducibly on the upper lambda bound
    gd = np.geomspace(1.0, 1e3, 25)
    eta = 0.05 + 5.0 * gd ** (0.35 - 1.0)
    fit = cyfit.fit_carreau_yasuda(gd, eta, log_polish=False)
    assert fit.no_interior_root
    assert fit.at_bound["lam"]
    assert abs(fit.lam / (1e2 / gd.min()) - 1.0) < 1e-10


def test_noise_free_summary_notes_uncertainty_warning() -> None:
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.0, n=0.3, noise=0.0)
    fit = cyfit.fit_carreau_yasuda(gd, eta, grid=(11, 11, 81), log_polish=False)
    assert "noise-free data" in fit.summary()
