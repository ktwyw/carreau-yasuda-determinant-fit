import numpy as np
import pytest

import cyfit
from cyfit import Data, cy_eta, determinant, fit_cy, scan_lambda, synthetic_data

TRUE = dict(eta0=1.0, etainf=1e-3, lam=1.0, a=2.0, n=0.3)


def _p(d):
    return np.array([d["eta0"], d["etainf"], d["lam"], d["a"], d["n"]])


def test_exact_data_are_recovered_without_starting_values() -> None:
    gd, eta = synthetic_data(**TRUE, noise=0.0)
    f = fit_cy(gd, eta, log_polish=False)["fit_w"]
    assert np.allclose(_p(f)[[0, 2, 3, 4]], _p(TRUE)[[0, 2, 3, 4]], rtol=1e-6)
    assert abs(f["etainf"] - TRUE["etainf"]) < 1e-8
    assert f["S"] < 1e-20


def test_identity_F_equals_detG_times_sum_qr() -> None:
    gd, eta = synthetic_data(**TRUE, noise=0.02, seed=3)
    D = Data(gd, eta)
    rng = np.random.default_rng(0)
    L = rng.uniform(*D.lam_window(), 2000)
    A = rng.uniform(0.3, 4.0, 2000)
    N = rng.uniform(0.0, 0.9, 2000)
    F, _, _, _, _, Fid = determinant(D, L, A, N, branch="unc")
    ok = np.isfinite(F) & np.isfinite(Fid)
    assert ok.sum() > 1900
    assert np.max(np.abs(F[ok] - Fid[ok])) < 1e-10


def test_sign_of_F_follows_slope_of_profiled_residual() -> None:
    gd, eta = synthetic_data(**TRUE, noise=0.01, seed=1)
    D = Data(gd, eta)
    L = np.linspace(*D.lam_window(), 3001)
    F, S, *_ = determinant(D, L, TRUE["a"], TRUE["n"])
    dS = np.gradient(S, L)
    big = np.abs(dS) > 1e-6 * np.abs(dS).max()
    assert np.mean(np.sign(F[big]) == np.sign(dS[big])) > 0.999


def test_root_of_F_is_the_minimum_of_the_profiled_residual() -> None:
    gd, eta = synthetic_data(**TRUE, noise=0.01, seed=2)
    D = Data(gd, eta)
    L = np.linspace(*D.lam_window(), 4001)
    S, *_ = scan_lambda(D, TRUE["a"], np.array([TRUE["n"]]), L)
    lnl, Sroot, *_ = cyfit.root_lambda(D, np.array([TRUE["a"]]), np.array([TRUE["n"]]), L, S)
    assert Sroot[0] <= S.min() * (1 + 1e-12)
    F = determinant(D, lnl, TRUE["a"], TRUE["n"])[0]
    assert abs(F) < 1e-10


def test_power_law_data_have_no_interior_root() -> None:
    # pure power law (Sisko limit): the profiled residual decreases towards lam -> infinity
    gd = np.geomspace(1.0, 1e3, 25)
    eta = 0.01 + 5.0 * gd ** (0.4 - 1.0)
    D = Data(gd, eta)
    L = np.linspace(*D.lam_window(), 401)
    S, *_ = scan_lambda(D, 2.0, np.array([0.4]), L)
    _, _, _, _, flag, _ = cyfit.root_lambda(D, np.array([2.0]), np.array([0.4]), L, S)
    assert flag[0] == 1


def test_edge_branch_eta_inf_zero_is_exact() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=0.0, lam=1.0, a=1.5, n=0.2, noise=0.0)
    f = fit_cy(gd, eta, log_polish=False)["fit_w"]
    assert f["etainf"] < 1e-8
    assert abs(f["n"] - 0.2) < 1e-5 and abs(f["a"] - 1.5) < 1e-4


def test_start_free_matches_bounded_least_squares_from_the_truth() -> None:
    gd, eta = synthetic_data(**TRUE, noise=0.02, seed=5)
    R = fit_cy(gd, eta, log_polish=False)
    _, S_lm = cyfit.lm_fit(R["D"], _p(TRUE))
    assert R["fit_w"]["S"] <= S_lm * (1 + 1e-6)


def test_newtonian_limit_of_the_flow_rate() -> None:
    # for n = 1 the fluid is Newtonian and 4Q/(pi R^3) = tau_w / eta0
    P = np.array([[2.0, 0.0, 1.0, 2.0, 1.0]])
    tau = np.array([0.1, 1.0, 10.0])
    assert np.allclose(cyfit.apparent_shear_rate(P, tau)[0], tau / 2.0, rtol=1e-3)


def test_thresholds_increase_with_profiled_parameters() -> None:
    assert cyfit.thresholds(1.0, 30, 1) < cyfit.thresholds(1.0, 30, 2) < cyfit.thresholds(1.0, 30, 5)


@pytest.mark.parametrize("window", [(1e-1, 1e1), (1e-3, 1e3)])
def test_result_does_not_depend_on_the_lambda_window(window) -> None:
    gd, eta = synthetic_data(**TRUE, noise=0.01, seed=7)
    S0 = fit_cy(gd, eta, log_polish=False)["fit_w"]["S"]
    S1 = fit_cy(gd, eta, log_polish=False, window=window)["fit_w"]["S"]
    assert abs(S1 / S0 - 1) < 1e-8
