"""Goodness-of-fit statistics and the comparison with simpler models."""
import numpy as np

import cyfit
from cyfit import compare_nested_models, fit_carreau_yasuda, goodness_of_fit, synthetic_data
from cyfit.metrics import extra_sum_of_squares_test, information_criteria


def test_statistics_match_their_definitions() -> None:
    gd, eta = synthetic_data(noise=0.02, seed=1)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    g = fit.gof
    r = fit(fit.data.gd) / fit.data.eta - 1
    m = r.size
    assert np.isclose(g.S_w, r @ r) and np.isclose(g.S_w, fit.S, rtol=1e-9)
    assert np.isclose(g.rms_relative, np.sqrt(g.S_w / m)) and np.isclose(g.residual_std_error, np.sqrt(g.S_w / (m - 5)))
    assert np.isclose(g.aic, m * np.log(g.S_w / m) + 10) and np.isclose(g.bic, m * np.log(g.S_w / m) + 5 * np.log(m))
    assert np.isclose(g.aicc, g.aic + 60 / (m - 6))
    assert 0.999 < g.adjusted_r_squared_log < g.r_squared_log < 1
    assert abs(g.residual_std_error - 0.02) < 0.006          # recovers the 2 % noise
    assert information_criteria(0.0, 10, 2)[0] == float("-inf")


def test_exact_data_give_a_perfect_fit() -> None:
    gd, eta = synthetic_data(noise=0.0)
    g = goodness_of_fit(gd, eta, eta, p=5)
    assert g.S_w == 0 and g.r_squared_log == 1.0


def test_full_model_is_justified_for_data_that_show_both_plateaus() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=1e-3, lam=1.0, a=1.2, n=0.3, noise=0.02, seed=2)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    cmp = fit.compare_models()
    assert cmp.lowest_aicc.name == "Carreau–Yasuda"
    assert all(t.extra_parameters_justified for t in cmp.tests)
    S = {mf.name: mf.S_w for mf in cmp.models}
    assert S["Newtonian"] > S["Power law"] > S["Sisko (λ → ∞)"] > S["Carreau–Yasuda"]
    assert S["Carreau (a = 2)"] >= S["Carreau–Yasuda"] * (1 - 1e-9) and S["Cross (a = 1 − n)"] >= S["Carreau–Yasuda"] * (1 - 1e-9)


def test_carreau_data_do_not_justify_the_yasuda_exponent() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=1e-3, lam=1.0, a=2.0, n=0.3, noise=0.02, seed=5)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    cmp = compare_nested_models(gd, eta, fit.params)
    t = {x.reduced: x for x in cmp.tests}
    assert not t["Carreau (a = 2)"].extra_parameters_justified
    assert t["Sisko (λ → ∞)"].extra_parameters_justified and t["Power law"].extra_parameters_justified


def test_power_law_data_are_recognised() -> None:
    gd = np.geomspace(1.0, 1e3, 25)
    eta = 5.0 * gd ** (0.4 - 1.0) * (1 + 0.02 * np.random.default_rng(0).standard_normal(25))
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    cmp = fit.compare_models()
    pl = next(mf for mf in cmp.models if mf.name == "Power law")
    assert abs(pl.parameters["n"] - 0.4) < 0.02 and abs(pl.parameters["K"] - 5.0) < 0.3
    t = {x.reduced: x for x in cmp.tests}
    assert not t["Power law"].extra_parameters_justified and t["Newtonian"].extra_parameters_justified
    assert cmp.lowest_aicc.name in ("Power law", "Sisko (λ → ∞)")
    assert "lowest AICc" in cmp.table()


def test_f_test_handles_degenerate_input() -> None:
    assert np.isnan(extra_sum_of_squares_test(1.0, 2, 0.0, 5, 20).F)
    t = extra_sum_of_squares_test(1.0, 4, 1.0, 5, 20)
    assert t.F == 0.0 and t.p_value == 1.0
    assert cyfit.GoodnessOfFit is not None
