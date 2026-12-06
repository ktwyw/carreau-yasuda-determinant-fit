import numpy as np

from cyfit import fit_carreau_yasuda, residual_diagnostics, synthetic_data


def test_fit_object_evaluates_and_summarises() -> None:
    gd, eta = synthetic_data(noise=0.01, seed=1)
    fit = fit_carreau_yasuda(gd, eta)
    assert np.allclose(fit(gd), fit.params[1] + (fit.params[0] - fit.params[1])
                       * (1 + (fit.lam * gd) ** fit.a) ** ((fit.n - 1) / fit.a))
    text = fit.summary()
    assert "eta0" in text and "Durbin-Watson" in text
    d = fit.to_dict()
    assert d["m"] == gd.size and len(d["diagnostics"]["residuals"]) == gd.size


def test_profile_intervals_contain_the_truth_for_good_data() -> None:
    gd, eta = synthetic_data(eta0=1.0, etainf=1e-3, lam=1.0, a=2.0, n=0.3, noise=0.01, seed=11)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    iv = fit.profile_intervals(which=("lam", "a", "n"))
    for k, true in (("lam", 1.0), ("a", 2.0), ("n", 0.3)):
        lo, hi = iv[k]
        assert lo is not None and hi is not None and lo < true < hi


def test_narrow_window_flags_unbounded_parameters() -> None:
    # data that stop well before the zero-shear plateau cannot bound eta0 from above
    gd, eta = synthetic_data(eta0=1.0, etainf=1e-3, lam=1.0, a=2.0, n=0.3, gd_min=3.0, decades=2, noise=0.02, seed=4)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    lo, hi = fit.profile_intervals(which=("eta0",))["eta0"]
    assert hi is None or hi > 3.0


def test_runs_test_detects_correlated_residuals() -> None:
    x = np.linspace(0, 4 * np.pi, 60)
    smooth = residual_diagnostics(0.05 * np.sin(x))
    noise = residual_diagnostics(np.random.default_rng(0).standard_normal(60))
    assert smooth.runs < noise.runs
    assert smooth.runs_p_value < 1e-3 < noise.runs_p_value
    assert smooth.durbin_watson < 0.5 < noise.durbin_watson
