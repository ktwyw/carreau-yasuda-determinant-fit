"""The browser app (web/carreau_yasuda_fit.html) uses a JavaScript port of the method.
This test runs its core in Node.js, when Node is installed, and compares it with the Python fit."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cyfit import fit_carreau_yasuda, synthetic_data

HTML = Path(__file__).resolve().parents[1] / "web" / "carreau_yasuda_fit.html"


def _core() -> str:
    text = HTML.read_text(encoding="utf-8")
    return text[text.index("/* CORE-BEGIN */"):text.index("/* CORE-END */")]


def test_app_contains_the_core() -> None:
    core = _core()
    for name in ("function solve(", "function fit(", "function profileInterval(", "function waldIntervals("):
        assert name in core


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_core_matches_python(tmp_path: Path) -> None:
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.0, n=0.3, gd_min=0.01, decades=5, noise=0.02, seed=3)
    script = tmp_path / "run.js"
    script.write_text(_core() + f"""
const R = CY.fit({json.dumps(gd.tolist())}, {json.dumps(eta.tolist())});
const iv = CY.profileInterval(R, "n");
const g = CY.goodness(R.D, Array.from(R.D.gd, x => CY.cyEta(x, R.params)), 5);
console.log(JSON.stringify({{p: R.params, S: R.S, n_lo: iv.lo, n_hi: iv.hi, n_dep: [iv.loLimited, iv.hiLimited],
  gof: [g.rms, g.s, g.r2, g.aicc, g.bic], models: CY.nestedModels(R).map(q => [q.S, q.aicc, q.test ? q.test.p : null])}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    assert abs(out["S"] / fit.S - 1) < 1e-8
    assert np.allclose(out["p"], fit.params, rtol=1e-4)
    lo, hi = fit.profile_intervals(which=("n",))["n"]
    assert abs(out["n_lo"] - lo) < 1e-6 and abs(out["n_hi"] - hi) < 1e-6
    assert tuple(out["n_dep"]) == fit.bound_dependence({"n": (lo, hi)})["n"]
    g = fit.gof
    assert np.allclose(out["gof"], [g.rms_relative, g.residual_std_error, g.r_squared_log, g.aicc, g.bic], rtol=1e-6)
    cmp = fit.compare_models()
    pv = {t.reduced: t.p_value for t in cmp.tests}
    for (S, aicc, p), mf in zip(out["models"], cmp.models):
        assert abs(S / mf.S_w - 1) < 1e-5 and abs(aicc - mf.aicc) < 1e-3
        if p is not None:
            assert abs(p - pv[mf.name]) < 1e-6 + 1e-4 * pv[mf.name]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_edge_cases_match_python(tmp_path: Path) -> None:
    # eta_inf on its constraint (closed interval [0, hi]), noise-free data, and the t quantile
    gd, eta = synthetic_data(eta0=1e4, etainf=0.0, lam=1.0, a=1.5, n=0.2, noise=0.02, seed=2)
    g0, e0 = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.0, n=0.3, noise=0.0)
    script = tmp_path / "edge.js"
    script.write_text(_core() + f"""
const R = CY.fit({json.dumps(gd.tolist())}, {json.dumps(eta.tolist())});
const iv = CY.profileInterval(R, "etainf");
const E = CY.fit({json.dumps(g0.tolist())}, {json.dumps(e0.tolist())}, {{grid: [11, 11, 81]}});
console.log(JSON.stringify({{etainf: R.etainf, lo: iv.lo, hi: iv.hi, Smin: E.Smin, exact: E.exact, t: CY.tQuantile(0.995, 1)}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    lo, hi = fit.profile_intervals(which=("etainf",))["etainf"]
    assert out["etainf"] == 0 and out["lo"] == 0 and lo == 0.0
    assert abs(out["hi"] / hi - 1) < 1e-4
    assert out["Smin"] > 0 and out["exact"] is True
    assert abs(out["t"] - 63.6567) < 1e-3
