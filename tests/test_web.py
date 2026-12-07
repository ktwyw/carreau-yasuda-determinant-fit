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
    k = np.arange(41)
    g2 = 0.01 * 10 ** (k / 8)
    e2 = 1e4 * (1 + g2 ** 1.5) ** ((0.2 - 1) / 1.5) * (1 + 0.02 * np.sin(7 * k))
    script = tmp_path / "edge.js"
    script.write_text(_core() + f"""
const R = CY.fit({json.dumps(gd.tolist())}, {json.dumps(eta.tolist())});
const iv = CY.profileInterval(R, "etainf");
const E = CY.fit({json.dumps(g0.tolist())}, {json.dumps(e0.tolist())}, {{grid: [11, 11, 81]}});
const R2 = CY.fit({json.dumps(g2.tolist())}, {json.dumps(e2.tolist())});
const iv2 = CY.profileInterval(R2, "etainf");
console.log(JSON.stringify({{etainf: R.etainf, lo: iv.lo, hi: iv.hi, Smin: E.Smin, exact: E.exact, t: CY.tQuantile(0.995, 1),
  etainf2: R2.etainf, lo2: iv2.lo, hi2: iv2.hi}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    lo, hi = fit.profile_intervals(which=("etainf",))["etainf"]
    assert out["etainf"] == 0 and out["lo"] == 0 and lo == 0.0
    assert abs(out["hi"] / hi - 1) < 1e-4
    assert out["Smin"] > 0 and out["exact"] is True
    assert abs(out["t"] - 63.6567) < 1e-3
    lo2, hi2 = fit_carreau_yasuda(g2, e2, log_polish=False).profile_intervals(which=("etainf",))["etainf"]
    assert out["etainf2"] > 0 and out["lo2"] == 0 and lo2 == 0.0 and abs(out["hi2"] / hi2 - 1) < 1e-4


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_map_of_exact_newtonian_data_is_finite(tmp_path: Path) -> None:
    gd = np.geomspace(0.01, 100, 20)
    script = tmp_path / "newt.js"
    script.write_text(_core() + f"""
const R = CY.fit({json.dumps(gd.tolist())}, {json.dumps([5.0] * 20)}, {{grid: [11, 11, 81]}});
const Z = R.Smap.flatMap(r => Array.from(r)).map(v => Math.log10(Math.max(v, R.Smin) / R.Smin));
console.log(JSON.stringify({{Smin: R.Smin, finite: Z.every(Number.isFinite)}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    assert out["Smin"] > 0 and out["finite"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_profile_boundary_clamping_matches_python(tmp_path: Path) -> None:
    gd, eta = synthetic_data(eta0=100.0, etainf=0.1, lam=1.0, a=2.85, n=0.3, gd_min=0.05, decades=4.0,
                             points_per_decade=6, noise=0.04, seed=7)
    script = tmp_path / "bound.js"
    script.write_text(_core() + f"""
const R = CY.fit({json.dumps(gd.tolist())}, {json.dumps(eta.tolist())});
const iv = CY.profileInterval(R, "a");
console.log(JSON.stringify({{a: R.a, lo: iv.lo, hi: iv.hi}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    fit = fit_carreau_yasuda(gd, eta, log_polish=False)
    lo, hi = fit.profile_intervals(which=("a",))["a"]
    assert out["hi"] is not None and hi is not None
    assert abs(out["hi"] - hi) < 1e-4 and abs(out["lo"] - lo) < 1e-4


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_javascript_eta0_etainf_grid_start_and_flat_corner_match_python(tmp_path: Path) -> None:
    gd_b = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    eta_b = [64.5, 44.7, 26.4, 17.1, 13.0, 8.39, 6.26, 5.17, 4.18, 3.69, 3.54, 3.24]
    gd_s = np.geomspace(1.0, 1e3, 25).tolist()
    eta_s = (0.05 + 5.0 * np.asarray(gd_s) ** (0.35 - 1.0)).tolist()
    script = tmp_path / "visc_and_corner.js"
    script.write_text(_core() + f"""
const RB = CY.fit({json.dumps(gd_b)}, {json.dumps(eta_b)});
const iv0 = CY.profileInterval(RB, "eta0");
const ivi = CY.profileInterval(RB, "etainf");
const RS = CY.fit({json.dumps(gd_s)}, {json.dumps(eta_s)});
console.log(JSON.stringify({{
  eta0: [iv0.lo, iv0.hi, iv0.loLimited, iv0.hiLimited],
  etainf: [ivi.lo, ivi.hi, ivi.loLimited, ivi.hiLimited],
  siskoLamBound: RS.atBound.lam,
  siskoLam: RS.lam,
}}));
""", encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    fb = fit_carreau_yasuda(gd_b, eta_b, log_polish=False)
    iv_py = fb.profile_intervals(which=("eta0", "etainf"))
    dep_py = fb.bound_dependence(iv_py)
    for k in ("eta0", "etainf"):
        assert abs(out[k][0] / iv_py[k][0] - 1) < 1e-3
        assert abs(out[k][1] / iv_py[k][1] - 1) < 1e-3
        assert tuple(out[k][2:]) == dep_py[k]
    assert out["siskoLamBound"] is True
    assert abs(out["siskoLam"] / (1e2 / min(gd_s)) - 1.0) < 1e-8
