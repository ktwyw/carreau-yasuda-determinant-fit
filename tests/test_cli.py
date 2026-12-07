import json
from pathlib import Path

import numpy as np
import pytest

from cyfit import synthetic_data
from cyfit.cli import main
from cyfit.data import read_csv


def test_cli_reads_header_csv_and_writes_json(tmp_path: Path) -> None:
    gd, eta = synthetic_data(noise=0.01, seed=1)
    p = tmp_path / "data.csv"
    p.write_text("shear_rate_1_s,viscosity_Pa_s\n" + "\n".join(f"{a},{b}" for a, b in zip(gd, eta)))
    out = tmp_path / "fit.json"
    assert main([str(p), "--json", str(out), "--intervals"]) == 0
    payload = json.loads(out.read_text())
    assert 0.25 < payload["n"] < 0.35
    assert "profile_intervals_95" in payload


def test_cli_writes_plot(tmp_path: Path) -> None:
    gd, eta = synthetic_data(noise=0.01, seed=2)
    p = tmp_path / "d.csv"
    p.write_text("\n".join(f"{a} {b}" for a, b in zip(gd, eta)))
    png = tmp_path / "fit.png"
    assert main([str(p), "--plot", str(png)]) == 0
    assert png.stat().st_size > 10_000


def test_read_csv_semicolon_decimal_comma_and_no_header(tmp_path: Path) -> None:
    p = tmp_path / "eu.csv"
    p.write_text("0,1;7,5\n1;6,1\n10;3,3\n100;1,4\n")
    gd, eta, labels = read_csv(p)
    assert np.allclose(gd, [0.1, 1, 10, 100]) and np.allclose(eta, [7.5, 6.1, 3.3, 1.4])
    assert labels == ("column 1", "column 2")


def test_read_csv_by_column_name(tmp_path: Path) -> None:
    p = tmp_path / "named.csv"
    p.write_text("T,viscosity,rate\n25,5.0,0.1\n25,4.0,1\n25,2.0,10\n")
    gd, eta, labels = read_csv(p, rate_col="rate", visc_col="viscosity")
    assert np.allclose(gd, [0.1, 1, 10]) and np.allclose(eta, [5, 4, 2])


def test_read_csv_quoted_fields(tmp_path: Path) -> None:
    p = tmp_path / "q.csv"
    p.write_text('"shear_rate","viscosity"\n' + "".join(f'"{g}","{10 / g}"\n' for g in (1, 2, 4, 8, 16, 32)))
    gd, eta, labels = read_csv(p)
    assert labels == ("shear_rate", "viscosity") and np.allclose(gd * eta, 10)


@pytest.mark.parametrize("text, kw, msg", [
    ("1,10\n2,nan\n3,8\n4,7\n5,6\n6,5\n", {}, "finite"),
    ("rate,visc\n1,10\n2,9\n3,8\n4,7\n5,6\n6,5\n", dict(rate_col="rate", visc_col="rate"), "different"),
    ("1,10\n2,9\n3,8\n4,7\n5,6\n6,5\n", dict(rate_col="rate"), "no header"),
    ("rate,visc\n1,10\n2,9\n3,8\n4,7\n5,6\n6,5\n", dict(visc_col="eta"), "No column"),
])
def test_read_csv_rejects_bad_input(tmp_path: Path, text, kw, msg) -> None:
    p = tmp_path / "bad.csv"
    p.write_text(text)
    with pytest.raises(ValueError, match=msg):
        read_csv(p, **kw)


def test_json_output_is_standard() -> None:
    from cyfit.cli import _finite
    out = json.dumps(_finite({"a": float("nan"), "b": [1.0, float("inf"), np.float64(2.0)], "c": np.int64(3)}), allow_nan=False)
    assert json.loads(out) == {"a": None, "b": [1.0, None, 2.0], "c": 3}


def test_cli_plot_on_exact_newtonian_data_and_missing_shear_rate_reporting(tmp_path: Path) -> None:
    # Exact Newtonian data must plot cleanly without ZeroDivisionError or contour warnings
    gd_n = np.geomspace(0.01, 100.0, 20)
    p_n = tmp_path / "newt.csv"
    p_n.write_text("rate,visc\n" + "\n".join(f"{g},10.0" for g in gd_n))
    png = tmp_path / "newt.png"
    assert main([str(p_n), "--plot", str(png)]) == 0
    assert png.stat().st_size > 10_000

    # Blood-like narrow window: lambda is bounded only from below -> shear_rate_needed_below = 1/lam_lo
    gd_b = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    eta_b = [64.5, 44.7, 26.4, 17.1, 13, 8.39, 6.26, 5.17, 4.18, 3.69, 3.54, 3.24]
    p_b = tmp_path / "blood.csv"
    p_b.write_text("rate,visc\n" + "\n".join(f"{g},{e}" for g, e in zip(gd_b, eta_b)))
    out_b = tmp_path / "blood.json"
    assert main([str(p_b), "--intervals", "--no-models", "--json", str(out_b)]) == 0
    pl = json.loads(out_b.read_text(encoding="utf-8"))
    lam_lo, lam_hi = pl["profile_intervals_95"]["lam"]
    assert lam_lo is not None and lam_hi is None
    assert pl["shear_rate_needed_below"] == pytest.approx(1.0 / lam_lo, rel=1e-9)


def test_read_csv_auto_selects_rate_and_viscosity_from_three_column_rheometer_csv(tmp_path: Path) -> None:
    p = tmp_path / "rheo.csv"
    p.write_text("shear_rate_1_s,shear_stress_Pa,viscosity_Pa_s\n"
                 "0.1,10,100\n1,50,50\n10,200,20\n100,800,8\n1000,3000,3\n10000,15000,1.5\n")
    gd, eta, labels = read_csv(p)
    assert labels == ("shear_rate_1_s", "viscosity_Pa_s")
    assert np.allclose(gd, [0.1, 1, 10, 100, 1000, 10000])
    assert np.allclose(eta, [100, 50, 20, 8, 3, 1.5])

    p_txt = tmp_path / "txtcol.csv"
    p_txt.write_text("sample,rate,visc\nA,1,10\nB,2,8\nC,4,6\nD,8,4\nE,16,3\nF,32,2\n")
    with pytest.raises(ValueError, match="not numeric"):
        read_csv(p_txt, rate_col="sample")
