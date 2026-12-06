import json
from pathlib import Path

import numpy as np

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
