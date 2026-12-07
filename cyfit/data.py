"""Synthetic Carreau-Yasuda flow curves and a tolerant CSV reader."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .core import cy_eta


def synthetic_data(eta0: float = 1.0, etainf: float = 1e-3, lam: float = 1.0, a: float = 2.0, n: float = 0.3, *,
                   gd_min: float = 0.1, decades: float = 6.0, points_per_decade: int = 8, noise: float = 0.01,
                   seed: int | None = 0) -> tuple[np.ndarray, np.ndarray]:
    """Log-spaced shear rates and viscosities with multiplicative Gaussian noise.

    ``noise`` is the relative standard deviation (0.01 = 1%).  The defaults give the
    design of the synthetic study of the paper: 8 points per decade from gd_min.
    """
    if gd_min <= 0 or decades <= 0 or points_per_decade < 1:
        raise ValueError("Need gd_min > 0, decades > 0 and points_per_decade >= 1.")
    m = int(round(points_per_decade * decades)) + 1
    gd = np.geomspace(gd_min, gd_min * 10 ** decades, m)
    eta = cy_eta(gd, eta0, etainf, lam, a, n)
    if noise > 0:
        eta = eta * (1.0 + noise * np.random.default_rng(seed).standard_normal(m))
    return gd, eta


def read_csv(path: Path, rate_col: str | None = None, visc_col: str | None = None
             ) -> tuple[np.ndarray, np.ndarray, tuple[str, str]]:
    """Read shear rate and viscosity from a CSV file.

    Accepts an optional header row; comma, semicolon, tab or space delimiters; and decimal
    commas.  Columns are chosen by header name if given, otherwise the first two numeric
    columns are used as (shear rate, viscosity).
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("The file is empty.")

    def is_num(s: str) -> bool:
        try:
            float(s.replace(",", "."))
            return True
        except ValueError:
            return False

    rows = None
    for delim in (";", "\t", ",", None):  # ';' and tab first, so decimal commas survive
        cand = [[c.strip().strip('"').strip("'").strip() for c in (ln.split(delim) if delim else ln.split())] for ln in lines]
        body = cand[1:] if len(cand) > 1 else cand
        ncol = min(len(r) for r in body)
        if sum(all(is_num(r[j]) for r in body) for j in range(ncol)) >= 2:
            rows = cand
            break
    if rows is None:
        raise ValueError("Could not find two numeric columns (shear rate, viscosity).")
    header = rows[0] if not all(is_num(c) for c in rows[0] if c.strip()) else None
    body = rows[1:] if header is not None else rows
    ncol = max(len(r) for r in body)
    ir = iv = None
    if (rate_col or visc_col) and header is None:
        raise ValueError("Columns were named, but the file has no header row; leave out the column names.")
    if header is not None and (rate_col or visc_col):
        names = [h.strip().lower() for h in header]
        for col in (rate_col, visc_col):
            if col and col.strip().lower() not in names:
                raise ValueError(f"No column named {col!r}; the header row has {', '.join(header)}.")
        ir = names.index(rate_col.strip().lower()) if rate_col else None
        iv = names.index(visc_col.strip().lower()) if visc_col else None
        if ir is not None and ir == iv:
            raise ValueError("The shear-rate and viscosity columns must be different.")
    numeric = [j for j in range(ncol) if all(j < len(r) and is_num(r[j]) for r in body)]
    if ir is not None and ir not in numeric:
        raise ValueError(f"Column {rate_col!r} is not numeric in every data row.")
    if iv is not None and iv not in numeric:
        raise ValueError(f"Column {visc_col!r} is not numeric in every data row.")
    if header is not None and len(numeric) > 2:
        hlow = [h.strip().lower() for h in header]
        if ir is None:
            ir = next((j for j in numeric
                       if any(t in hlow[j] for t in ("rate", "gdot", "gamma", "1/s", "s-1", "s^-1"))
                       and "stress" not in hlow[j] and "visc" not in hlow[j] and j != iv), None)
        if iv is None:
            iv = next((j for j in numeric
                       if re.search(r"(visc|\beta\b|eta_)", hlow[j])
                       and "rate" not in hlow[j] and "stress" not in hlow[j] and j != ir), None)
    if ir is None:
        ir = next(j for j in numeric if j != iv)
    if iv is None:
        iv = next(j for j in numeric if j != ir)
    gd = np.array([float(r[ir].replace(",", ".")) for r in body])
    eta = np.array([float(r[iv].replace(",", ".")) for r in body])
    if not (np.all(np.isfinite(gd)) and np.all(np.isfinite(eta))):
        raise ValueError("Shear rates and viscosities must be finite numbers (the file contains nan or inf).")
    if np.any(gd <= 0) or np.any(eta <= 0):
        raise ValueError("Shear rates and viscosities must be positive.")
    labels = (header[ir], header[iv]) if header is not None else (f"column {ir + 1}", f"column {iv + 1}")
    return gd, eta, labels
