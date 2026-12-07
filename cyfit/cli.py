"""Command-line fitting of a viscosity / shear-rate CSV file.

Usage::

    python -m cyfit.cli data.csv [--rate-col NAME] [--visc-col NAME]
                                 [--a-bounds 0.3 4] [--n-bounds 0 0.9]
                                 [--intervals] [--no-models] [--plot fit.png] [--json out.json]

The file may have a header row.  Columns are chosen by name if given, otherwise the
first two numeric columns are used as (shear rate, viscosity).  Any consistent units.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import core
from .api import fit_carreau_yasuda
from .data import read_csv


def _fmt(v, dep=False):
    return "open" if v is None else f"{v:.4g}" + ("\u2020" if dep else "")


def _finite(x):
    """Replace NaN and infinite values by None, so that the JSON output is standard (RFC 8259)."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Least-squares fit of the Carreau-Yasuda model without starting values.")
    ap.add_argument("csv", type=Path, help="CSV with shear rate and viscosity columns")
    ap.add_argument("--rate-col", help="header name of the shear-rate column")
    ap.add_argument("--visc-col", help="header name of the viscosity column")
    ap.add_argument("--a-bounds", type=float, nargs=2, default=(0.3, 4.0), metavar=("A_MIN", "A_MAX"))
    ap.add_argument("--n-bounds", type=float, nargs=2, default=(0.0, 0.9), metavar=("N_MIN", "N_MAX"))
    ap.add_argument("--intervals", action="store_true", help="compute 95%% profile and linearized intervals")
    ap.add_argument("--no-models", action="store_true", help="skip the comparison with simpler models")
    ap.add_argument("--plot", type=Path, help="write a PNG of the fit, residuals, F(lambda) and the map")
    ap.add_argument("--json", type=Path, help="write the result as JSON")
    args = ap.parse_args(argv)

    gd, eta, labels = read_csv(args.csv, args.rate_col, args.visc_col)
    print(f"Read {gd.size} points from {args.csv} (shear rate: {labels[0]}, viscosity: {labels[1]})")
    fit = fit_carreau_yasuda(gd, eta, a_bounds=tuple(args.a_bounds), n_bounds=tuple(args.n_bounds))
    print(fit.summary())
    print("\nGoodness of fit")
    print(fit.gof.table())
    payload = fit.to_dict()
    if not args.no_models:
        cmp = fit.compare_models()
        print("\nSimpler models fitted to the same data (relative least squares)")
        print(cmp.table())
        payload["simpler_models"] = cmp.as_dict()
    if args.intervals:
        prof = fit.profile_intervals()
        dep = fit.bound_dependence(prof)
        try:
            wald = fit.wald_intervals()
        except np.linalg.LinAlgError:
            wald = {k: (float("nan"), float("nan")) for k in prof}
        print("\n95% intervals      profile                      linearized")
        for k in ("eta0", "etainf", "lam", "a", "n"):
            lo, hi = prof[k]
            print(f"  {k:7s} [{_fmt(lo, dep[k][0]):>11s}, {_fmt(hi, dep[k][1]):>11s}]   [{wald[k][0]:10.4g}, {wald[k][1]:10.4g}]")
        print("  open: the profile stays below the bound up to a search limit; \u2020: the end moves when the search\n"
              "  bounds are widened, so it is set by the search bounds rather than by the data")
        lam_lo, lam_hi = prof["lam"]
        lam_dep_lo, lam_dep_hi = dep["lam"]
        gd_below = 1.0 / lam_lo if (lam_hi is None or lam_dep_hi) and lam_lo is not None and lam_lo > 0 else None
        if gd_below is not None:
            print(f"  the data bound lambda only from below (lambda >= {_fmt(lam_lo, lam_dep_lo)} s); "
                  f"the transition lies at or below shear rate ~ {gd_below:.3g} 1/s, so measurements below this rate are needed to determine eta0 and lambda")
        payload["profile_intervals_95"] = {k: list(v) for k, v in prof.items()}
        payload["profile_ends_set_by_search_bounds"] = {k: list(v) for k, v in dep.items()}
        payload["shear_rate_needed_below"] = gd_below
        payload["linearized_intervals_95"] = {k: list(v) for k, v in wald.items()}
    if args.json:
        args.json.write_text(json.dumps(_finite(payload), indent=2, allow_nan=False), encoding="utf-8")
        print(f"  result written to {args.json}")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        D = fit.data
        fig, axs = plt.subplots(2, 2, figsize=(9, 7.2))
        ax = axs[0, 0]
        g = np.geomspace(gd.min() / 10, gd.max() * 10, 400)
        ax.loglog(gd, eta, "o", mfc="none", mec="k", ms=4, label="data")
        ax.loglog(g, fit(g), "-", label="fit")
        ax.set_xlabel(r"$\dot\gamma$"); ax.set_ylabel(r"$\eta$"); ax.legend()
        ax = axs[0, 1]
        ax.axhline(0, color="0.5", lw=0.8)
        ax.semilogx(D.gd, fit.diagnostics.residuals, "o-", ms=3, lw=1)
        ax.set_xlabel(r"$\dot\gamma$"); ax.set_ylabel("relative residual")
        ax.set_title(f"runs {fit.diagnostics.runs} (expected {fit.diagnostics.runs_expected:.0f}), "
                     f"DW {fit.diagnostics.durbin_watson:.2f}", fontsize=9)
        ax = axs[1, 0]
        L = np.linspace(*D.lam_window(), 600)
        F, S, *_ = core.determinant(D, L, fit.a, fit.n)
        ax.semilogx(np.exp(L), F, "-")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.plot([fit.lam], [0], "o")
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"scaled determinant $F(\lambda)$")
        ax = axs[1, 1]
        M = fit.identifiability_map()
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = np.clip(np.log10(np.maximum(M["S"], M["S_min"]) / M["S_min"]), 0, 2)
        pc = ax.pcolormesh(M["a"], M["n"], Z.T, shading="auto", vmin=0, vmax=2)
        if M["no_interior_root"].any():
            ax.contourf(M["a"], M["n"], M["no_interior_root"].T.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
        ratio = M["S"] / M["S_min"]
        lvl = M["threshold_joint"] / M["S_min"]
        if np.isfinite(lvl) and ratio.min() < lvl < ratio.max():
            ax.contour(M["a"], M["n"], ratio.T, levels=[lvl], colors="w")
        ax.plot([fit.a], [fit.n], "*", color="tab:orange", ms=10, mec="k")
        ax.set_xscale("log"); ax.set_xlabel("a"); ax.set_ylabel("n")
        fig.colorbar(pc, ax=ax, label=r"$\log_{10}(S_p/S_{\min})$")
        fig.tight_layout(); fig.savefig(args.plot, dpi=160)
        plt.close(fig)
        print(f"  plot written to {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
