"""Truncation test: which measurements are missing?

The lowest shear-rate points of the PS 285k flow curve are removed one at a
time.  Each truncated set is fitted with the present method and the exact
95 % profile intervals are computed; the lower end of the interval of the
time constant is also computed with a very wide upper bound on a.  For three truncations the envelope of
all model curves inside the 95 % profile set is stored as well.

Writes results/truncation_summary.json and results/truncation_bands.npz.
Neither file holds measured values: a truncation is identified by the number
of removed points, and scripts that need the shear rates read them from
data/ (third-party data, see data/README.md).  About 3 min on one core.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import cyfit
from paperdata import load_data, write_json

A_B, N_B = (0.3, 4.0), (0.0, 0.9)
OUT = os.path.join(HERE, '..', 'results')
K_MAX = 30                 # largest number of removed points
K_BANDS = (0, 10, 20)      # truncations for which the band of admissible curves is stored
LAM_OPEN = 1e5             # band grid reaches lam = LAM_OPEN / (lowest retained rate) when the interval is open above
A_WIDE, N_WIDE, WIN_WIDE = (0.15, 30.0), (0.0, 0.999), (1e-4, 1e4)   # very wide bounds for the lower end of lam
PARAMS = ('eta0', 'lam', 'a', 'n', 'etainf')


def fit_truncated(gd, eta):
    """Fit without starting values and 95 % profile intervals of one (truncated) data set."""
    R = cyfit.fit_cy(gd, eta, a_bounds=A_B, n_bounds=N_B)
    D, fw = R['D'], R['fit_w']
    thr = float(cyfit.thresholds(R['S_min'], D.m, 1))
    row = dict(m=int(D.m), threshold=thr,
               fit={k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in fw.items()})
    ci = {}
    for w in PARAMS:
        lo, hi, olo, ohi, _ = cyfit.profile_interval(D, w, dict(fw), thr, A_B, N_B)
        dep = cyfit.bound_dependence(D, w, dict(fw), thr, (lo, hi), A_B, N_B)
        ci[w] = dict(lo=None if lo is None else float(lo), hi=None if hi is None else float(hi),
                     open_lo=bool(olo), open_hi=bool(ohi),
                     limited_by_bounds_lo=bool(dep[0]), limited_by_bounds_hi=bool(dep[1]))
    row['profile95_exact'] = ci
    # lower end of the lam interval when a may be as large as A_WIDE[1] (a sharp corner at the lowest point)
    row['lam_lo_wide_a'] = float(cyfit.profile_interval(D, 'lam', dict(fw), thr, A_WIDE, N_WIDE, win=WIN_WIDE)[0])
    return R, row


def is_open(c, side):
    """True if this end of a profile interval is open or set by the search bounds."""
    return c[side] is None or c['open_' + side] or c['limited_by_bounds_' + side]


def band(R, row, gd_all, gg, nz=61):
    """Envelope over gg of all model curves with S_w below the one-parameter 95 % threshold."""
    D, ci = R['D'], row['profile95_exact']

    def end(w, side, default):
        return default if is_open(ci[w], side) else ci[w][side]
    l0 = np.log(end('lam', 'lo', 1e-2 / gd_all.max())) - 0.1
    l1 = np.log(end('lam', 'hi', LAM_OPEN / D.gd.min())) + 0.1
    a0 = max(A_B[0], 0.95 * end('a', 'lo', A_B[0])); a1 = min(A_B[1], 1.05 * end('a', 'hi', A_B[1]))
    n0 = max(N_B[0], end('n', 'lo', N_B[0]) - 0.005); n1 = min(N_B[1], end('n', 'hi', N_B[1]) + 0.005)
    L = np.linspace(l0, l1, 4 * nz); ag = np.exp(np.linspace(np.log(a0), np.log(a1), nz)); ng = np.linspace(n0, n1, nz)
    lo = np.full(gg.shape, np.inf); hi = np.zeros(gg.shape); count = 0
    for a in ag:
        Sg, ei, dd, con = cyfit.scan_lambda(D, a, ng, L)
        msk = Sg <= row['threshold']; j, k = np.nonzero(msk)
        for e0, e1, lam, n in zip(ei[msk] + dd[msk], ei[msk], np.exp(L[k]), ng[j]):
            y = cyfit.cy_eta(gg, e0, e1, lam, a, n)
            lo = np.minimum(lo, y); hi = np.maximum(hi, y)
        count += int(msk.sum())
    return lo, hi, count


if __name__ == '__main__':
    t0 = time.time()
    gd, eta = load_data('ps285k')
    gg = np.logspace(-5.6, 2.1, 300)
    rows, bands = [], {}
    for k in range(K_MAX + 1):
        R, row = fit_truncated(gd[k:], eta[k:])
        row['removed'] = k
        rows.append(row)
        if k in K_BANDS:
            lo, hi, count = band(R, row, gd, gg)
            bands[f'lo_{k}'], bands[f'hi_{k}'] = lo, hi
            row['band_nodes'] = count
        print(k, 'lam = %.4g' % row['fit']['lam'], 'eta0 = %.4g' % row['fit']['eta0'], flush=True)
    write_json(dict(name='ps285k', removed_max=K_MAX, band_removed=list(K_BANDS), lam_open_factor=LAM_OPEN,
                    a_bounds=A_B, n_bounds=N_B, a_wide=A_WIDE, rows=rows), os.path.join(OUT, 'truncation_summary.json'))
    np.savez_compressed(os.path.join(OUT, 'truncation_bands.npz'), gg=gg, **bands)
    print('done in %.0f s' % (time.time() - t0))
