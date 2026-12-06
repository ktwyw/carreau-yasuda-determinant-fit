"""Real data: PS 285k melt and Skalak et al. (1981) blood.

Fit without starting values, (a, n) map, exact profile intervals, linearised intervals,
comparison with bounded LM-type fits and a Monte Carlo search, and the
tube-flow band over the 95 % profile set.  Writes results/<tag>_summary.json
and results/<tag>_maps.npz; the measured data themselves are not written to
results/ (third-party data, see data/README.md).
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import cyfit
from paperdata import load_data, write_json

A_B, N_B = (0.3, 4.0), (0.0, 0.9)
OUT = os.path.join(HERE, '..', 'results')


def analyse(gd, eta, name, na=61, nn=91, nlam=241):
    R = cyfit.fit_cy(gd, eta, a_bounds=A_B, n_bounds=N_B, na=na, nn=nn, nlam=nlam, store_grid=True)
    t_def = min(cyfit.fit_cy(gd, eta, a_bounds=A_B, n_bounds=N_B)['t_total'] for _ in range(3))
    D, m, Smin = R['D'], R['D'].m, R['S_min']
    th = {p: cyfit.thresholds(Smin, m, p) for p in (1, 2, 5)}
    fw = R['fit_w']
    p, se, ci, C = cyfit.wald_intervals(D, fw)
    wald = {k: [float(ci[i, 0]), float(ci[i, 1])] for i, k in enumerate(['eta0', 'etainf', 'lam', 'a', 'n'])}
    reg = R['Smap'] <= th[2]
    An, Nn = np.meshgrid(R['a_grid'], R['n_grid'], indexing='ij')
    S = dict(name=name, m=int(m), S_min_w=float(Smin),
             fit_w={k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in fw.items()},
             fit_log={k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in R['fit_log'].items()},
             thresholds={str(k): float(v) for k, v in th.items()}, wald95=wald,
             region_an_p2=dict(a=[float(An[reg].min()), float(An[reg].max())], n=[float(Nn[reg].min()), float(Nn[reg].max())],
                               nodes=int(reg.sum()), edge_nodes_in_region=int((reg & (R['flag_map'] != 0)).sum())),
             n_nodes=int(R['flag_map'].size), n_interior=int((R['flag_map'] == 0).sum()),
             n_edge_hi=int((R['flag_map'] == 1).sum()), n_edge_lo=int((R['flag_map'] == -1).sum()),
             t_total_s=float(R['t_total']), t_default_s=float(t_def), grid=dict(na=na, nn=nn, nlam=nlam, a_bounds=A_B, n_bounds=N_B))
    # goodness of fit, and the simpler members of the family fitted to the same data
    pfit = [S['fit_w'][k] for k in ('eta0', 'etainf', 'lam', 'a', 'n')]
    gof = cyfit.goodness_of_fit(D.gd, D.eta, cyfit.cy_eta(D.gd, *pfit), 5).as_dict()
    gof.pop('relative_residuals')
    S['goodness_of_fit'] = gof
    S['simpler_models'] = cyfit.compare_nested_models(D.gd, D.eta, pfit, N_B).as_dict()
    # exact one-parameter profiles
    pe = {}
    for w in ['a', 'n', 'lam', 'eta0', 'etainf']:
        lo, hi, olo, ohi, _ = cyfit.profile_interval(D, w, dict(S['fit_w']), th[1], A_B, N_B)
        d = dict(lo=None if lo is None else float(lo), hi=None if hi is None else float(hi), open_lo=bool(olo), open_hi=bool(ohi))
        # an end is set by the search bounds if it moves when the bounds are widened
        dep = cyfit.bound_dependence(D, w, dict(S['fit_w']), th[1], (lo, hi), A_B, N_B)
        d['limited_by_bounds_lo'], d['limited_by_bounds_hi'] = dep
        pe[w] = d
    S['profile95_exact'] = pe
    # numerical check of F = det G * sum p r on the map nodes and at random points
    An, Nn = np.meshgrid(R['a_grid'], R['n_grid'], indexing='ij')
    F, _, _, _, con, Fid = cyfit.determinant(D, R['lnlam_map'], An, Nn, branch='unc')
    rng = np.random.default_rng(0)
    LL = rng.uniform(*D.lam_window(), 20000); AA = rng.uniform(*A_B, 20000); NN = rng.uniform(*N_B, 20000)
    F2, _, _, _, _, Fid2 = cyfit.determinant(D, LL, AA, NN, branch='unc')
    ok1, ok2 = np.isfinite(F) & np.isfinite(Fid), np.isfinite(F2) & np.isfinite(Fid2)
    S['identity_maxdiff'] = float(max(np.max(np.abs(F - Fid)[ok1]), np.max(np.abs(F2 - Fid2)[ok2])))
    S['identity_npoints'] = int(ok1.sum() + ok2.sum())
    return R, S


def kim_boxes(ps):
    # wide box: three decades below to ten times the optimal viscosities and three decades
    # below to a hundred times the optimal time constant (log-sampled, as in Kim et al.)
    wlo = [1e-3 * ps[0], 1e-3 * max(ps[1], 1e-6 * ps[0]), 1e-3 * ps[2], 0.3, 0.0]
    whi = [10 * ps[0], 10 * max(ps[1], 1e-6 * ps[0]), 100 * ps[2], 4.0, 0.9]
    b = {'informed': ([0.5 * ps[0], 0.5 * ps[1], 0.5 * ps[2], 0.5 * ps[3], 0.5 * ps[4]],
                      [2 * ps[0], 2 * ps[1], 2 * ps[2], 1.5 * ps[3], min(1.5 * ps[4], 0.999)]),
         'wide': (wlo, whi)}
    lo, hi = list(wlo), list(whi); hi[2] = 0.25 * ps[2]; b['lam_excluded'] = (lo, hi)
    lo, hi = list(wlo), list(whi); hi[0] = 0.25 * ps[0]; b['eta0_excluded'] = (lo, hi)
    return b


def compare(R, S, nstart=200, nkim=10, tol=1e-6):
    D, fw, Smin = R['D'], S['fit_w'], S['S_min_w']
    ps = np.array([fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']])
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    Ss = np.array([cyfit.lm_fit(D, cyfit.random_start(D, rng))[1] for _ in range(nstart)])
    t_lm = (time.perf_counter() - t0) / nstart
    ph, Sh = cyfit.lm_fit(D, cyfit.hand_start(D))
    out = dict(lm_random=dict(n=nstart, success=float(np.mean(Ss <= Smin * (1 + tol))),
                              frac_ratio_gt_1p1=float(np.mean(Ss > 1.1 * Smin)), t_per_run=t_lm),
               lm_hand=dict(S_ratio=float(Sh / Smin)))   # the start itself is not stored: it holds a measured value
    kim = {}
    for name, (lo, hi) in kim_boxes(ps).items():
        rows = []; t0 = time.perf_counter()
        for s_ in range(nkim):
            p, Sv = cyfit.kim_mc(D, lo, hi, np.random.default_rng(1000 + s_))
            rows.append([Sv / Smin, cyfit.r2_log(D, p)] + list(p))
        rows = np.array(rows); o = np.argsort(rows[:, 0])
        kim[name] = dict(lo=list(map(float, lo)), hi=list(map(float, hi)),
                         S_ratio=[float(rows[:, 0].min()), float(np.median(rows[:, 0])), float(rows[:, 0].max())],
                         R2log_min=float(rows[:, 1].min()), a=[float(rows[:, 5].min()), float(rows[:, 5].max())],
                         n=[float(rows[:, 6].min()), float(rows[:, 6].max())], lam=[float(rows[:, 4].min()), float(rows[:, 4].max())],
                         eta0=[float(rows[:, 2].min()), float(rows[:, 2].max())], t_per_run=(time.perf_counter() - t0) / nkim,
                         median_params=rows[o[len(o) // 2], 2:].tolist(), all=rows.tolist())
    out['kim'] = kim
    return out


def profile_cloud(R, S, nz=41):
    """Parameter sets with S_w below the p = 1 bound on a dense grid spanning the profile intervals."""
    D, pe = R['D'], S['profile95_exact']
    Lw = D.lam_window()

    def rng_log(k, blo, bhi):
        lo = pe[k]['lo'] if pe[k]['lo'] is not None else blo
        hi = pe[k]['hi'] if pe[k]['hi'] is not None else bhi
        lo, hi = np.log(lo), np.log(hi); w = hi - lo
        return max(np.log(blo), lo - 0.15 * w), min(np.log(bhi), hi + 0.15 * w)
    l0, l1 = rng_log('lam', np.exp(Lw[0]), np.exp(Lw[1])); a0, a1 = rng_log('a', *A_B)
    nlo = pe['n']['lo'] if pe['n']['lo'] is not None else N_B[0]
    nhi = pe['n']['hi'] if pe['n']['hi'] is not None else N_B[1]
    w = nhi - nlo; n0, n1 = max(N_B[0], nlo - 0.15 * w), min(N_B[1], nhi + 0.15 * w)
    L = np.linspace(l0, l1, nz); ag = np.exp(np.linspace(a0, a1, nz)); ng = np.linspace(n0, n1, nz)
    rows = []
    for a in ag:
        Sg, ei, dd, con = cyfit.scan_lambda(D, a, ng, L)
        msk = Sg <= S['thresholds']['1']; j, k = np.nonzero(msk)
        rows.append(np.c_[ei[msk] + dd[msk], ei[msk], np.exp(L[k]), np.full(len(j), a), ng[j]])
    return np.vstack(rows)


def stress_grid(R, S, base):
    """Wall stresses of the flow-rate band: the base grid plus the two stresses at which the
    best-fit wall shear rate equals the lowest measured shear rate and one tenth of it, so
    that the values quoted at these two shear rates are computed there and not interpolated."""
    fw = S['fit_w']; g0 = R['D'].gd.min()
    g = np.array([g0, g0 / 10])
    tau = cyfit.cy_eta(g, fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']) * g
    return np.unique(np.concatenate([base, tau]))


def flow(R, S, tau_w):
    D, fw = R['D'], S['fit_w']
    pb = np.array([fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']])
    C = profile_cloud(R, S)
    if len(C) > 20000:
        C = C[np.random.default_rng(0).choice(len(C), 20000, replace=False)]
    P = np.vstack([pb, C])
    Q = cyfit.apparent_shear_rate(P, tau_w)
    qb, lo, hi = Q[0], Q.min(0), Q.max(0)
    gw = cyfit.wall_shear_rate(pb[None, :], tau_w)[0]
    p, se, ci, Cv = cyfit.wald_intervals(D, fw)
    J = np.empty((len(tau_w), 5))
    for k in range(5):
        h = 1e-5 * abs(p[k]) if p[k] != 0 else 1e-8
        qp, qm = p.copy(), p.copy(); qp[k] += h; qm[k] -= h
        J[:, k] = (np.log(cyfit.apparent_shear_rate(qp[None, :], tau_w)[0]) - np.log(cyfit.apparent_shear_rate(qm[None, :], tau_w)[0])) / (2 * h)
    sd = np.sqrt(np.einsum('ij,jk,ik->i', J, Cv, J)); tq = cyfit.tdist.ppf(0.975, D.m - 5)
    lin_lo, lin_hi = qb * np.exp(-tq * sd), qb * np.exp(tq * sd)
    rel = (hi - lo) / qb
    inwin = (gw >= D.gd.min()) & (gw <= D.gd.max())
    i = np.argmin(np.abs(gw - D.gd.min())); j = np.argmin(np.abs(gw - D.gd.min() / 10))
    S['flow'] = dict(n_sets=int(len(P)), rel_in_window_median=float(np.median(rel[inwin])), rel_in_window_max=float(rel[inwin].max()),
                     rel_at_low_end=float(rel[i]), lin_rel_at_low_end=float((lin_hi[i] - lin_lo[i]) / qb[i]),
                     gw_1dec_below=float(gw[j]), rel_1dec_below=float(rel[j]), lin_rel_1dec_below=float((lin_hi[j] - lin_lo[j]) / qb[j]))
    return dict(tau_w=tau_w, gapp=qb, gapp_lo=lo, gapp_hi=hi, gapp_lin_lo=lin_lo, gapp_lin_hi=lin_hi, gw=gw)


def save(tag, R, S, Fb):
    D, fw = R['D'], S['fit_w']
    L = np.linspace(*D.lam_window(), 801)
    F_opt, S_opt, *_ = cyfit.determinant(D, L, fw['a'], fw['n'])
    np.savez_compressed(os.path.join(OUT, f'{tag}_maps.npz'), gd_range=np.array([D.gd.min(), D.gd.max()]),
                        a_grid=R['a_grid'], n_grid=R['n_grid'],
                        Smap=R['Smap'], flag=R['flag_map'], lnlam_map=R['lnlam_map'], etainf_map=R['etainf_map'], Delta_map=R['Delta_map'],
                        L=L, F_opt=F_opt, S_opt=S_opt, **Fb)
    write_json(S, os.path.join(OUT, f'{tag}_summary.json'))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for tag, tw in [('ps285k', np.geomspace(1e3, 1e7, 81)), ('skalak', np.geomspace(1e-3, 1e1, 81) * 1e3)]:
        R, S = analyse(*load_data(tag), tag)
        S['comparison'] = compare(R, S)
        Fb = flow(R, S, stress_grid(R, S, tw))
        save(tag, R, S, Fb)
        print(tag, 'done')
