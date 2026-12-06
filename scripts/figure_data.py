"""Arrays for the figures that are not stored by real_data.py / synthetic_study.py."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import cyfit
from paperdata import load_data, read_json
OUT = os.path.join(HERE, '..', 'results')
A_B, N_B = (0.3, 4.0), (0.0, 0.9)


def zoom_map(D, a_rng, n_rng, na=81, nn=81, nlam=401):
    ag = np.geomspace(*a_rng, na); ng = np.linspace(*n_rng, nn)
    L = np.linspace(*D.lam_window(), nlam)
    S = np.empty((na, nn)); F = np.empty((na, nn), int)
    for i, a in enumerate(ag):
        Sg, *_ = cyfit.scan_lambda(D, a, ng, L)
        lnl, s, ei, dd, flag, ok = cyfit.root_lambda(D, np.full(nn, a), ng, L, Sg)
        S[i], F[i] = s, flag
    return ag, ng, S, F


def profile_curve(D, which, fit, values):
    th = cyfit._th_from_fit(which, fit)
    v0 = fit[which]
    out = np.empty(len(values))
    # continuation from the optimum outward on each side
    order_hi = np.where(values >= v0)[0]; order_lo = np.where(values < v0)[0][::-1]
    for idx in (order_hi, order_lo):
        t = th.copy()
        for k in idx:
            S, t, _ = cyfit.profile_value_global(D, which, values[k], t, A_B, N_B)
            out[k] = S
    return out


def slice_map(D, fit, ag, ng):
    S = np.empty((len(ag), len(ng)))
    for i, a in enumerate(ag):
        P = np.c_[np.full(len(ng), fit['eta0']), np.full(len(ng), fit['etainf']), np.full(len(ng), fit['lam']), np.full(len(ng), a), ng]
        S[i] = cyfit.S_w_params(D, P)
    return S


if __name__ == '__main__':
    res = {}
    sps = read_json(os.path.join(OUT, 'ps285k_summary.json')); ssk = read_json(os.path.join(OUT, 'skalak_summary.json'))
    Dp, Dk = cyfit.Data(*load_data('ps285k')), cyfit.Data(*load_data('skalak'))
    # PS zoom map around the optimum
    ag, ng, S, F = zoom_map(Dp, (0.85, 1.7), (0.125, 0.165))
    res.update(ps_zoom_a=ag, ps_zoom_n=ng, ps_zoom_S=S, ps_zoom_flag=F)
    # PS lambda scan at a node with no interior root (a = a*, n = 0.5)
    L = np.linspace(*Dp.lam_window(), 801)
    Fn, Sn, *_ = cyfit.determinant(Dp, L, sps['fit_w']['a'], 0.5)
    res.update(ps_noroot_L=L, ps_noroot_F=Fn, ps_noroot_S=Sn)
    # Skalak: one-parameter profiles in lam and a, slice vs profile over (a, n)
    fk = sk_fit = dict(ssk['fit_w'])
    lamv = np.geomspace(2.0, 1e4, 61); av = np.geomspace(0.3, 4.0, 61); nv = np.linspace(0.0, 0.6, 61)
    res.update(sk_prof_lam_v=lamv, sk_prof_lam_S=profile_curve(Dk, 'lam', fk, lamv),
               sk_prof_a_v=av, sk_prof_a_S=profile_curve(Dk, 'a', fk, av),
               sk_prof_n_v=nv, sk_prof_n_S=profile_curve(Dk, 'n', fk, nv))
    ag2 = np.geomspace(0.3, 4.0, 81); ng2 = np.linspace(0.0, 0.6, 81)
    res.update(sk_slice_a=ag2, sk_slice_n=ng2, sk_slice_S=slice_map(Dk, fk, ag2, ng2))
    _, _, Sp2, Fp2 = zoom_map(Dk, (0.3, 4.0), (0.0, 0.6), na=81, nn=81)
    res.update(sk_prof2_S=Sp2, sk_prof2_flag=Fp2)
    # Skalak: two alternative fits inside the p = 1 set with very different lam
    alts = []
    for lam_fix in (7.5, 1000.0):
        Sv, th, pars = cyfit.profile_value(Dk, 'lam', lam_fix, cyfit._th_from_fit('lam', fk), A_B, N_B)
        ei, e0, lam, a, n = pars
        alts.append([e0, ei, lam, a, n, Sv])
    res['sk_alt'] = np.array(alts)
    # identifiability against window width, case A (1 % noise, realisation 0 of the synthetic design)
    ratio, a, n = 1e-4, 1.2, 0.15
    for w in (2, 3, 4, 6):
        rng = np.random.default_rng([ord('A'), w, 10, 0])
        gd = np.logspace(-1, -1 + w, 8 * w + 1)
        eta = cyfit.cy_eta(gd, 1.0, ratio, 1.0, a, n) * (1 + 0.01 * rng.standard_normal(gd.size))
        R = cyfit.fit_cy(gd, eta, na=61, nn=91, nlam=241, log_polish=False)
        res[f'win{w}_S'] = R['Smap']; res[f'win{w}_flag'] = R['flag_map']; res[f'win{w}_Smin'] = R['S_min']
        res[f'win{w}_m'] = len(gd); res[f'win{w}_fit'] = np.array([R['fit_w'][k] for k in ('eta0', 'etainf', 'lam', 'a', 'n')])
        res['win_a'] = R['a_grid']; res['win_n'] = R['n_grid']
    np.savez_compressed(os.path.join(OUT, 'figure_data.npz'), **res)
    print('figure data written')
