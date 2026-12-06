"""Synthetic study: fit without starting values vs bounded Levenberg-Marquardt-type fits.

Dimensionless units (eta0 = 1, lam = 1).  Three parameter sets, four shear-rate
windows (lower end lam*gd = 0.1, widths 2, 3, 4, 6 decades, 8 points per decade),
two multiplicative noise levels (1 %, 5 %), 100 seeded realisations each.
Writes results/synthetic.npz and results/synthetic_summary.json.
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import cyfit

CASES = {  # name: (eta_inf/eta0, a, n), source
    'A': (1e-4, 1.2, 0.15),    # melt-like: rounded from the PS 285k fit of this work
    'B': (3.03 / 89.8, 2.15, 0.339),  # blood-like: BCCY fit of Gallagher et al. (2019)
    'C': (1e-3, 3.0, 0.30),    # sharp transition: chosen
}
WINDOWS = [2, 3, 4, 6]
NOISE = [0.01, 0.05]
NREP = 100
NSTART = 20
TOL = 1e-6


def one(job):
    case, w, eps, rep = job
    ratio, a, n = CASES[case]
    rng = np.random.default_rng([ord(case), w, int(eps * 1000), rep])
    gd = np.logspace(-1, -1 + w, 8 * w + 1)
    true = np.array([1.0, ratio, 1.0, a, n])
    eta = cyfit.cy_eta(gd, *true) * (1 + eps * rng.standard_normal(gd.size))
    t0 = time.perf_counter()
    R = cyfit.fit_cy(gd, eta, na=25, nn=19, nlam=121, log_polish=False)
    t_fit = time.perf_counter() - t0
    D = R['D']; fw = R['fit_w']
    S_ours = fw['S']
    p_ours = np.array([fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']])
    # comparison fits
    _, S_true = cyfit.lm_fit(D, true)
    t0 = time.perf_counter()
    _, S_hand = cyfit.lm_fit(D, cyfit.hand_start(D))
    t_tr = time.perf_counter() - t0     # one bounded trust-region fit, for the timing quoted in the paper
    S_rand = np.array([cyfit.lm_fit(D, cyfit.random_start(D, rng))[1] for _ in range(NSTART)])
    S_ref = min(S_ours, S_true, S_hand, S_rand.min())
    # coverage of the true (a, n) by the 95 % joint region (p = 2)
    nodeT = cyfit.node_profile(D, a, n)
    thr2 = cyfit.thresholds(S_ref, D.m, 2)
    S_at_true_params = cyfit.S_w_params(D, true)[0]
    thr5 = cyfit.thresholds(S_ref, D.m, 5)
    return [case, w, eps, rep, t_fit, S_ours / S_ref, S_true / S_ref, S_hand / S_ref,
            float(np.mean(S_rand <= S_ref * (1 + TOL))), float(np.mean(S_rand > 1.1 * S_ref)),
            *p_ours, float(nodeT['S'] <= thr2), float(S_at_true_params <= thr5),
            int(fw['at_lam_bound']), int(R['global_best_is_edge']), int(fw['eta_inf_active']),
            float((R['flag_map'] != 0).mean()), int(fw['at_a_bound']), int(fw['at_n_bound']), t_tr]


COLS = ['case', 'w', 'eps', 'rep', 't_fit', 'r_ours', 'r_true', 'r_hand', 'lm_rand_success', 'lm_rand_gross',
        'eta0', 'etainf', 'lam', 'a', 'n', 'cover_an', 'cover_all', 'lam_at_bound', 'best_is_edge', 'etainf_zero', 'frac_noroot',
        'a_at_bound', 'n_at_bound', 't_tr']

def all_jobs(cases=CASES):
    return [(c, w, e, r) for c in cases for w in WINDOWS for e in NOISE for r in range(NREP)]


def write(rows, t0):
    """Write results/synthetic.npz and results/synthetic_summary.json from the rows of all jobs."""
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(out, exist_ok=True)
    arr = np.array([r[1:] for r in rows], float)
    cases = np.array([r[0] for r in rows])
    np.savez_compressed(os.path.join(out, 'synthetic.npz'), data=arr, case=cases, cols=np.array(COLS[1:]))
    summ = {}
    for c in CASES:
        for w in WINDOWS:
            for e in NOISE:
                m = (cases == c) & (arr[:, 0] == w) & (arr[:, 1] == e)
                if not m.any():
                    continue
                X = arr[m]; ratio, a, n = CASES[c]
                k = {nm: i for i, nm in enumerate(COLS[1:])}
                summ[f'{c}_w{w}_e{int(e*100)}'] = dict(
                    n=int(m.sum()),
                    ours_success=float(np.mean(X[:, k['r_ours']] <= 1 + TOL)),
                    hand_success=float(np.mean(X[:, k['r_hand']] <= 1 + TOL)),
                    lm_rand_success=float(np.mean(X[:, k['lm_rand_success']])),
                    lm_rand_gross=float(np.mean(X[:, k['lm_rand_gross']])),
                    t_fit_median=float(np.median(X[:, k['t_fit']])),
                    t_tr_median=float(np.median(X[:, k['t_tr']])),
                    a_q=np.percentile(X[:, k['a']], [5, 50, 95]).tolist(),
                    n_q=np.percentile(X[:, k['n']], [5, 50, 95]).tolist(),
                    loglam_q=np.percentile(np.log10(X[:, k['lam']]), [5, 50, 95]).tolist(),
                    logeta0_q=np.percentile(np.log10(X[:, k['eta0']]), [5, 50, 95]).tolist(),
                    cover_an=float(np.mean(X[:, k['cover_an']])),
                    lam_at_bound=float(np.mean(X[:, k['lam_at_bound']])),
                    best_is_edge=float(np.mean(X[:, k['best_is_edge']])),
                    etainf_zero=float(np.mean(X[:, k['etainf_zero']])),
                    frac_noroot=float(np.mean(X[:, k['frac_noroot']])),
                    a_at_bound=float(np.mean(X[:, k['a_at_bound']])),
                    n_at_bound=float(np.mean(X[:, k['n_at_bound']])))
    with open(os.path.join(out, 'synthetic_summary.json'), 'w') as f:
        json.dump(dict(cases={c: list(v) for c, v in CASES.items()}, windows=WINDOWS, noise=NOISE, nrep=NREP,
                       nstart=NSTART, tol=TOL, wall_time_s=time.time() - t0, summary=summ), f, indent=1)
    print('done', len(rows), 'jobs in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    jobs = all_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[:int(sys.argv[1])]
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    write(rows, t0)
