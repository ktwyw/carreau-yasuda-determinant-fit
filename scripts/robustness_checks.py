"""Robustness checks of the fit without starting values and of the confidence statements.

1. global:    an independent dense brute-force search over (lam, a, n), with the two
              viscosities eliminated, polished from its 20 best nodes, plus 1000
              random multistarts of the reduced problem; compared with the present
              minimum (real data and a subset of the synthetic data sets);
              resolution of the lam grid (coarse vs dense lam grid at every node) and
              the number of interior local minima of S_p(lam) per node;
              sensitivity to the lam window and to the (a, n) grid.
2. baseline:  unbounded Levenberg-Marquardt (MINPACK, as in scipy curve_fit) in the
              raw parameters, from curve_fit's default start (all ones), from the hand
              start and from random starts; with the model coded as for curve_fit
              (textbook_eta) and, for comparison, with overflow-safe evaluation.
3. residuals: runs test, lag-1 autocorrelation and Durbin-Watson statistic of the
              relative residuals; residual bootstrap (i.i.d. and moving-block) of
              the polystyrene fit, compared with the profile intervals.
4. coverage:  coverage of the one-parameter profile intervals and of the linearised
              (Wald) intervals of n, lam, eta0 and a in the synthetic study.
5. flow:      the flow-rate band at the two wall stresses quoted in the paper from a
              denser profile set and by constrained optimisation.
6. Monte Carlo with ten times more samples per iteration.
   bisection: precision of the time constant from bisection on F and from direct
              minimisation of the profiled residual.
7. sisko:     at nodes without an interior root, the map value at the upper end of the
              lam window against the infimum over larger lam and the Sisko limit.
8. truncated: blood-like synthetic data that start at or beyond the transition
              (lam*gd_min = 1 or 3): fit without starting values, bounded fits and interval coverage.

Writes results/robustness_summary.json.  Run: python scripts/robustness_checks.py [part ...]
"""
import os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares, minimize
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import cyfit
from paperdata import load_data, read_json, write_json
import synthetic_study as SYN
import real_data as RD

A_B, N_B = (0.3, 4.0), (0.0, 0.9)
OUT = os.path.join(HERE, '..', 'results')
TOL = 1e-6
# ROBUSTNESS_FILE writes elsewhere, e.g. to repeat the baseline with another SciPy version:
#   ROBUSTNESS_FILE=results/robustness_baseline_scipy-1.18.1.json python scripts/robustness_checks.py baseline
FILE = os.environ.get('ROBUSTNESS_FILE') or os.path.join(OUT, 'robustness_summary.json')


def real():
    return {'ps285k': load_data('ps285k'), 'skalak': load_data('skalak')}


def synthetic_data(case, w, eps, rep):
    """Same data as scripts/synthetic_study.py (noise drawn first from the same seed)."""
    ratio, a, n = SYN.CASES[case]
    rng = np.random.default_rng([ord(case), w, int(eps * 1000), rep])
    gd = np.logspace(-1, -1 + w, 8 * w + 1)
    true = np.array([1.0, ratio, 1.0, a, n])
    eta = cyfit.cy_eta(gd, *true) * (1 + eps * rng.standard_normal(gd.size))
    return gd, eta, true


def subset_jobs(nrep=5):
    return [(c, w, e, r) for c in SYN.CASES for w in SYN.WINDOWS for e in SYN.NOISE for r in range(nrep)]


# ---------------------------------------------------------------------------- 1
def _vp_polish(D, th0, LW):
    lb = [LW[0], np.log(A_B[0]), N_B[0]]; ub = [LW[1], np.log(A_B[1]), N_B[1]]
    th0 = np.clip(th0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    r = least_squares(lambda th: cyfit.vp_residual(D, th), th0, bounds=(lb, ub), method='trf',
                      xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    return float(np.sum(r.fun ** 2))


def brute(gd, eta, na=81, nn=91, nlam=401, n_polish=20, n_multi=1000, seed=0):
    D = cyfit.Data(gd, eta)
    LW = D.lam_window()
    ag = np.geomspace(*A_B, na); ng = np.linspace(*N_B, nn); L = np.linspace(*LW, nlam)
    Snode = np.empty((na, nn)); knode = np.empty((na, nn), int); nmin = np.empty((na, nn), int)
    for i, a in enumerate(ag):
        S, *_ = cyfit.scan_lambda(D, a, ng, L)
        k = np.argmin(S, axis=1)
        Snode[i] = S[np.arange(nn), k]; knode[i] = k
        loc = (S[:, 1:-1] < S[:, :-2]) & (S[:, 1:-1] < S[:, 2:])
        nmin[i] = loc.sum(axis=1)
    order = np.argsort(Snode, axis=None)[:n_polish]
    S_pol = []
    for idx in order:
        i, j = np.unravel_index(idx, Snode.shape)
        S_pol.append(_vp_polish(D, np.array([L[knode[i, j]], np.log(ag[i]), ng[j]]), LW))
    rng = np.random.default_rng(seed)
    S_ms = [_vp_polish(D, np.array([rng.uniform(*LW), rng.uniform(*np.log(A_B)), rng.uniform(*N_B)]), LW)
            for _ in range(n_multi)]
    return dict(S_grid=float(Snode.min()), S_polish=float(min(S_pol)), S_multi=float(min(S_ms)) if S_ms else np.inf,
                frac_nodes_multi_min=float(np.mean(nmin >= 2)), max_local_min=int(nmin.max()))


def lam_resolution(gd, eta, na, nn, nlam, nfine=4001):
    """Profiled S at every (a, n) node from the algorithm's lam grid vs a dense lam grid."""
    D = cyfit.Data(gd, eta)
    ag = np.geomspace(*A_B, na); ng = np.linspace(*N_B, nn)
    Lc = np.linspace(*D.lam_window(), nlam); Lf = np.linspace(*D.lam_window(), nfine)
    worst = 0.0; nbad = 0; nint = 0
    for a in ag:
        Sc, *_ = cyfit.scan_lambda(D, a, ng, Lc)
        _, sc, _, _, fc, _ = cyfit.root_lambda(D, np.full(nn, a), ng, Lc, Sc)
        Sf, *_ = cyfit.scan_lambda(D, a, ng, Lf)
        _, sf, _, _, ff, _ = cyfit.root_lambda(D, np.full(nn, a), ng, Lf, Sf)
        sf = np.minimum(sf, Sf.min(axis=1))
        rel = sc / sf - 1.0
        worst = max(worst, float(rel.max())); nbad += int(np.sum(rel > 1e-6)); nint += int(np.sum(fc == 0))
    return dict(max_rel_excess=worst, n_nodes_worse=nbad, n_nodes=int(na * nn), n_interior=nint)


def global_one(job):
    gd, eta, true = synthetic_data(*job)
    R = cyfit.fit_cy(gd, eta, na=25, nn=19, nlam=121, log_polish=False)
    B = brute(gd, eta, na=61, nn=61, nlam=241, n_polish=20, n_multi=100,
              seed=[ord(job[0]), job[1], int(job[2] * 1000), job[3], 99])
    Lr = lam_resolution(gd, eta, 25, 19, 121, nfine=2001)
    S0 = R['fit_w']['S']
    Sref = min(B['S_polish'], B['S_multi'])
    return dict(job=list(job), S_ours=float(S0), S_brute=float(Sref), ratio=float(S0 / Sref),
                frac_multi=B['frac_nodes_multi_min'], max_local_min=B['max_local_min'],
                lam_rel_excess=Lr['max_rel_excess'], lam_nodes_worse=Lr['n_nodes_worse'])


def part_global(pool):
    out = {}
    for tag, (gd, eta) in real().items():
        t0 = time.perf_counter()
        R = cyfit.fit_cy(gd, eta, log_polish=False)
        B = brute(gd, eta)
        out[tag] = dict(S_ours=float(R['fit_w']['S']), **B, ratio=float(R['fit_w']['S'] / min(B['S_polish'], B['S_multi'])),
                        lam_resolution=lam_resolution(gd, eta, 41, 46, 161),
                        window={f'{w0:g}_{w1:g}': float(cyfit.fit_cy(gd, eta, window=(w0, w1), log_polish=False)['fit_w']['S'])
                                for (w0, w1) in [(1e-1, 1e1), (1e-2, 1e2), (1e-3, 1e3), (1e-4, 1e4)]},
                        lam_grid={str(k): float(cyfit.fit_cy(gd, eta, nlam=k, log_polish=False)['fit_w']['S'])
                                  for k in (41, 81, 161, 321, 641)},
                        an_grid={f'{a}x{b}': float(cyfit.fit_cy(gd, eta, na=a, nn=b, log_polish=False)['fit_w']['S'])
                                 for a, b in [(7, 6), (13, 10), (25, 19), (41, 46), (61, 91)]},
                        t_s=time.perf_counter() - t0)
        print('global', tag, out[tag]['ratio'], flush=True)
    rows = pool.map(global_one, subset_jobs(5), chunksize=2)
    r = np.array([x['ratio'] for x in rows])
    out['synthetic'] = dict(n=len(rows), ratio_min=float(r.min()), ratio_max=float(r.max()),
                            n_ours_worse=int(np.sum(r > 1 + TOL)),
                            frac_nodes_multi_min_max=float(max(x['frac_multi'] for x in rows)),
                            frac_nodes_multi_min_mean=float(np.mean([x['frac_multi'] for x in rows])),
                            n_sets_with_multi_min=int(sum(x['frac_multi'] > 0 for x in rows)),
                            lam_rel_excess_max=float(max(x['lam_rel_excess'] for x in rows)),
                            lam_nodes_worse_total=int(sum(x['lam_nodes_worse'] for x in rows)),
                            rows=rows)
    return out


# ---------------------------------------------------------------------------- 2
def admissible(p):
    e0, ei, lam, a, n = p
    return bool(np.all(np.isfinite(p)) and ei >= 0 and e0 >= ei and lam > 0 and a > 0 and 0 <= n < 1)


def textbook_eta(gd, eta0, etainf, lam, a, n):
    """The model as a user would code it for curve_fit: (lam*gd)**a overflows for large a.

    cyfit.cy_eta evaluates the same expression in log space.  The baseline uses this
    form because it stands for common practice; with overflow-safe evaluation
    (safe=True below) the unbounded method succeeds more often.
    """
    return etainf + (eta0 - etainf) * (1.0 + (lam * gd) ** a) ** ((n - 1.0) / a)


def lm_unbounded(D, p0, Smin, safe=False):
    model = cyfit.cy_eta if safe else textbook_eta

    def r(p):
        with np.errstate(all='ignore'):
            v = model(D.gd, *p) / D.eta - 1.0
        return np.where(np.isfinite(v), v, 1e6)
    try:
        res = least_squares(r, np.asarray(p0, float), method='lm', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=5000)
        p = res.x; S = float(np.sum(res.fun ** 2))
    except Exception:
        return 'failed'
    if not np.isfinite(S) or S >= 1e10:
        return 'failed'
    if not admissible(p):
        return 'inadmissible'
    return 'success' if S <= Smin * (1 + TOL) else 'local'


def classify(D, Smin, starts, safe=False):
    c = [lm_unbounded(D, p0, Smin, safe) for p0 in starts]
    return {k: float(np.mean([x == k for x in c])) for k in ('success', 'local', 'inadmissible', 'failed')}


def baseline_one(job, safe=False):
    gd, eta, true = synthetic_data(*job)
    D = cyfit.Data(gd, eta)
    Smin = cyfit.fit_cy(gd, eta, na=25, nn=19, nlam=121, log_polish=False)['fit_w']['S']
    rng = np.random.default_rng(7)
    return dict(job=list(job), ones=lm_unbounded(D, np.ones(5), Smin, safe), hand=lm_unbounded(D, cyfit.hand_start(D), Smin, safe),
                rand=classify(D, Smin, [cyfit.random_start(D, rng) for _ in range(20)], safe))


def baseline_one_safe(job):
    return baseline_one(job, safe=True)


def _baseline(pool, safe):
    out = {}
    for tag, (gd, eta) in real().items():
        D = cyfit.Data(gd, eta)
        Smin = cyfit.fit_cy(gd, eta, log_polish=False)['fit_w']['S']
        rng = np.random.default_rng(1)
        out[tag] = dict(ones=lm_unbounded(D, np.ones(5), Smin, safe), hand=lm_unbounded(D, cyfit.hand_start(D), Smin, safe),
                        rand=classify(D, Smin, [cyfit.random_start(D, rng) for _ in range(200)], safe))
        print('baseline', 'safe' if safe else 'textbook', tag, out[tag], flush=True)
    rows = pool.map(baseline_one_safe if safe else baseline_one,
                    [(c, w, e, r) for c in SYN.CASES for w in SYN.WINDOWS for e in SYN.NOISE for r in range(10)], chunksize=4)
    out['synthetic'] = dict(n=len(rows),
                            ones={k: float(np.mean([x['ones'] == k for x in rows])) for k in ('success', 'local', 'inadmissible', 'failed')},
                            hand={k: float(np.mean([x['hand'] == k for x in rows])) for k in ('success', 'local', 'inadmissible', 'failed')},
                            rand={k: float(np.mean([x['rand'][k] for x in rows])) for k in ('success', 'local', 'inadmissible', 'failed')})
    return out


def part_baseline(pool):
    # the model coded as for curve_fit (common practice), and the same runs with overflow-safe evaluation
    import scipy
    out = _baseline(pool, safe=False)
    out['overflow_safe'] = _baseline(pool, safe=True)
    # MINPACK runs from poor starts depend on the SciPy version: record the versions used
    out['versions'] = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__)
    return out


# ---------------------------------------------------------------------------- 3
def diagnostics(r):
    s = np.sign(r); s = s[s != 0]
    npos, nneg = int(np.sum(s > 0)), int(np.sum(s < 0)); N = npos + nneg
    runs = 1 + int(np.sum(s[1:] != s[:-1]))
    mu = 2 * npos * nneg / N + 1
    var = 2 * npos * nneg * (2 * npos * nneg - N) / (N ** 2 * (N - 1))
    z = (runs - mu) / np.sqrt(var)
    rc = r - r.mean()
    return dict(m=int(len(r)), runs=runs, runs_expected=float(mu), runs_z=float(z), runs_p=float(2 * norm.sf(abs(z))),
                lag1=float(np.sum(rc[1:] * rc[:-1]) / np.sum(rc ** 2)),
                durbin_watson=float(np.sum(np.diff(r) ** 2) / np.sum(r ** 2)),
                rms=float(np.sqrt(np.mean(r ** 2))), max_abs=float(np.abs(r).max()))


def _boot_fit(args):
    gd, eta_star = args
    f = cyfit.fit_cy(gd, eta_star, log_polish=False)['fit_w']
    return [f['eta0'], f['etainf'], f['lam'], f['a'], f['n'], float(f['at_a_bound'] or f['at_n_bound'] or f['at_lam_bound'])]


def part_residuals(pool, B=400, blocks=None):
    # blocks may be run separately (env BOOT_BLOCKS="1" then "6"); earlier results are kept
    if blocks is None:
        blocks = tuple(int(b) for b in os.environ.get('BOOT_BLOCKS', '1,4,6,8').split(','))
    prev = read_json(FILE).get('residuals', {}) if os.path.exists(FILE) else {}
    out = {}
    for tag, (gd, eta) in real().items():
        S = read_json(os.path.join(OUT, f'{tag}_summary.json'))
        fw = S['fit_w']
        p = np.array([fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']])
        o = np.argsort(gd); gd, eta = gd[o], eta[o]
        ehat = cyfit.cy_eta(gd, *p)
        r = ehat / eta - 1.0
        out[tag] = dict(diagnostics=diagnostics(r))
        if tag != 'ps285k':
            continue
        # residual bootstrap in the multiplicative error model eta = eta_model (1 + e)
        e = eta / ehat - 1.0; e = e - e.mean(); m = len(e)
        boot = {}
        for b in blocks:
            rng = np.random.default_rng(100 + b)
            jobs = []
            for _ in range(B):
                if b == 1:
                    es = e[rng.integers(0, m, m)]
                else:
                    starts = rng.integers(0, m - b + 1, int(np.ceil(m / b)))
                    es = np.concatenate([e[s:s + b] for s in starts])[:m]
                jobs.append((gd, ehat * (1 + es)))
            X = np.array(pool.map(_boot_fit, jobs, chunksize=8))
            boot[str(b)] = {k: np.percentile(X[:, i], [2.5, 97.5]).tolist() for i, k in enumerate(['eta0', 'etainf', 'lam', 'a', 'n'])}
            boot[str(b)]['frac_at_bound'] = float(X[:, 5].mean())
            # flow-rate band of the bootstrap fits (2.5 to 97.5 %) at the wall stresses of the flow-rate band
            M = np.load(os.path.join(OUT, f'{tag}_maps.npz'))
            Q = cyfit.apparent_shear_rate(X[:, :5], M['tau_w'])
            qlo, qhi = np.percentile(Q, [2.5, 97.5], axis=0)
            gw = M['gw']; g0, g1 = M['gd_range']; inw = (gw >= g0) & (gw <= g1); j = int(np.argmin(np.abs(gw - g0 / 10)))
            prof = M['gapp_hi'] / M['gapp_lo']
            boot[str(b)]['flow_ratio'] = dict(in_window_max=float((qhi / qlo)[inw].max()), one_decade_below=float(qhi[j] / qlo[j]),
                                              profile_in_window_max=float(prof[inw].max()), profile_one_decade_below=float(prof[j]))
            print('bootstrap', tag, b, boot[str(b)]['n'], flush=True)
        boot = {**prev.get(tag, {}).get('bootstrap', {}).get('intervals', {}), **boot}
        out[tag]['bootstrap'] = dict(B=B, block_lengths=sorted(int(k) for k in boot), intervals=boot,
                                     profile={k: [S['profile95_exact'][k]['lo'], S['profile95_exact'][k]['hi']]
                                              for k in ['eta0', 'etainf', 'lam', 'a', 'n']})
    return out


# ---------------------------------------------------------------------------- 4
PARS = {'n': 4, 'lam': 2, 'eta0': 0, 'etainf': 1, 'a': 3}


def _th_true(which, true):
    lnlam, lna, n = np.log(true[2]), np.log(true[3]), true[4]
    return {'a': np.array([lnlam, n]), 'n': np.array([lnlam, lna]), 'lam': np.array([lna, n]),
            'eta0': np.array([lnlam, lna, n]), 'etainf': np.array([lnlam, lna, n])}[which]


def coverage_one(job):
    gd, eta, true = synthetic_data(*job)
    R = cyfit.fit_cy(gd, eta, na=25, nn=19, nlam=121, log_polish=False)
    D, fw = R['D'], R['fit_w']
    Smin = min(fw['S'], R['S_min'])
    thr = cyfit.thresholds(Smin, D.m, 1)
    res = dict(job=list(job))
    for which, k in PARS.items():
        v = true[k]
        S1 = cyfit.profile_value_global(D, which, v, cyfit._th_from_fit(which, fw), A_B, N_B)[0]
        S2 = cyfit.profile_value(D, which, v, _th_true(which, true), A_B, N_B)[0]
        res['prof_' + which] = float(min(S1, S2) <= thr)
    try:
        p, se, ci, C = cyfit.wald_intervals(D, fw)
        for which, k in PARS.items():
            ok = np.all(np.isfinite(ci[k]))
            res['wald_' + which] = float(ok and ci[k, 0] <= true[k] <= ci[k, 1]) if ok else np.nan
    except np.linalg.LinAlgError:
        for which in PARS:
            res['wald_' + which] = np.nan
    return res


def part_coverage(pool):
    # cases may be run separately (env COV_CASES="A" etc.); earlier results are kept
    cases = os.environ.get('COV_CASES', ','.join(SYN.CASES)).split(',')
    jobs = [(c, w, e, r) for c in cases for w in SYN.WINDOWS for e in SYN.NOISE for r in range(SYN.NREP)]
    rows = pool.map(coverage_one, jobs, chunksize=4)
    out = dict(read_json(FILE).get('coverage', {}).get('by_combination', {})) if os.path.exists(FILE) else {}
    for c in cases:
        for w in SYN.WINDOWS:
            for e in SYN.NOISE:
                X = [x for x in rows if x['job'][:3] == [c, w, e]]
                out[f'{c}_w{w}_e{int(e*100)}'] = {key: float(np.nanmean([x[key] for x in X])) for key in X[0] if key != 'job'}
                out[f'{c}_w{w}_e{int(e*100)}'].update({'wald_nan_' + k: float(np.mean([np.isnan(x['wald_' + k]) for x in X]))
                                                       for k in PARS})
    summ = {}
    for key in ['prof_' + k for k in PARS] + ['wald_' + k for k in PARS]:
        v = np.array([d[key] for d in out.values() if key in d])   # cases run separately may lag behind
        summ[key] = [float(v.min()), float(np.median(v)), float(v.max())]
    return dict(by_combination=out, range_min_median_max=summ, nrep=SYN.NREP)


# ---------------------------------------------------------------------------- 5
def part_flow(pool):
    out = {}
    for tag, (gd, eta) in real().items():
        S = read_json(os.path.join(OUT, f'{tag}_summary.json'))
        D = cyfit.Data(gd, eta); R = {'D': D}
        fw = S['fit_w']; pb = np.array([fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']])
        tw = np.load(os.path.join(OUT, f'{tag}_maps.npz'))['tau_w']   # the wall stresses of the flow-rate band
        gw = cyfit.wall_shear_rate(pb[None, :], tw)[0]
        i = int(np.argmin(np.abs(gw - D.gd.min()))); j = int(np.argmin(np.abs(gw - D.gd.min() / 10)))
        t2 = tw[[i, j]]
        res = dict(tau_w=t2.tolist(), gw=gw[[i, j]].tolist(), thr1=S['thresholds']['1'])
        for nz in (41, 61):
            C = RD.profile_cloud(R, S, nz=nz)
            Q = cyfit.apparent_shear_rate(np.vstack([pb, C]), t2)
            res[f'cloud{nz}'] = dict(n_sets=int(len(C)), ratio=(Q.max(0) / Q.min(0)).tolist())
            if nz == 41:
                Q41, C41 = Q, np.vstack([pb, C])
        # constrained optimisation of ln Q at each wall stress, from the extreme points of the cloud
        thr = S['thresholds']['1']
        sc = max(fw['etainf'], 1e-3 * D.eta.min())

        def unpack(x):
            return np.array([10 ** x[0], x[1] * sc, np.exp(x[2]), np.exp(x[3]), x[4]])

        def pack(p):
            return np.array([np.log10(p[0]), p[1] / sc, np.log(p[2]), np.log(p[3]), p[4]])
        for wtag, up in (('window', 1e2), ('sisko', 1e6)):
          # 'window': lam within the search window of the paper (as the profile set);
          # 'sisko': lam up to 1e6/gd_min, which approaches the Sisko limit lam -> infinity
          LW = D.lam_window(1e-2, up)
          bnds = [(None, None), (0, None), LW, tuple(np.log(A_B)), N_B]
          opt, at_a = [], []
          for col in range(2):
            ext, pars = [], []
            for sgn in (1, -1):
                def f(x, sgn=sgn, col=col):
                    try:
                        return -sgn * np.log(cyfit.apparent_shear_rate(unpack(x)[None, :], t2[col:col + 1],
                                                                       gd_lo=1e-18, gd_hi=1e12)[0, 0])
                    except ValueError:
                        # trial point whose flow curve does not reach the wall stress (far outside
                        # the 95 % set): a large objective keeps the optimiser away from it
                        return 1e3
                cons = {'type': 'ineq', 'fun': lambda x: 1.0 - cyfit.S_w_params(D, unpack(x))[0] / thr}
                k0 = np.argsort(sgn * Q41[:, col])[::-1][:3]
                best, bp = None, None
                for k in k0:
                    x0 = pack(C41[k]); x0[2] = min(x0[2], LW[1] - 1e-6)
                    r = minimize(f, x0, method='SLSQP', bounds=bnds, constraints=[cons],
                                 options=dict(maxiter=500, ftol=1e-12))
                    feas = cyfit.S_w_params(D, unpack(r.x))[0] <= thr * (1 + 1e-6)
                    val, pv = (np.exp(-f(r.x) * sgn), unpack(r.x)) if feas else (Q41[k, col], C41[k])
                    if best is None or sgn * val > sgn * best:
                        best, bp = val, pv
                ext.append(best); pars.append(bp)
            opt.append(max(ext) / min(ext))
            at_a.append([bool(np.isclose(q[3], A_B[1], rtol=1e-4) or np.isclose(q[3], A_B[0], rtol=1e-4)) for q in pars])
          res['optimised_ratio_' + wtag] = opt
          res['extremes_at_a_bound_' + wtag] = at_a
        out[tag] = res
        print('flow', tag, res, flush=True)
    return out


# ---------------------------------------------------------------------------- 6
def part_mc(pool):
    gd, eta = real()['ps285k']
    S = read_json(os.path.join(OUT, 'ps285k_summary.json'))
    D = cyfit.Data(gd, eta); fw = S['fit_w']; Smin = S['S_min_w']
    ps = np.array([fw['eta0'], fw['etainf'], fw['lam'], fw['a'], fw['n']])
    out = {}
    for name in ('wide', 'lam_excluded'):
        lo, hi = RD.kim_boxes(ps)[name]
        r = [cyfit.kim_mc(D, lo, hi, np.random.default_rng(2000 + s), n_samp=20000)[1] / Smin for s in range(5)]
        out[name] = [float(min(r)), float(max(r))]
    print('mc', out, flush=True)
    return out


# ---------------------------------------------------------------------------- 7
def sisko_residual(D, n):
    """S_w of the Sisko limit eta = eta_inf + K gd^(n-1) with eta_inf, K >= 0 (the limit lam -> infinity)."""
    u, v = 1.0 / D.eta, D.gd ** (n - 1.0) / D.eta
    A = np.c_[u, v]
    c, *_ = np.linalg.lstsq(A, np.ones(D.m), rcond=None)
    if c.min() >= 0:
        return float(np.sum((A @ c - 1.0) ** 2))
    return float(min(np.sum((max(0.0, col.sum() / (col @ col)) * col - 1.0) ** 2) for col in (u, v)))


def part_sisko(pool):
    """Nodes without an interior root: value at the upper end of the lam window against the
    infimum over larger lam (ten further decades and the Sisko limit)."""
    out = {}
    for tag, (gd, eta) in real().items():
        D = cyfit.Data(gd, eta); S0 = read_json(os.path.join(OUT, f'{tag}_summary.json'))
        M = np.load(os.path.join(OUT, f'{tag}_maps.npz'))
        S, hi, ag, ng = M['Smap'], M['flag'] == 1, M['a_grid'], M['n_grid']
        Sinf = np.array([sisko_residual(D, n) for n in ng])
        Lx = np.linspace(D.lam_window()[1], D.lam_window()[1] + np.log(1e10), 401)
        Sext = np.array([np.minimum(cyfit.scan_lambda(D, a, ng, Lx)[0].min(axis=1), Sinf) for a in ag])
        exc = S / Sext - 1.0
        thr2 = S0['thresholds']['2']
        reg, reg_ext = S <= thr2, np.where(hi, Sext, S) <= thr2
        big = hi & (ag[:, None] >= 1.0)
        out[tag] = dict(n_noroot=int(hi.sum()), n_lower_edge=int((M['flag'] == -1).sum()),
                        max_excess=float(exc[hi].max()), max_excess_a_ge_1=float(exc[big].max()) if big.any() else 0.0,
                        frac_excess_gt_1pc=float((exc[hi] > 0.01).mean()),
                        region_nodes=int(reg.sum()), region_nodes_extended=int(reg_ext.sum()),
                        region_n_max=float(ng[reg.any(0)].max()), region_n_max_extended=float(ng[reg_ext.any(0)].max()),
                        min_extended_over_Smin=float(np.where(hi, Sext, S).min() / S0['S_min_w']))
        print('sisko', tag, out[tag], flush=True)
    return out


def part_bisection(pool):
    """Time constant at the optimal exponents: bisection on F against direct minimisation of S_p (Brent)."""
    from scipy.optimize import minimize_scalar
    out = {}
    for tag, (gd, eta) in real().items():
        D = cyfit.Data(gd, eta); fw = read_json(os.path.join(OUT, f'{tag}_summary.json'))['fit_w']
        a, n = fw['a'], fw['n']
        L = np.linspace(*D.lam_window(), 161)
        Sg, *_ = cyfit.scan_lambda(D, a, np.array([n]), L)
        lnl = cyfit.root_lambda(D, np.array([a]), np.array([n]), L, Sg)[0][0]
        k = int(np.argmin(Sg[0]))
        r = minimize_scalar(lambda l: float(cyfit.determinant(D, l, a, n)[1]), bracket=(L[k - 1], L[k], L[k + 1]),
                            method='brent', tol=1e-15)
        lo, hi = L[k - 1], L[k + 1]
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cyfit.determinant(D, mid, a, n)[0] < 0 else (lo, mid)
        out[tag] = dict(lnlam_bisection=float(lnl), brent_minus_bisection=float(r.x - lnl), brent_nfev=int(r.nfev),
                        bisection60_minus_200=float(lnl - 0.5 * (lo + hi)))
        print('bisection', tag, out[tag], flush=True)
    return out


# ---------------------------------------------------------------------------- 8
TRUNC_X0 = [1.0, 3.0]      # lowest shear rate, lam*gd_min: the data start at or beyond the transition
TRUNC_NREP = 100


def truncated_data(x0, eps, rep):
    """Blood-like set B over three decades starting at lam*gd = x0 (25 points)."""
    ratio, a, n = SYN.CASES['B']
    rng = np.random.default_rng([84, int(x0 * 10), int(eps * 1000), rep])
    gd = np.logspace(np.log10(x0), np.log10(x0) + 3, 25)
    true = np.array([1.0, ratio, 1.0, a, n])
    return gd, cyfit.cy_eta(gd, *true) * (1 + eps * rng.standard_normal(gd.size)), true, rng


def truncated_one(job):
    gd, eta, true, rng = truncated_data(*job)
    R = cyfit.fit_cy(gd, eta, log_polish=False)        # default grid
    D, fw = R['D'], R['fit_w']
    lam_hi = np.exp(D.lam_window()[1]) * (1 + 1e-9)
    runs = [cyfit.lm_fit(D, cyfit.hand_start(D))] + [cyfit.lm_fit(D, cyfit.random_start(D, rng)) for _ in range(SYN.NSTART)]
    Sr = np.array([r[1] for r in runs]); lam = np.array([r[0][2] for r in runs]); e0 = np.array([r[0][0] for r in runs])
    inside = lam <= lam_hi
    S_in = Sr[inside].min() if inside.any() else np.inf       # bounded fits that stay inside the lam window
    S_ref = min(fw['S'], Sr.min())
    near = Sr[1:] <= 1.01 * S_ref                                 # random starts within 1 % of the lowest residual
    dec = lambda v: float(np.log10(v.max() / v.min())) if v.size > 1 else 0.0
    res = dict(job=list(job), ours_success=float(fw['S'] <= S_ref * (1 + TOL)), ours_excess=float(fw['S'] / S_ref - 1),
               ours_excess_inside=float(max(0.0, fw['S'] / min(S_in, fw['S']) - 1)),
               lower_only_outside=float(fw['S'] > S_ref * (1 + TOL) and fw['S'] <= S_in * (1 + TOL)),
               hand_success=float(Sr[0] <= S_ref * (1 + TOL)), rand_success=float(np.mean(Sr[1:] <= S_ref * (1 + TOL))),
               rand_outside=float(np.mean(~inside[1:])), rand_near=float(near.mean()),
               lam_spread_dec=dec(lam[1:][near]), eta0_spread_dec=dec(e0[1:][near]),
               flag_noroot=float(R['global_best_is_edge'] or not R['any_interior']),
               flag_any=float(R['global_best_is_edge'] or fw['at_lam_bound'] or fw['at_a_bound'] or fw['at_n_bound']),
               lam_at_bound=float(fw['at_lam_bound']), a_at_bound=float(fw['at_a_bound']))
    thr = cyfit.thresholds(min(fw['S'], R['S_min']), D.m, 1)
    for which, k in PARS.items():
        S1 = cyfit.profile_value_global(D, which, true[k], cyfit._th_from_fit(which, fw), A_B, N_B)[0]
        S2 = cyfit.profile_value(D, which, true[k], _th_true(which, true), A_B, N_B)[0]
        res['prof_' + which] = float(min(S1, S2) <= thr)
    return res


def part_truncated(pool):
    # the two starting points may be run separately (env TRUNC_X0="1" then "3"); earlier results are kept
    x0s = [float(v) for v in os.environ.get('TRUNC_X0', ','.join(str(v) for v in TRUNC_X0)).split(',')]
    rows = pool.map(truncated_one, [(x0, e, r) for x0 in x0s for e in SYN.NOISE for r in range(TRUNC_NREP)], chunksize=4)
    out = dict(read_json(FILE).get('truncated', {}).get('by_combination', {})) if os.path.exists(FILE) else {}
    for x0 in x0s:
        for e in SYN.NOISE:
            X = [x for x in rows if x['job'][:2] == [x0, e]]
            d = {k: float(np.mean([x[k] for x in X])) for k in X[0] if k != 'job'}
            d.update(ours_excess_max=float(max(x['ours_excess'] for x in X)), ours_excess_inside_max=float(max(x['ours_excess_inside'] for x in X)),
                     n_lower_inside=int(sum(x['ours_excess_inside'] > TOL for x in X)),
                     lam_spread_dec_max=float(max(x['lam_spread_dec'] for x in X)), eta0_spread_dec_max=float(max(x['eta0_spread_dec'] for x in X)),
                     n_spread_gt_1dec=int(sum(x['lam_spread_dec'] > 1 for x in X)),
                     n_spread_unflagged=int(sum(x['lam_spread_dec'] > 1 and not x['flag_any'] for x in X)))
            out[f'x{x0:g}_e{int(e*100)}'] = d
            print('truncated', x0, e, {k: round(v, 4) for k, v in d.items()}, flush=True)
    return dict(by_combination=out, nrep=TRUNC_NREP, x0=TRUNC_X0, decades=3, points=25, case='B')


if __name__ == '__main__':
    parts = sys.argv[1:] or ['global', 'baseline', 'residuals', 'coverage', 'flow', 'mc', 'sisko', 'bisection', 'truncated']
    summ = read_json(FILE) if os.path.exists(FILE) else {}
    with Pool(os.cpu_count()) as pool:
        for p in parts:
            t0 = time.time()
            summ[p] = globals()['part_' + p](pool)
            summ.setdefault('wall_time_s', {})[p] = time.time() - t0
            write_json(summ, FILE)
            print(p, 'done in %.0f s' % (time.time() - t0), flush=True)
