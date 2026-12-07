"""cyfit: least-squares fitting of the Carreau-Yasuda model without starting values.

Model (five-parameter form of Bird, Armstrong and Hassager):
    eta(gd) = eta_inf + (eta0 - eta_inf) * [1 + (lam*gd)**a]**((n-1)/a)

Method: eta_inf and Delta = eta0 - eta_inf enter linearly and are eliminated
exactly (variable projection); at fixed (a, n) the least-squares time constant
lam is a root of a 3x3 determinant F(lam) (Mullineux-type consistency
condition); (a, n) are scanned on a bounded grid.  No starting values or
search intervals are needed for eta0, eta_inf or lam.

Objective: relative-weighted least squares, S_w = sum[(eta_model - eta_i)/eta_i]^2.
A local polish on the log10 residuals follows (S_log).
"""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import f as fdist, t as tdist

P_MODEL = 5


def cy_eta(gd, eta0, etainf, lam, a, n):
    gd = np.asarray(gd, float)
    return etainf + (eta0 - etainf) * g_fun(lam * gd, a, n)


def _ln1p_xa(x, a):
    """ln(1 + x^a) and z = a ln x, computed without forming x^a (no overflow for large x)."""
    with np.errstate(divide='ignore'):
        z = a * np.log(x)
    return np.logaddexp(0.0, z), z


def g_fun(x, a, n):
    """Shape function g = [1 + x^a]^((n-1)/a), x = lam*gd, evaluated in log space."""
    l1, _ = _ln1p_xa(x, a)
    return np.exp((n - 1.0) / a * l1)


def psi_fun(x, a, n):
    """psi = lam * dg/dlam = (n-1) u (1+u)^((n-1)/a - 1) = (n-1) [u/(1+u)] g, u = x^a."""
    l1, z = _ln1p_xa(x, a)
    return (n - 1.0) * expit(z) * np.exp((n - 1.0) / a * l1)


class Data:
    """Flow-curve data with the column scalings used by the method."""

    def __init__(self, gd, eta):
        self.gd = np.asarray(gd, float).ravel()
        self.eta = np.asarray(eta, float).ravel()
        if self.gd.shape != self.eta.shape:
            raise ValueError(f"gd and eta differ in length ({self.gd.size} and {self.eta.size})")
        if not (np.all(np.isfinite(self.gd)) and np.all(np.isfinite(self.eta))):
            raise ValueError("shear rates and viscosities must be finite numbers")
        if np.any(self.gd <= 0) or np.any(self.eta <= 0):
            raise ValueError("shear rates and viscosities must be positive")
        if self.gd.size < P_MODEL + 1:
            raise ValueError(f"at least {P_MODEL + 1} points are needed to fit five parameters, got {self.gd.size}")
        n_distinct = int(np.unique(self.gd).size)
        if n_distinct < P_MODEL:
            raise ValueError(f"at least {P_MODEL} distinct shear rates are needed to fit five parameters, got {n_distinct}")
        order = np.argsort(self.gd)
        self.gd, self.eta = self.gd[order], self.eta[order]
        self.m = len(self.gd)
        U = 1.0 / self.eta
        self.nU = np.sqrt(np.sum(U * U))
        self.Ut = U / self.nU
        self.bU = self.Ut.sum()

    def lam_window(self, below=1e-2, above=1e2):
        """ln(lam) window: two decades beyond 1/gd_max and 1/gd_min."""
        return np.log(below / self.gd.max()), np.log(above / self.gd.min())


def _linsolve(D, V):
    """Weighted linear least squares for (eta_inf, Delta) at fixed (lam, a, n).

    V = g/eta with shape (..., m).  Returns S_w, eta_inf, Delta, con, rho, bv, Vt, nV, newt
    where con marks nodes where the constraint eta_inf >= 0 is active and newt
    nodes where Delta >= 0 is active (Newtonian edge, S_w independent of lam).
    """
    nV = np.sqrt(np.sum(V * V, axis=-1))
    Vt = V / nV[..., None]
    rho = np.sum(D.Ut * Vt, axis=-1)
    bv = np.sum(Vt, axis=-1)
    bu = D.bU
    det = 1.0 - rho ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        ei = (bu - rho * bv) / det
        dd = (bv - rho * bu) / det
        S_unc = D.m - ei * bu - dd * bv
    # non-negativity of eta_inf and Delta: if the unconstrained solution is
    # infeasible, the optimum lies on one of the two edges eta_inf = 0 or Delta = 0
    S_con = D.m - bv ** 2          # eta_inf = 0, Delta = bv (> 0)
    S_newt = D.m - bu ** 2         # Delta = 0, eta_inf = bu (Newtonian)
    infeas = (ei < 0) | (dd < 0) | (det < 1e-13) | ~np.isfinite(ei) | ~np.isfinite(dd)
    use_newt = infeas & (S_newt < S_con)
    con = infeas & ~use_newt
    S = np.where(con, S_con, np.where(use_newt, S_newt, S_unc))
    # S_w >= 0; the closed forms m - ... can round to about -1e-15 on exact data
    S = np.maximum(S, 0.0)
    ei = np.where(con, 0.0, np.where(use_newt, bu, ei))
    dd = np.where(con, bv, np.where(use_newt, 0.0, dd))
    return S, ei / D.nU, dd / nV, con, rho, bv, Vt, nV, use_newt


def determinant(D, lnlam, a, n, branch='auto'):
    """Scaled consistency determinant F(lam) and the profiled S_w.

    lnlam, a, n broadcast to a common shape (...).  For the unconstrained
    branch F = det[[1, rho, -bu], [rho, 1, -bv], [pu, pv, -bp]] with
    unit-normalized columns U~ = (1/eta)/|.|, V~ = (g/eta)/|.|, Psi~ = (psi/eta)/|.|.
    On the branch with eta_inf = 0 active, F = det[[1, -bv], [pv, -bp]].
    On the Newtonian edge (Delta = 0 active) S_w does not depend on lam and F = 0.
    Returns F, S, eta_inf, Delta, con, F_identity (= det G * sum Psi~ r).
    """
    lnlam, a, n = np.broadcast_arrays(np.asarray(lnlam, float), np.asarray(a, float), np.asarray(n, float))
    x = np.exp(lnlam)[..., None] * D.gd
    aa, nn = a[..., None], n[..., None]
    V = g_fun(x, aa, nn) / D.eta
    S, ei, dd, con, rho, bv, Vt, nV, newt = _linsolve(D, V)
    Ps = psi_fun(x, aa, nn) / D.eta
    nP = np.sqrt(np.sum(Ps * Ps, axis=-1))[..., None]
    Pt = np.divide(Ps, nP, out=np.zeros_like(Ps), where=nP > 0)   # psi = 0 everywhere (n = 1): F = 0
    pu = np.sum(Pt * D.Ut, axis=-1)
    pv = np.sum(Pt * Vt, axis=-1)
    bp = np.sum(Pt, axis=-1)
    bu = D.bU
    F_unc = (-bp + bv * pv + rho ** 2 * bp - rho * bv * pu - bu * rho * pv + bu * pu)
    F_con = -bp + bv * pv
    if branch == 'unc':
        F = F_unc
    elif branch == 'con':
        F = F_con
    else:
        F = np.where(newt, 0.0, np.where(con, F_con, F_unc))
    # identity check: F_unc = (1 - rho^2) * sum Psi~ r on the unconstrained solution
    with np.errstate(divide='ignore', invalid='ignore'):
        eiu = (bu - rho * bv) / (1 - rho ** 2)
        ddu = (bv - rho * bu) / (1 - rho ** 2)
        F_id = (1 - rho ** 2) * (eiu * pu + ddu * pv - bp)
    return F, S, ei, dd, con, F_id


def scan_lambda(D, a, n, L):
    """S_w profiled over (eta_inf, Delta) on the ln(lam) grid L for every n in n (fixed a).

    Returns arrays of shape (len(n), len(L)): S, eta_inf, Delta, con.
    """
    n = np.atleast_1d(np.asarray(n, float))
    x = np.exp(L)[None, :, None] * D.gd[None, None, :]
    V = g_fun(x, a, n[:, None, None]) / D.eta
    S, ei, dd, con, *_ = _linsolve(D, V)
    return S, ei, dd, con


def root_lambda(D, a, n, L, S_grid, n_bisect=60):
    """Locate the profiled optimum in lam for each node by bisection on F.

    a, n: arrays (N,);  S_grid: (N, K) profiled S on the grid L.
    Returns lnlam*, S*, eta_inf*, Delta*, flag (0 interior root,
    -1 optimum at the small-lam edge, +1 optimum at the large-lam edge).
    """
    a = np.broadcast_to(np.asarray(a, float), S_grid.shape[:1]).copy()
    n = np.broadcast_to(np.asarray(n, float), S_grid.shape[:1]).copy()
    K = len(L)
    k = np.argmin(S_grid, axis=1)
    flag = np.zeros(len(k), int)
    flag[k == 0] = -1
    flag[k == K - 1] = 1
    inner = flag == 0
    lo = L[np.clip(k - 1, 0, K - 1)].copy()
    hi = L[np.clip(k + 1, 0, K - 1)].copy()
    Flo = determinant(D, lo, a, n)[0]
    Fhi = determinant(D, hi, a, n)[0]
    ok = inner & (Flo < 0) & (Fhi > 0)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        Fm = determinant(D, mid, a, n)[0]
        go_hi = Fm < 0          # S still decreasing: root lies above mid
        lo = np.where(ok & go_hi, mid, lo)
        hi = np.where(ok & ~go_hi, mid, hi)
    lnlam = np.where(ok, 0.5 * (lo + hi), L[k])
    _, S, ei, dd, con, _ = determinant(D, lnlam, a, n)
    # never worse than the grid
    Sg = S_grid[np.arange(len(k)), k]
    worse = S > Sg
    if np.any(worse):
        lnlam = np.where(worse, L[k], lnlam)
        _, S, ei, dd, con, _ = determinant(D, lnlam, a, n)
    return lnlam, S, ei, dd, flag, ok


def thresholds(S_min, m, p, P=P_MODEL, level=0.95):
    """Likelihood-ratio (F-type) bound for p profiled parameters (Bates & Watts)."""
    if m <= P:
        raise ValueError(f"confidence bounds need more points than parameters (m = {m}, P = {P})")
    return S_min * (1.0 + p / (m - P) * fdist.ppf(level, p, m - P))


def vp_residual(D, theta):
    """Relative residual vector with eta_inf, Delta eliminated; theta = (ln lam, ln a, n)."""
    lnlam, lna, n = theta
    x = np.exp(lnlam) * D.gd
    V = g_fun(x, np.exp(lna), n) / D.eta
    S, ei, dd, con, *_ = _linsolve(D, V[None, :])
    return ei[0] / D.eta + dd[0] * V - 1.0


def map_minima(Smap, ok, kmax=5):
    """Indices of the local minima of the map among the nodes marked ok, lowest first (at most kmax).

    A node is a local minimum if no neighboring ok node (8 neighbors) has a smaller value.
    """
    P = np.pad(np.where(ok, Smap, np.inf), 1, constant_values=np.inf)
    c = P[1:-1, 1:-1]
    ismin = ok.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                ismin &= c <= P[1 + di:P.shape[0] - 1 + di, 1 + dj:P.shape[1] - 1 + dj]
    idx = np.argwhere(ismin)
    return [tuple(int(v) for v in ij) for ij in idx[np.argsort(c[ismin], kind='stable')][:kmax]]


def check_settings(a_bounds, n_bounds, na=2, nn=2, nlam=3, window=(1e-2, 1e2)):
    """Reject search settings for which the method is not defined."""
    if not (0 < a_bounds[0] < a_bounds[1]):
        raise ValueError(f"a_bounds must satisfy 0 < lower < upper (got {tuple(a_bounds)})")
    if not (0 <= n_bounds[0] < n_bounds[1] <= 0.999):
        raise ValueError(f"n_bounds must satisfy 0 <= lower < upper <= 0.999 (got {tuple(n_bounds)})")
    if na < 2 or nn < 2 or nlam < 3:
        raise ValueError(f"the grid needs na >= 2, nn >= 2 and nlam >= 3 (got {na}, {nn}, {nlam})")
    if not (0 < window[0] < window[1]):
        raise ValueError(f"window must satisfy 0 < window[0] < window[1] (got {tuple(window)})")


def _positive_min(S_fit, Smap):
    """Smallest residual of the fit and the map.  On noise-free data the closed form of S_w
    on the map rounds to zero, so only positive values are used; a positive floor remains."""
    v = np.concatenate([[S_fit], np.ravel(Smap)])
    v = v[np.isfinite(v) & (v > 0)]
    return float(v.min()) if v.size else float(np.finfo(float).tiny)


def fit_cy(gd, eta, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), na=41, nn=46, nlam=161,
           store_grid=False, polish=True, log_polish=True, window=(1e-2, 1e2), n_refine=5):
    """Fit without starting values.  Inputs: data and bounds on (a, n) only.

    window: the ln(lam) search window extends from window[0]/gd_max to window[1]/gd_min.
    n_refine: the local refinement is started from the n_refine lowest local minima of the
    map among the nodes with an interior root, and the lowest result is kept, so that a
    basin whose best node is slightly higher than that of another basin is not missed.
    """
    t0 = time.perf_counter()
    check_settings(a_bounds, n_bounds, na, nn, nlam, window)
    D = Data(gd, eta)
    a_grid = np.geomspace(a_bounds[0], a_bounds[1], na)
    n_grid = np.linspace(n_bounds[0], n_bounds[1], nn)
    LW = D.lam_window(*window)
    L = np.linspace(*LW, nlam)
    Smap = np.empty((na, nn)); LAM = np.empty((na, nn)); EI = np.empty((na, nn)); DD = np.empty((na, nn))
    FLAG = np.empty((na, nn), int); ROOT = np.empty((na, nn), bool)
    if store_grid:
        S3 = np.empty((na, nn, nlam)); EI3 = np.empty_like(S3); DD3 = np.empty_like(S3)
    for i, a in enumerate(a_grid):
        Sg, eig, ddg, cong = scan_lambda(D, a, n_grid, L)
        if store_grid:
            S3[i], EI3[i], DD3[i] = Sg, eig, ddg
        lnl, S, ei, dd, flag, ok = root_lambda(D, np.full(nn, a), n_grid, L, Sg)
        Smap[i], LAM[i], EI[i], DD[i], FLAG[i], ROOT[i] = S, lnl, ei, dd, flag, ok
    t_grid = time.perf_counter() - t0
    interior = FLAG == 0
    gi, gj = tuple(int(v) for v in np.unravel_index(np.argmin(Smap), Smap.shape))
    if interior.any():
        cand = map_minima(Smap, interior, max(1, n_refine))
        if FLAG[gi, gj] != 0 and (gi, gj) not in cand:
            cand.append((gi, gj))
    else:
        cand = [(gi, gj)]
    i0, j0 = cand[0]
    out = dict(D=D, a_grid=a_grid, n_grid=n_grid, L=L, Smap=Smap, lnlam_map=LAM, etainf_map=EI,
               Delta_map=DD, flag_map=FLAG, root_map=ROOT, i0=i0, j0=j0, t_grid=t_grid,
               any_interior=bool(interior.any()), global_best_is_edge=bool(FLAG[gi, gj] != 0))
    if store_grid:
        out.update(S3=S3, EI3=EI3, DD3=DD3)
    th0 = np.array([LAM[i0, j0], np.log(a_grid[i0]), n_grid[j0]])
    out['grid_best'] = dict(lam=np.exp(th0[0]), a=a_grid[i0], n=n_grid[j0], etainf=EI[i0, j0],
                            eta0=EI[i0, j0] + DD[i0, j0], S=Smap[i0, j0])
    if polish:
        lb = [LW[0], np.log(a_bounds[0]), n_bounds[0]]
        ub = [LW[1], np.log(a_bounds[1]), min(n_bounds[1], 0.999)]
        best = None
        for (ic, jc) in cand:
            thc = np.clip([LAM[ic, jc], np.log(a_grid[ic]), n_grid[jc]], np.array(lb) + 1e-9, np.array(ub) - 1e-9)
            rc = least_squares(lambda th: vp_residual(D, th), thc, bounds=(lb, ub), method='trf',
                               xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
            if best is None or rc.cost < best.cost:
                best = rc
        r = best
        out['n_refined'] = len(cand)
        lnlam, lna, n = float(r.x[0]), float(r.x[1]), float(r.x[2])
        best_cost = float(r.cost)
        # In a flat corner near a lambda search bound (Sisko / Newtonian limit), pin to the exact
        # bound if the objective matches within rounding so results and bound flags stay reproducible
        # across SciPy versions.
        if lnlam >= ub[0] - 0.05 or lnlam <= lb[0] + 0.05:
            lam_b = ub[0] if (ub[0] - lnlam) <= (lnlam - lb[0]) else lb[0]
            th2 = np.clip([lna, n], np.array(lb[1:]) + 1e-9, np.array(ub[1:]) - 1e-9)
            re = least_squares(lambda t: vp_residual(D, (lam_b, t[0], t[1])), th2, bounds=(lb[1:], ub[1:]),
                               method='trf', xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
            if re.cost <= best_cost * (1.0 + 1e-10):
                lnlam, lna, n = float(lam_b), float(re.x[0]), float(re.x[1])
                best_cost = float(re.cost)
            if lnlam in (lb[0], ub[0]) and (lna >= ub[1] - 0.02 or lna <= lb[1] + 0.02):
                a_b = ub[1] if (ub[1] - lna) <= (lna - lb[1]) else lb[1]
                th1 = np.clip([n], lb[2] + 1e-9, ub[2] - 1e-9)
                ra = least_squares(lambda t: vp_residual(D, (lnlam, a_b, t[0])), th1, bounds=([lb[2]], [ub[2]]),
                                   method='trf', xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
                if ra.cost <= best_cost * (1.0 + 1e-10):
                    lna, n = float(a_b), float(ra.x[0])
        x = np.exp(lnlam) * D.gd
        V = g_fun(x, np.exp(lna), n) / D.eta
        S, ei, dd, con, *_ = _linsolve(D, V[None, :])
        # the reported S_w is the sum of squared residuals itself, which is accurate also when
        # S_w is tiny (the closed form m - ... loses about 1e-14 to rounding)
        S = np.array([float(np.sum((ei[0] / D.eta + dd[0] * V - 1.0) ** 2))])
        S_root = determinant(D, lnlam, np.exp(lna), n)
        out['fit_w'] = dict(lam=np.exp(lnlam), a=np.exp(lna), n=n, etainf=ei[0], eta0=ei[0] + dd[0],
                            S=S[0], eta_inf_active=bool(con[0]), F_at_opt=float(S_root[0]),
                            at_a_bound=bool(abs(lna - lb[1]) <= 1e-3 or abs(lna - ub[1]) <= 1e-3),
                            at_n_bound=bool(abs(n - lb[2]) <= 1e-4 or abs(n - ub[2]) <= 1e-4),
                            at_lam_bound=bool(abs(lnlam - lb[0]) <= 1e-3 or abs(lnlam - ub[0]) <= 1e-3))
        out['S_min'] = _positive_min(S[0], Smap)
    else:
        out['S_min'] = _positive_min(np.inf, Smap)
    if polish and log_polish:
        fw = out['fit_w']
        out['fit_log'] = log_fit(D, fw, a_bounds, n_bounds)
    out['t_total'] = time.perf_counter() - t0
    return out


def log_fit(D, start, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9)):
    """Local polish on S_log = sum[log10(eta_model/eta_i)]^2 from a given start.

    Parametrized by log10(Delta), eta_inf >= 0, ln lam, ln a and n, so that the
    result stays in the admissible set eta0 >= eta_inf >= 0 of the fit without starting values.
    """
    s = D.eta.min()
    d0 = max(start['eta0'] - start['etainf'], 1e-12 * s)
    p0 = np.array([np.log10(d0), start['etainf'] / s, np.log(start['lam']),
                   np.log(start['a']), start['n']])
    lb = [-np.inf, 0.0, -np.inf, np.log(a_bounds[0]), n_bounds[0]]
    ub = [np.inf, np.inf, np.inf, np.log(a_bounds[1]), min(n_bounds[1], 0.999)]
    p0 = np.clip(p0, np.array(lb) + 1e-12, np.array(ub) - 1e-12)

    def res(p):
        dd, ei, lam, a, n = 10 ** p[0], p[1] * s, np.exp(p[2]), np.exp(p[3]), p[4]
        return np.log10(cy_eta(D.gd, ei + dd, ei, lam, a, n) / D.eta)
    r = least_squares(res, p0, bounds=(lb, ub), method='trf', x_scale='jac',
                      xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000)
    p = r.x
    return dict(eta0=10 ** p[0] + p[1] * s, etainf=p[1] * s, lam=np.exp(p[2]), a=np.exp(p[3]), n=p[4],
                S_log=float(np.sum(r.fun ** 2)), success=bool(r.success))


def S_w_params(D, P):
    """S_w for an array of parameter sets P (k, 5) = (eta0, etainf, lam, a, n)."""
    P = np.atleast_2d(P)
    e = cy_eta(D.gd[None, :], P[:, 0:1], P[:, 1:2], P[:, 2:3], P[:, 3:4], P[:, 4:5])
    return np.sum((e / D.eta - 1.0) ** 2, axis=1)


def S_log_params(D, P):
    P = np.atleast_2d(P)
    e = cy_eta(D.gd[None, :], P[:, 0:1], P[:, 1:2], P[:, 2:3], P[:, 3:4], P[:, 4:5])
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sum(np.log10(e / D.eta) ** 2, axis=1)


def node_profile(D, a, n, nlam=401):
    """Exact profiled S_w at a single (a, n) node (used for coverage tests)."""
    L = np.linspace(*D.lam_window(), nlam)
    Sg, *_ = scan_lambda(D, a, np.array([n]), L)
    lnl, S, ei, dd, flag, ok = root_lambda(D, np.array([a]), np.array([n]), L, Sg)
    return dict(S=S[0], lam=np.exp(lnl[0]), etainf=ei[0], eta0=ei[0] + dd[0], flag=int(flag[0]))


def wald_intervals(D, fit, level=0.95):
    """Linearized (Wald) intervals on S_w for (eta0, etainf, lam, a, n)."""
    if D.m <= 5:
        raise ValueError(f"linearized intervals need more than five points (m = {D.m})")
    if fit['n'] < 1e-9:
        # the estimate lies on the bound n = 0, where a symmetric linearized interval has no meaning
        raise np.linalg.LinAlgError("linearized intervals undefined: the fitted n lies on its bound n = 0")
    p = np.array([fit['eta0'], fit['etainf'], fit['lam'], fit['a'], fit['n']])

    def r(q):
        return cy_eta(D.gd, *q) / D.eta - 1.0
    J = np.empty((D.m, 5))
    for k in range(5):
        h = 1e-6 * max(abs(p[k]), 1e-12 if k != 1 else 1e-6 * D.eta.min())
        qp, qm = p.copy(), p.copy(); qp[k] += h; qm[k] -= h
        J[:, k] = (r(qp) - r(qm)) / (2 * h)
    S = np.sum(r(p) ** 2)
    s2 = S / (D.m - 5)
    try:
        C = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError as e:
        raise np.linalg.LinAlgError("linearized intervals undefined: the Jacobian is singular "
                                    "(a parameter does not affect the fit)") from e
    se = np.sqrt(np.diag(C))
    tq = tdist.ppf(0.5 + level / 2, D.m - 5)
    return p, se, np.c_[p - tq * se, p + tq * se], C


# --- pressure-driven tube flow -------------------------------------------------

def _tau_grid(P, gd_lo, gd_hi, ng):
    gdv = np.geomspace(gd_lo, gd_hi, ng)
    eta = cy_eta(gdv[None, :], P[:, 0:1], P[:, 1:2], P[:, 2:3], P[:, 3:4], P[:, 4:5])
    return gdv, eta, eta * gdv


def _widened(tau, tau_w, gd_lo, gd_hi, ng, factor=1e4):
    """Masks of the sets whose stress range misses a wall stress, and a wider grid for them.

    np.interp would clamp such wall stresses silently.  The grid is widened by
    `factor` on the side that is missed, at the same density of points per decade.
    """
    lo_miss = np.any(tau_w[None, :] < tau[:, :1], axis=1)
    hi_miss = np.any(tau_w[None, :] > tau[:, -1:], axis=1)
    bad = lo_miss | hi_miss
    lo2 = gd_lo / factor if np.any(lo_miss) else gd_lo
    hi2 = gd_hi * factor if np.any(hi_miss) else gd_hi
    ng2 = int(np.ceil(ng * np.log(hi2 / lo2) / np.log(gd_hi / gd_lo)))
    return bad, lo2, hi2, ng2


def _out_of_range(tau, tau_w, gd_lo, gd_hi):
    j = int(np.nonzero(np.any((tau_w[None, :] < tau[:, :1]) | (tau_w[None, :] > tau[:, -1:]), axis=1))[0][0])
    return ValueError(f"wall stress outside the range [{tau[j, 0]:.3g}, {tau[j, -1]:.3g}] reached on the shear-rate "
                      f"grid [{gd_lo:g}, {gd_hi:g}] for parameter set {j} (the flow curve does not reach it)")


def apparent_shear_rate(P, tau_w, gd_lo=1e-14, gd_hi=1e9, ng=4000, _depth=0):
    """Apparent wall shear rate 4Q/(pi R^3) for tube flow at wall stresses tau_w.

    P: (k, 5) parameter sets.  Uses Q = (pi R^3 / tau_w^3) int_0^tau_w tau^2 gd(tau) dtau,
    integrated in the shear-rate variable on a log grid (stress is monotone for n >= 0).
    For a set whose stresses on [gd_lo, gd_hi] do not cover every wall stress, the grid
    is widened (at most six times by four decades); if the flow curve still does not
    reach a wall stress (a stress plateau, n = 0 and eta_inf = 0), ValueError is raised
    instead of clamping the interpolation silently.
    """
    P = np.atleast_2d(np.asarray(P, float))
    tau_w = np.atleast_1d(np.asarray(tau_w, float))
    if not np.all(np.isfinite(tau_w) & (tau_w > 0)):
        raise ValueError("wall shear stresses must be positive and finite")
    out = np.empty((len(P), len(tau_w)))
    for c0 in range(0, len(P), 500):
        Q = P[c0:c0 + 500]
        gdv, eta, tau = _tau_grid(Q, gd_lo, gd_hi, ng)
        f = tau ** 2 * gdv
        I = np.concatenate([np.zeros((len(Q), 1)), np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(tau, axis=1), axis=1)], axis=1)
        I += (tau[:, :1] ** 4 / (4 * eta[:, :1]))
        bad, lo2, hi2, ng2 = _widened(tau, tau_w, gd_lo, gd_hi, ng)
        for j in np.nonzero(~bad)[0]:
            Ij = np.interp(np.log(tau_w), np.log(tau[j]), np.log(I[j]))
            out[c0 + j] = 4 * np.exp(Ij) / tau_w ** 3
        if np.any(bad):
            if _depth >= 6:
                raise _out_of_range(tau[bad], tau_w, gd_lo, gd_hi)
            out[c0 + np.nonzero(bad)[0]] = apparent_shear_rate(Q[bad], tau_w, lo2, hi2, ng2, _depth + 1)
    return out


def wall_shear_rate(P, tau_w, gd_lo=1e-14, gd_hi=1e9, ng=4000, _depth=0):
    """Wall shear rate at wall stresses tau_w (inverse of the flow curve), with the same grid widening."""
    P = np.atleast_2d(np.asarray(P, float))
    tau_w = np.atleast_1d(np.asarray(tau_w, float))
    if not np.all(np.isfinite(tau_w) & (tau_w > 0)):
        raise ValueError("wall shear stresses must be positive and finite")
    gdv, eta, tau = _tau_grid(P, gd_lo, gd_hi, ng)
    bad, lo2, hi2, ng2 = _widened(tau, tau_w, gd_lo, gd_hi, ng)
    out = np.empty((len(P), len(tau_w)))
    for j in np.nonzero(~bad)[0]:
        out[j] = np.exp(np.interp(np.log(tau_w), np.log(tau[j]), np.log(gdv)))
    if np.any(bad):
        if _depth >= 6:
            raise _out_of_range(tau[bad], tau_w, gd_lo, gd_hi)
        out[np.nonzero(bad)[0]] = wall_shear_rate(P[bad], tau_w, lo2, hi2, ng2, _depth + 1)
    return out


# --- comparison methods --------------------------------------------------------

def lm_fit(D, p0, max_nfev=3000, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9)):
    """Bounded trust-region (Levenberg-Marquardt-type) fit from a start p0 = (eta0, etainf, lam, a, n).

    A comparison method that stands for a conventional bounded fit: each raw
    parameter is bounded below by zero and the exponents exactly as in the
    present method.  As in such fits, eta0 >= eta_inf is not imposed, so a run
    can end in the shear-thickening region; a comparison with the present
    minimum must check admissibility (see robustness_checks.admissible).
    """
    lb = [0, 0, 0, a_bounds[0], n_bounds[0]]
    ub = [np.inf, np.inf, np.inf, a_bounds[1], n_bounds[1]]
    p0 = np.clip(np.asarray(p0, float), np.array(lb) + 1e-12, np.array(ub) - 1e-12)

    def r(p):
        return cy_eta(D.gd, *p) / D.eta - 1.0
    try:
        res = least_squares(r, p0, bounds=(lb, ub), method='trf', x_scale='jac', max_nfev=max_nfev,
                            xtol=1e-12, ftol=1e-12, gtol=1e-12)
        S = float(np.sum(res.fun ** 2))
        return res.x, S if np.isfinite(S) else np.inf
    except Exception:
        return np.asarray(p0), np.inf


def hand_start(D):
    """A typical hand start: plateau and high-rate viscosities, lam from the half-viscosity rate."""
    eta0 = D.eta[0]
    etainf = 0.1 * D.eta[-1]
    half = 0.5 * eta0
    if D.eta.min() < half:
        k = int(np.argmax(D.eta < half))
        gd_half = np.exp(np.interp(np.log(half), [np.log(D.eta[k]), np.log(D.eta[k - 1])],
                                   [np.log(D.gd[k]), np.log(D.gd[k - 1])]))
    else:
        gd_half = D.gd[-1]
    return np.array([eta0, etainf, 1.0 / gd_half, 2.0, 0.5])


def random_start(D, rng):
    lo, hi = D.lam_window(1e-1, 1e1)
    return np.array([10 ** rng.uniform(np.log10(D.eta.max()), np.log10(D.eta.max()) + 1),
                     10 ** rng.uniform(np.log10(D.eta.min()) - 3, np.log10(D.eta.min())),
                     np.exp(rng.uniform(lo, hi)), rng.uniform(0.3, 4.0), rng.uniform(0.0, 0.9)])


KIM_LOG = (True, True, True, False, False)   # eta0, eta_inf, lam on log scales; a, n linear


def kim_mc(D, lo, hi, rng, n_samp=2000, n_iter=30, n_restart=3, keep=0.05, margin=0.1, log_scale=KIM_LOG):
    """Simplified Monte Carlo search in the spirit of Kim et al. (2018).

    As in Kim et al., the parameters with dimensions (eta0, eta_inf, lam) are sampled
    uniformly in their logarithms and the exponents (a, n) uniformly on linear scales,
    inside the box [lo, hi]; the best fraction `keep` is accepted, the box shrinks to
    the accepted samples (plus a margin, in the sampled variables) and the search is
    restarted independently.  Returns the best parameter set and its S_w.
    """
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    L = np.asarray(log_scale, bool)
    fwd = lambda x: np.where(L, np.log(np.where(L, x, 1.0)), x)
    back = lambda u: np.where(L, np.exp(u), u)
    lo, hi = fwd(lo), fwd(hi)
    best_S, best_p = np.inf, None
    for _ in range(n_restart):
        l, h = lo.copy(), hi.copy()
        for _ in range(n_iter):
            U = l + (h - l) * rng.random((n_samp, 5))
            P = back(U)
            S = S_w_params(D, P)
            S = np.where(np.isfinite(S), S, np.inf)
            idx = np.argsort(S)[:max(2, int(keep * n_samp))]
            if S[idx[0]] < best_S:
                best_S, best_p = S[idx[0]], P[idx[0]].copy()
            A = U[idx]
            span = A.max(0) - A.min(0)
            l = np.maximum(lo, A.min(0) - margin * span)
            h = np.minimum(hi, A.max(0) + margin * span)
    return best_p, best_S


def r2_log(D, p):
    y = np.log10(D.eta)
    yh = np.log10(cy_eta(D.gd, *p))
    return 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


# --- exact one-parameter profiles -----------------------------------------------

def _resid_fixed(D, which, v, th):
    """Relative residual with parameter `which` fixed at v; th = remaining nonlinear params.

    which = 'a'      : th = (ln lam, n)        linear: eta_inf, Delta
    which = 'n'      : th = (ln lam, ln a)     linear: eta_inf, Delta
    which = 'lam'    : th = (ln a, n)          linear: eta_inf, Delta
    which = 'eta0'   : th = (ln lam, ln a, n)  linear: eta_inf  (eta = eta0 g + eta_inf (1-g))
    which = 'etainf' : th = (ln lam, ln a, n)  linear: Delta    (eta = eta_inf + Delta g)
    """
    if which == 'a':
        lnlam, n = th; a = v
    elif which == 'n':
        lnlam, lna = th; a = np.exp(lna); n = v
    elif which == 'lam':
        lna, n = th; a = np.exp(lna); lnlam = np.log(v)
    else:
        lnlam, lna, n = th; a = np.exp(lna)
    g = g_fun(np.exp(lnlam) * D.gd, a, n)
    if which in ('a', 'n', 'lam'):
        V = g / D.eta
        S, ei, dd, con, *_ = _linsolve(D, V[None, :])
        return ei[0] / D.eta + dd[0] * V - 1.0, (ei[0], ei[0] + dd[0], np.exp(lnlam), a, n)
    if which == 'eta0':
        c = (1.0 - g) / D.eta
        b = 1.0 - v * g / D.eta
        cc = np.dot(c, c)
        ei = max(0.0, min(v, np.dot(c, b) / cc)) if cc > 0 else 0.0   # g = 1 everywhere: eta_inf has no effect
        return v * g / D.eta + ei * c - 1.0, (ei, v, np.exp(lnlam), a, n)
    if which == 'etainf':
        c = g / D.eta
        b = 1.0 - v / D.eta
        cc = np.dot(c, c)
        dd = max(0.0, np.dot(c, b) / cc) if cc > 0 else 0.0
        return v / D.eta + dd * c - 1.0, (v, v + dd, np.exp(lnlam), a, n)


def _th_from_fit(which, f):
    if which == 'a':
        return np.array([np.log(f['lam']), f['n']])
    if which == 'n':
        return np.array([np.log(f['lam']), np.log(f['a'])])
    if which == 'lam':
        return np.array([np.log(f['a']), f['n']])
    return np.array([np.log(f['lam']), np.log(f['a']), f['n']])


PROFILE_WINDOW = (1e-3, 1e3)   # lam window of the profiles: three decades beyond 1/gd_max and 1/gd_min


def _bounds(D, which, a_bounds, n_bounds, win=PROFILE_WINDOW):
    lw = D.lam_window(*win)
    la = (np.log(a_bounds[0]), np.log(a_bounds[1]))
    nb = (n_bounds[0], min(n_bounds[1], 0.999))
    if which == 'a':
        return [lw[0], nb[0]], [lw[1], nb[1]]
    if which == 'n':
        return [lw[0], la[0]], [lw[1], la[1]]
    if which == 'lam':
        return [la[0], nb[0]], [la[1], nb[1]]
    return [lw[0], la[0], nb[0]], [lw[1], la[1], nb[1]]


def profile_value(D, which, v, th0, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), win=PROFILE_WINDOW):
    lb, ub = _bounds(D, which, a_bounds, n_bounds, win)
    th0 = np.clip(th0, np.array(lb) + 1e-10, np.array(ub) - 1e-10)
    r = least_squares(lambda th: _resid_fixed(D, which, v, th)[0], th0, bounds=(lb, ub), method='trf',
                      xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=3000)
    return float(np.sum(r.fun ** 2)), r.x, _resid_fixed(D, which, v, r.x)[1]


def profile_interval(D, which, fit, thr, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), step=None, max_steps=400,
                     win=PROFILE_WINDOW):
    """Continuation outward from the optimum until the profiled S_w crosses thr.

    Steps are taken in ln(v) for lam, eta0, eta_inf, a and in v for n.  Returns
    (lo, hi, open_lo, open_hi, path) where open_* marks a profile that stays
    below thr up to a search bound.
    """
    logscale = which != 'n'
    v0 = fit[which]
    # fit on (or within rounding of) the constraint eta_inf = 0: the lower end is the constraint
    # itself (closed), and the upper end is searched from far below the data.  The upper end of
    # eta_inf is searched up to ten times the largest measured viscosity (eta_inf <= eta everywhere).
    on_bound = which == 'etainf' and v0 <= 1e-8 * D.eta.min()
    if on_bound:
        v0 = 1e-8 * D.eta.min()
    if step is None:
        step = 0.01 if logscale else 0.001
    lw = D.lam_window(*win)
    cache = _visc_grid_cache(D, a_bounds, n_bounds, win) if which in ('eta0', 'etainf') else None
    res = {}
    path = []
    for sgn in (-1, 1):
        if on_bound and sgn < 0:
            res[sgn] = (0.0, False)
            continue
        th = _th_from_fit(which, fit)
        u = np.log(v0) if logscale else v0
        prevu = u
        if which == 'a':
            u_lim = np.log(a_bounds[0]) if sgn < 0 else np.log(a_bounds[1])
        elif which == 'n':
            u_lim = n_bounds[0] if sgn < 0 else n_bounds[1]
        elif which == 'lam':
            u_lim = lw[0] if sgn < 0 else lw[1]
        elif which == 'etainf' and sgn > 0:
            u_lim = np.log(10.0 * D.eta.max())
        else:
            u_lim = np.log(v0) + sgn * np.log(1e6)
        found, opened = None, False
        h = step
        for k in range(max_steps):
            u_new = u + sgn * h
            at_limit = (sgn < 0 and u_new <= u_lim) or (sgn > 0 and u_new >= u_lim)
            if at_limit:
                if (sgn < 0 and u <= u_lim + 1e-12) or (sgn > 0 and u >= u_lim - 1e-12):
                    opened = True
                    break
                u_new = u_lim
            v = np.exp(u_new) if logscale else u_new
            S, thn, pars = profile_value_global(D, which, v, th, a_bounds, n_bounds, win, _cache=cache)
            path.append((v, S))
            if S > thr:
                # bisection on the crossing between prevu (below) and u_new (above)
                ua, ub, tha = prevu, u_new, th
                for _ in range(20):
                    um = 0.5 * (ua + ub)
                    # same evaluation as the outward steps (continuation start and grid start),
                    # so that a branch switch on the crossing step is followed
                    Sm, thm, _ = profile_value_global(D, which, np.exp(um) if logscale else um, tha, a_bounds, n_bounds, win, _cache=cache)
                    if Sm > thr:
                        ub = um
                    else:
                        ua, tha = um, thm
                ucross = 0.5 * (ua + ub)
                found = np.exp(ucross) if logscale else ucross
                break
            if at_limit:
                opened = True
                break
            prevu, u, th = u_new, u_new, thn
            h = min(h * 1.25, 0.2 if logscale else 0.02)
        if which == 'etainf' and sgn < 0 and found is None:
            # the profile stays below the bound far below the estimate: if it does so at the
            # constraint eta_inf = 0 as well, the lower end is that constraint (closed), not open
            if profile_value_global(D, which, 0.0, th, a_bounds, n_bounds, win, _cache=cache)[0] <= thr:
                found, opened = 0.0, False
        res[sgn] = (found, opened or found is None)
    lo = res[-1][0]; hi = res[1][0]
    return lo, hi, res[-1][1], res[1][1], sorted(path)


def _visc_grid_cache(D, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), win=PROFILE_WINDOW, na=13, nn=13, nlam=35):
    """Precomputed coarse-grid sums of g/eta and (1-g)/eta for fast global starts of eta0 and etainf."""
    lw = D.lam_window(*win)
    L = np.linspace(*lw, nlam)
    ag = np.geomspace(a_bounds[0], a_bounds[1], na)
    ng = np.linspace(n_bounds[0], min(n_bounds[1], 0.999), nn)
    U = 1.0 / D.eta
    N = na * nn * nlam
    sum_V = np.empty(N); sum_VV = np.empty(N); sum_UV = np.empty(N)
    sum_C = np.empty(N); sum_CC = np.empty(N); sum_CV = np.empty(N)
    th = np.empty((N, 3))
    expL = np.exp(L)
    idx = 0
    for a in ag:
        lna = np.log(a)
        l1, _ = _ln1p_xa(expL[:, None] * D.gd[None, :], a)
        for n in ng:
            ex = (n - 1.0) / a * l1
            V = np.exp(ex) * U[None, :]
            C = (-np.expm1(ex)) * U[None, :]
            sl = slice(idx, idx + nlam)
            sum_V[sl] = V.sum(axis=1)
            sum_VV[sl] = np.einsum('ij,ij->i', V, V)
            sum_UV[sl] = V @ U
            sum_C[sl] = C.sum(axis=1)
            sum_CC[sl] = np.einsum('ij,ij->i', C, C)
            sum_CV[sl] = np.einsum('ij,ij->i', C, V)
            th[sl, 0] = L
            th[sl, 1] = lna
            th[sl, 2] = n
            idx += nlam
    return dict(m=D.m, sum_U=float(U.sum()), sum_UU=float(np.dot(U, U)),
                sum_V=sum_V, sum_VV=sum_VV, sum_UV=sum_UV,
                sum_C=sum_C, sum_CC=sum_CC, sum_CV=sum_CV, th=th)


def _visc_grid_start(cache, which, v):
    m, sum_U, sum_UU = cache['m'], cache['sum_U'], cache['sum_UU']
    sum_V, sum_VV, sum_UV = cache['sum_V'], cache['sum_VV'], cache['sum_UV']
    if which == 'etainf':
        with np.errstate(divide='ignore', invalid='ignore'):
            dd = np.where(sum_VV > 0, np.maximum(0.0, (sum_V - v * sum_UV) / sum_VV), 0.0)
        e = v
    else:
        sum_C, sum_CC, sum_CV = cache['sum_C'], cache['sum_CC'], cache['sum_CV']
        cb = sum_C - v * sum_CV
        with np.errstate(divide='ignore', invalid='ignore'):
            e = np.where(sum_CC > 0, np.clip(cb / sum_CC, 0.0, v), 0.0)
        dd = v - e
    S = m + e * e * sum_UU + dd * dd * sum_VV + 2.0 * e * dd * sum_UV - 2.0 * e * sum_U - 2.0 * dd * sum_V
    S = np.where(np.isfinite(S), S, np.inf)
    return cache['th'][int(np.argmin(S))].copy()


def grid_start(D, which, v, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), na=31, nn=31, nlam=81, win=PROFILE_WINDOW,
               _cache=None):
    """Best start for a profile at value v from a coarse grid over the free nonlinear parameters."""
    if which in ('eta0', 'etainf'):
        cache = _cache if _cache is not None else _visc_grid_cache(D, a_bounds, n_bounds, win)
        return _visc_grid_start(cache, which, v)
    Lw = D.lam_window(*win)
    L = np.linspace(*Lw, nlam)
    ag = np.geomspace(*a_bounds, na); ng = np.linspace(n_bounds[0], min(n_bounds[1], 0.999), nn)
    if which == 'lam':
        x = v * D.gd
        best = (np.inf, None)
        for a in ag:
            V = g_fun(x[None, :], a, ng[:, None]) / D.eta
            S, *_ = _linsolve(D, V)
            j = int(np.argmin(S))
            if S[j] < best[0]:
                best = (S[j], np.array([np.log(a), ng[j]]))
        return best[1]
    if which in ('a', 'n'):
        best = (np.inf, None)
        others = ng if which == 'a' else ag
        for o in others:
            a, n = (v, o) if which == 'a' else (o, v)
            S, *_ = scan_lambda(D, a, np.array([n]), L)
            k = int(np.argmin(S[0]))
            if S[0, k] < best[0]:
                best = (S[0, k], np.array([L[k], o if which == 'a' else np.log(o)]))
        return best[1]
    return None


def profile_value_global(D, which, v, th_cont, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), win=PROFILE_WINDOW,
                         _cache=None):
    """Profile value from the continuation start and from a grid start; the smaller is kept."""
    r1 = profile_value(D, which, v, th_cont, a_bounds, n_bounds, win)
    th_g = grid_start(D, which, v, a_bounds, n_bounds, win=win, _cache=_cache)
    if th_g is None:
        return r1
    r2 = profile_value(D, which, v, th_g, a_bounds, n_bounds, win)
    return r1 if r1[0] <= r2[0] else r2


def widened_bounds(a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), win=PROFILE_WINDOW):
    """Search bounds twice as wide in a, up to 0.999 in n and one decade wider in lam on each side."""
    return (a_bounds[0] / 2, a_bounds[1] * 2), (n_bounds[0], 0.999), (win[0] / 10, win[1] * 10)


def bound_dependence(D, which, fit, thr, ends, a_bounds=(0.3, 4.0), n_bounds=(0.0, 0.9), rtol=1e-3):
    """Whether each finite end of a profile interval moves when the search bounds are widened.

    ends = (lo, hi) from profile_interval.  The interval is recomputed with
    widened_bounds; an end that moves by more than rtol (relative; absolute for n)
    or becomes open is set by the search bounds of the other parameters rather
    than by the data.  Returns (dep_lo, dep_hi), False for an open end.
    """
    ab, nb, win = widened_bounds(a_bounds, n_bounds)
    wl, wh, *_ = profile_interval(D, which, fit, thr, ab, nb, win=win)
    out = []
    for e, w in zip(ends, (wl, wh)):
        if e is None:
            out.append(False)
        elif w is None:
            out.append(True)
        else:
            out.append(bool(abs(w - e) > rtol * (1.0 if which == 'n' else abs(e))))
    return tuple(out)
