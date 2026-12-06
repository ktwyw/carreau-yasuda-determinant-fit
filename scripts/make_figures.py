"""Figures for the manuscript.  Reads the archived results in results/ and, for panels that
show measured values, the input data in data/ (not redistributed); no fitting here."""
import os, sys, json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import cyfit
from paperdata import load_data
RES = os.path.join(HERE, '..', 'results'); FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
TW = 390 / 72.27          # elsarticle preprint text width (in)
# All text is at least 8 pt and all lines at least 0.5 pt at this size (AIP Publishing figure rules).
BLUE, ORANGE, GREEN, GREY, INK = '#2a78d6', '#eb6834', '#2a9d5c', '#7a7a7a', '#0b0b0b'
mpl.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5,
    'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'legend.fontsize': 8.0,
    'xtick.labelsize': 8.0, 'ytick.labelsize': 8.0, 'axes.linewidth': 1.0,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'xtick.major.width': 0.9, 'ytick.major.width': 0.9, 'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6,
    'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.minor.size': 2.0, 'ytick.minor.size': 2.0,
    'lines.linewidth': 1.5, 'lines.markersize': 4, 'legend.frameon': False,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
    'axes.unicode_minus': True,
})


def letter(ax, s):
    ax.set_title(f'({s})', loc='left', fontsize=8.5, pad=3)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    fig.savefig(os.path.join(FIG, name + '.png'))
    plt.close(fig)


def load(tag):
    """Archived maps and summary of data set `tag` (no measured values; see data())."""
    with open(os.path.join(RES, f'{tag}_summary.json')) as f:
        return np.load(os.path.join(RES, f'{tag}_maps.npz')), json.load(f)


def data(tag):
    """Measured shear rates and viscosities, read from data/ (not redistributed)."""
    return load_data(tag)


def P(fit):
    return np.array([fit['eta0'], fit['etainf'], fit['lam'], fit['a'], fit['n']])


def fig1():
    M, S = load('ps285k'); Z = np.load(os.path.join(RES, 'figure_data.npz'))
    fw = S['fit_w']; Smin = S['S_min_w']
    fig, axs = plt.subplots(2, 2, figsize=(TW, 0.82 * TW))
    ax = axs[0, 0]
    g = np.geomspace(1e-5, 1e3, 400)
    gd, eta = data('ps285k')
    ax.loglog(gd, eta, 'o', mfc='none', mec=INK, mew=0.9, label='PS 285k data')
    ax.loglog(g, cyfit.cy_eta(g, *P(fw)), '-', color=BLUE, label='fit, this work')
    ax.set_xlabel(r'$\dot\gamma$ (s$^{-1}$)'); ax.set_ylabel(r'$\eta$ (Pa$\cdot$s)'); ax.legend(loc='lower left'); letter(ax, 'a')
    lam = np.exp(M['L']); lamn = np.exp(Z['ps_noroot_L'])
    ax = axs[0, 1]
    ax.plot(lam, M['F_opt'], '-', color=BLUE, label=rf'$a={fw["a"]:.3f}$, $n={fw["n"]:.4f}$')
    ax.plot(lamn, Z['ps_noroot_F'], '--', color=ORANGE, label=rf'$a={fw["a"]:.3f}$, $n=0.5$')
    ax.axhline(0, color=GREY, lw=0.8)
    ax.plot([fw['lam']], [0], 'o', color=BLUE, ms=5, zorder=5)
    ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=1e-4, linscale=0.6)
    ax.set_xlabel(r'$\lambda$ (s)'); ax.set_ylabel(r'scaled determinant $F(\lambda)$'); ax.legend(loc='upper left'); letter(ax, 'b')
    ax = axs[1, 0]
    ax.loglog(lam, M['S_opt'] / Smin, '-', color=BLUE, label=rf'$n={fw["n"]:.4f}$')
    ax.loglog(lamn, Z['ps_noroot_S'] / Smin, '--', color=ORANGE, label=r'$n=0.5$')
    ax.plot([fw['lam']], [1.0], 'o', color=BLUE, ms=5, zorder=5)
    ax.set_xlabel(r'$\lambda$ (s)'); ax.set_ylabel(r'$S_{\rm p}(\lambda)/S_{\min}$'); ax.legend(loc='lower left'); letter(ax, 'c')
    ax = axs[1, 1]
    A, N, Sz = Z['ps_zoom_a'], Z['ps_zoom_n'], Z['ps_zoom_S'] / Smin
    pc = ax.pcolormesh(A, N, np.log10(Sz).T, shading='auto', cmap='viridis', vmin=0, vmax=np.log10(Sz).max())
    ax.contour(A, N, Sz.T, levels=[S['thresholds']['2'] / Smin], colors='w', linewidths=1.3)
    ax.contour(A, N, Sz.T, levels=[S['thresholds']['1'] / Smin], colors='w', linewidths=1.0, linestyles='--')
    ax.plot([fw['a']], [fw['n']], '*', color=ORANGE, ms=8, mec='k', mew=0.5)
    h = [mpl.lines.Line2D([], [], color='w', lw=1.3, label='95%, joint $(a,n)$'), mpl.lines.Line2D([], [], color='w', lw=1.0, ls='--', label='95%, one parameter')]
    ax.legend(handles=h, loc='upper left', fontsize=8.0, labelcolor='w')
    ax.set_xscale('log'); ax.set_xlabel(r'$a$'); ax.set_ylabel(r'$n$')
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks([0.9, 1.0, 1.2, 1.4, 1.6])
    cb = fig.colorbar(pc, ax=ax, pad=0.02); cb.set_label(r'$\log_{10}(S_{\rm p}/S_{\min})$'); cb.ax.tick_params(direction='in')
    letter(ax, 'd')
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, 'fig1_method_ps285k')


def _map(ax, M, S, vmax=2.0, title=None):
    A, N = M['a_grid'], M['n_grid']; Smin = S['S_min_w']
    L = np.log10(M['Smap'] / Smin)
    pc = ax.pcolormesh(A, N, np.clip(L, 0, vmax).T, shading='auto', cmap='viridis', vmin=0, vmax=vmax)
    nr = (M['flag'] != 0).astype(float)
    ax.contourf(A, N, nr.T, levels=[0.5, 1.5], colors='none', hatches=['////'])
    ax.contour(A, N, nr.T, levels=[0.5], colors='w', linewidths=2.0)          # edge of the hatched region: black dashes
    ax.contour(A, N, nr.T, levels=[0.5], colors='k', linewidths=1.0, linestyles='--')   # on white, visible on every colour
    ax.contour(A, N, (M['Smap'] / Smin).T, levels=[S['thresholds']['2'] / Smin], colors='w', linewidths=1.3)
    ax.plot([S['fit_w']['a']], [S['fit_w']['n']], '*', color=ORANGE, ms=8, mec='k', mew=0.5)
    ax.set_xscale('log'); ax.set_xlabel(r'$a$'); ax.set_ylabel(r'$n$')
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks([0.3, 0.5, 1, 2, 4])
    return pc


def fig2():
    mpl.rcParams['hatch.color'] = 'w'; mpl.rcParams['hatch.linewidth'] = 0.5
    fig, axs = plt.subplots(1, 2, figsize=(TW, 0.42 * TW), sharey=True)
    for ax, tag, lab in [(axs[0], 'ps285k', 'a'), (axs[1], 'skalak', 'b')]:
        M, S = load(tag); pc = _map(ax, M, S); letter(ax, lab)
    axs[1].set_ylabel('')
    cb = fig.colorbar(pc, ax=axs, pad=0.02, shrink=0.95); cb.set_label(r'$\log_{10}(S_{\rm p}/S_{\min})$, clipped at 2')
    cb.ax.tick_params(direction='in')
    save(fig, 'fig2_maps')


def fig3():
    """Relative residuals: (a) fits of the method to both data sets, (b) PS 285k, fit of the method and Monte Carlo runs."""
    fig, axs = plt.subplots(1, 2, figsize=(TW, 0.42 * TW))
    ax = axs[0]
    ax.axhline(0, color=GREY, lw=0.8)
    for tag, c, mk, lab in [('ps285k', BLUE, 'o', 'PS 285k'), ('skalak', ORANGE, 's', 'blood')]:
        M, S = load(tag); gd, eta = data(tag)
        ax.semilogx(gd, cyfit.cy_eta(gd, *P(S['fit_w'])) / eta - 1, mk + '-', color=c, ms=3, lw=1.0,
                    mfc=c, label=lab)
    r = max(abs(np.array(ax.get_ylim())))
    ax.set_ylim(-1.1 * r, 1.1 * r)
    ax.set_xlabel(r'$\dot\gamma$ (s$^{-1}$)'); ax.set_ylabel(r'relative residual $\eta_{\rm model}/\eta-1$')
    ax.legend(loc='lower left'); letter(ax, 'a')
    M, S = load('ps285k'); gd, eta = data('ps285k')
    fw = S['fit_w']; kim = S['comparison']['kim']
    ax = axs[1]
    ax.axhline(0, color=GREY, lw=0.8)
    ax.semilogx(gd, cyfit.cy_eta(gd, *P(fw)) / eta - 1, 'o-', color=BLUE, ms=3, lw=1.0, label='fit, this work')
    for key, c, mk, lab in [('lam_excluded', INK, 'D', r'box excludes $\lambda^*$'), ('eta0_excluded', GREEN, '^', r'box excludes $\eta_0^*$')]:
        p = np.array(kim[key]['median_params'])
        ax.semilogx(gd, cyfit.cy_eta(gd, *p) / eta - 1, mk + '-', color=c, ms=3, lw=1.0, label='Monte Carlo, ' + lab)
    ax.set_xlabel(r'$\dot\gamma$ (s$^{-1}$)'); ax.set_ylabel(r'relative residual $\eta_{\rm model}/\eta-1$')
    ax.set_ylim(-1.45, 0.42)
    ax.legend(loc='lower right', fontsize=8.0); letter(ax, 'b')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig3_residuals')


def fig5():
    M, S = load('skalak'); Z = np.load(os.path.join(RES, 'figure_data.npz'))
    fw = S['fit_w']; Smin = S['S_min_w']; th1 = S['thresholds']['1'] / Smin; th2 = S['thresholds']['2'] / Smin
    fig, axs = plt.subplots(2, 2, figsize=(TW, 0.82 * TW))
    ax = axs[0, 0]; g = np.geomspace(1e-3, 1e3, 400)
    gd, eta = data('skalak')
    ax.loglog(gd, eta, 'o', mfc='none', mec=INK, mew=0.9, label='Skalak et al. data')
    ax.loglog(g, cyfit.cy_eta(g, *P(fw)), '-', color=BLUE, label=rf'best fit, $\lambda={fw["lam"]:.1f}$ s')
    alt = Z['sk_alt']; sty = [('--', ORANGE), (':', GREEN)]
    for (e0, ei, lam, a, n, Sv), (ls, c) in zip(alt, sty):
        ax.loglog(g, cyfit.cy_eta(g, e0, ei, lam, a, n), ls, color=c, label=rf'$\lambda={lam:g}$ s, $S_{{\rm w}}/S_{{\min}}={Sv/Smin:.2f}$')
    ax.axvspan(1e-3, M['gd_range'][0], color='0.92', zorder=0)
    ax.set_xlabel(r'$\dot\gamma$ (s$^{-1}$)'); ax.set_ylabel(r'$\eta$ (mPa$\cdot$s)'); ax.set_ylim(2, 6e3)
    ax.legend(loc='upper right', fontsize=8.0); letter(ax, 'a')
    ax = axs[0, 1]
    ax.semilogx(Z['sk_prof_lam_v'], Z['sk_prof_lam_S'] / Smin, '-', color=BLUE)
    ax.axhline(th1, color=GREY, ls='--', lw=1.0, label='95% bound, one parameter')
    ax.plot([fw['lam']], [1], 'o', color=BLUE, ms=5)
    ax.set_xlabel(r'$\lambda$ (s)'); ax.set_ylabel(r'profiled $S_{\rm w}/S_{\min}$'); ax.legend(loc='upper right'); letter(ax, 'b')
    ax = axs[1, 0]
    ax.semilogx(Z['sk_prof_a_v'], Z['sk_prof_a_S'] / Smin, '-', color=BLUE, label=r'profile in $a$')
    ax.axhline(th1, color=GREY, ls='--', lw=1.0, label='95% bound, one parameter')
    ax.plot([fw['a']], [1], 'o', color=BLUE, ms=5)
    ax.set_ylim(0.95, max(th1 * 1.3, (Z['sk_prof_a_S'] / Smin).max() * 1.05))
    ax.set_xlabel(r'$a$'); ax.set_ylabel(r'profiled $S_{\rm w}/S_{\min}$'); ax.legend(loc='upper right')
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.set_xticks([0.3, 0.5, 1, 2, 4])
    letter(ax, 'c')
    ax = axs[1, 1]
    A, N = Z['sk_slice_a'], Z['sk_slice_n']
    ax.contourf(A, N, (Z['sk_prof2_S'] / Smin).T, levels=[0, th2], colors=[BLUE], alpha=0.25)
    ax.contour(A, N, (Z['sk_prof2_S'] / Smin).T, levels=[th2], colors=[BLUE], linewidths=1.3)
    ax.contour(A, N, (Z['sk_slice_S'] / Smin).T, levels=[th2], colors=[ORANGE], linewidths=1.3, linestyles='--')
    ax.plot([fw['a']], [fw['n']], '*', color=ORANGE, ms=8, mec='k', mew=0.5)
    h = [mpl.patches.Patch(facecolor=BLUE, alpha=0.25, edgecolor=BLUE, label='profile region'),
         mpl.lines.Line2D([], [], color=ORANGE, ls='--', label='slice region')]
    ax.legend(handles=h, loc='upper right')
    ax.set_xscale('log'); ax.set_xlabel(r'$a$'); ax.set_ylabel(r'$n$')
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.set_xticks([0.3, 0.5, 1, 2, 4])
    letter(ax, 'd')
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, 'fig5_blood')


def fig6(name='fig6_synthetic'):
    """Synthetic study: median and 5th-95th percentiles of the fitted n, a, lam, and coverage, against window width."""
    with open(os.path.join(RES, 'synthetic_summary.json')) as f:
        S = json.load(f)
    Z = np.load(os.path.join(RES, 'synthetic.npz'))
    X, case = Z['data'], Z['case']; k = {c: i for i, c in enumerate(Z['cols'])}
    W, noise, nrep = S['windows'], S['noise'], S['nrep']
    style = {'A': (BLUE, 'o', 'A, melt-like'), 'B': (ORANGE, 's', 'B, blood-like'), 'C': (GREEN, '^', 'C, sharp transition')}
    # horizontal offsets: three sets side by side, 1 % and 5 % noise next to each other
    off = {('A', 0.01): -0.36, ('A', 0.05): -0.24, ('B', 0.01): -0.06, ('B', 0.05): 0.06, ('C', 0.01): 0.24, ('C', 0.05): 0.36}
    fig, axs = plt.subplots(2, 2, figsize=(TW, 0.86 * TW), sharex=True)
    for c in ('A', 'B', 'C'):
        ratio, a_t, n_t = S['cases'][c]
        col, mk, _ = style[c]
        for eps in noise:
            filled = eps == 0.01
            for w in W:
                m = (case == c) & (X[:, k['w']] == w) & (X[:, k['eps']] == eps)
                x = w + off[(c, eps)]
                qs = {'n': X[m, k['n']] - n_t, 'a': X[m, k['a']] / a_t, 'lam': X[m, k['lam']] / 1.0}
                for ax, key in ((axs[0, 0], 'n'), (axs[0, 1], 'a'), (axs[1, 0], 'lam')):
                    lo, med, hi = np.percentile(qs[key], [5, 50, 95])
                    ax.plot([x, x], [lo, hi], '-', color=col, lw=1.4 if filled else 1.0, solid_capstyle='butt')
                    ax.plot(x, med, mk, color=col, mfc=col if filled else 'w', mec=col, mew=1.0, ms=4, zorder=3)
                cov = S['summary'][f'{c}_w{w}_e{int(round(100*eps))}']['cover_an']
                axs[1, 1].plot(x, cov, mk, color=col, mfc=col if filled else 'w', mec=col, mew=1.0, ms=4, zorder=3)
    ax = axs[0, 0]; ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_ylabel(r'fitted minus true $n$'); lo, hi = ax.get_ylim(); r = 1.1 * max(-lo, hi); ax.set_ylim(-r, r)
    for ax, lab in ((axs[0, 1], r'fitted $a$ / true $a$'), (axs[1, 0], r'fitted $\lambda$ / true $\lambda$')):
        ax.set_yscale('log'); ax.axhline(1, color=GREY, lw=0.8, zorder=0); ax.set_ylabel(lab)
    for ax in (axs[0, 1], axs[1, 0]):   # symmetric about 1 on the log axis
        lo, hi = ax.get_ylim(); r = 1.15 * max(1 / lo, hi)
        ax.set_ylim(1 / r, r)
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([0.5, 0.7, 1, 1.4, 2]))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    se = 1.96 * np.sqrt(0.95 * 0.05 / nrep)
    ax = axs[1, 1]
    ax.axhspan(0.95 - se, 0.95 + se, color='0.9', zorder=0); ax.axhline(0.95, color=GREY, ls=':', lw=1.0)
    ax.set_ylim(0.82, 1.02); ax.set_ylabel(r'coverage of true $(a,n)$ by the 95% region')
    for ax in axs[1]:
        ax.set_xlabel('width of shear-rate window (decades)')
    for ax in axs.flat:
        ax.set_xticks(W); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator()); ax.set_xlim(1.5, 6.5)
    for ax, lab in zip(axs.flat, 'abcd'):
        letter(ax, lab)
    h = [Line2D([], [], color=style[c][0], marker=style[c][1], ls='-', ms=4, label=style[c][2]) for c in ('A', 'B', 'C')]
    h += [Line2D([], [], color=INK, marker='o', mfc=INK, ls='-', ms=4, label='1% noise'),
          Line2D([], [], color=INK, marker='o', mfc='w', ls='-', lw=1.0, ms=4, label='5% noise')]
    fig.tight_layout(w_pad=1.2, h_pad=1.0, rect=(0, 0.07, 1, 1))
    fig.legend(handles=h, loc='lower center', ncol=5, columnspacing=1.2, handlelength=2.0)
    save(fig, name)



def fig7():
    fig, axs = plt.subplots(1, 2, figsize=(TW, 0.42 * TW))
    for ax, tag, lab, unit in [(axs[0], 'ps285k', 'a', 'PS 285k'), (axs[1], 'skalak', 'b', 'blood')]:
        M, S = load(tag)
        gw = M['gw']
        ax.axvspan(*M['gd_range'], color='0.92', zorder=0, label='measured range')
        ax.loglog(gw, M['gapp_hi'] / M['gapp_lo'], '-', color=BLUE, label='95% profile set')
        ax.loglog(gw, M['gapp_lin_hi'] / M['gapp_lin_lo'], '--', color=ORANGE, label='linearized')
        ax.set_xlabel(r'wall shear rate, $\dot\gamma_{\rm w}$ (s$^{-1}$)')
        ax.set_ylabel(r'$Q_{\max}/Q_{\min}$ of the 95% band')
        ax.legend(loc='lower center' if tag == 'ps285k' else 'upper right', fontsize=8.0,
                  frameon=True, facecolor='w', edgecolor='none', framealpha=1.0)
        ax.set_title(f'({lab}) {unit}', loc='left', fontsize=8.5, pad=3)
        if tag == 'ps285k':
            ax.set_yscale('linear'); ax.set_ylim(0.96, 1.25)
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig7_flow')


def fig4():
    """Truncation test on PS 285k: where the data stop, the band of admissible curves opens."""
    with open(os.path.join(RES, 'truncation_summary.json')) as f:
        T = json.load(f)
    Z = np.load(os.path.join(RES, 'truncation_bands.npz')); gg = Z['gg']
    rows = T['rows']; gd, eta = data('ps285k')
    full = rows[0]['fit']; lam_full, eta0_full = full['lam'], full['eta0']
    KS = T['band_removed']; COL = dict(zip(KS, (INK, BLUE, ORANGE))); LIGHT = '#b5b5b5'
    fig, axs = plt.subplots(2, 2, figsize=(TW, 0.82 * TW)); axl = [axs[0, 0], axs[0, 1], axs[1, 0]]; ax4 = axs[1, 1]
    lab = {0: 'all %d points used' % len(gd)}
    for ax, k, s in zip(axl, KS, 'abc'):
        c = COL[k]; f = rows[k]['fit']
        ax.fill_between(gg, Z[f'lo_{k}'], Z[f'hi_{k}'], color=c, alpha=0.22, lw=0)
        ax.loglog(gd[:k], eta[:k], 'o', mfc='none', mec=LIGHT, mew=0.7, ms=3.0)
        ax.loglog(gd[k:], eta[k:], 'o', mfc=GREY, mec=GREY, ms=2.6)
        ax.loglog(gg, cyfit.cy_eta(gg, *P(f)), '-', color=c)
        ax.axvline(1 / lam_full, color=GREEN, lw=0.9, ls=':')
        ax.set_xlim(gg[0], gg[-1]); ax.set_ylim(2e4, 3e11)
        ax.set_xlabel(r'$\dot\gamma$ (s$^{-1}$)'); ax.set_ylabel(r'$\eta$ (Pa$\cdot$s)')
        ax.text(0.96, 0.95, lab.get(k, '%d lowest-rate points removed' % k), transform=ax.transAxes,
                ha='right', va='top', fontsize=8.0, color=c)
        letter(ax, s)
    axl[0].legend(handles=[
        Line2D([], [], marker='o', ls='', mfc=GREY, mec=GREY, ms=2.6, label='data used in the fit'),
        Line2D([], [], marker='o', ls='', mfc='none', mec=LIGHT, ms=3.0, label='data removed'),
        Line2D([], [], color=INK, label='best fit'),
        plt.Rectangle((0, 0), 1, 1, fc=INK, alpha=0.22, ec='none', label='curves allowed at 95%')],
        loc='upper right', bbox_to_anchor=(1.0, 0.91), fontsize=8.0, handlelength=1.6, labelspacing=0.2, borderaxespad=0.3)
    top = 3e10
    for r in rows:
        k = r['removed']; ci = r['profile95_exact']['eta0']; c = COL.get(k, '#9a9a9a'); big = k in COL
        op = ci['hi'] is None or ci['open_hi'] or ci['limited_by_bounds_hi']
        ax4.plot([gd[k], gd[k]], [ci['lo'], top if op else ci['hi']], color=c, lw=1.6 if big else 0.9, zorder=3 if big else 2)
        if op:
            ax4.plot(gd[k], 0.78 * top, '^', color=c, ms=3.4 if big else 2.6, zorder=3 if big else 2)
        edge = r['fit']['at_lam_bound'] or r['fit']['lam'] * gd[k] > 99   # no interior root: lambda at the upper end of its window, 1e2/gd_min (within 1 %)
        ax4.plot(gd[k], r['fit']['eta0'], 'o', color=c, mfc='w' if edge else c, mew=0.9 if big else 0.7,
                 ms=3.8 if big else 2.6, zorder=4 if big else 3)
    ax4.axhline(eta0_full, color=INK, lw=0.8, ls='--'); ax4.axvline(1 / lam_full, color=GREEN, lw=0.9, ls=':')
    ax4.set_xscale('log'); ax4.set_yscale('log'); ax4.set_ylim(1e4, top)
    for k, s in zip(KS, 'abc'):          # the three cases of panels (a)-(c), also readable without colour
        ax4.annotate(f'({s})', (gd[k], rows[k]['profile95_exact']['eta0']['lo']), xytext=(0, -4), textcoords='offset points',
                     ha='center', va='top', fontsize=8.0, color=COL[k]); ax4.set_xlim(2.5e-5, 0.12)
    ax4.set_xlabel(r'lowest measured shear rate, $\dot\gamma_{\min}$ (s$^{-1}$)'); ax4.set_ylabel(r'$\eta_0$ (Pa$\cdot$s)')
    ax4.legend(handles=[
        Line2D([], [], marker='o', color='#9a9a9a', lw=0.9, ms=2.6, label='estimate and 95% interval'),
        Line2D([], [], marker='o', color='#9a9a9a', mfc='w', mew=0.7, lw=0.9, ms=2.8, label='no interior root: edge value'),
        Line2D([], [], marker='^', color='#9a9a9a', ls='', ms=2.8, label='interval open above')],   # dashed and dotted lines: see the caption
        loc='lower left', fontsize=8.0, handlelength=1.6, labelspacing=0.25, borderaxespad=0.3,
        frameon=True, facecolor='w', edgecolor='none', framealpha=1.0)
    letter(ax4, 'd')
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, 'fig4_truncation')

if __name__ == '__main__':
    names = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7']
    for nm in names:
        if nm in globals():
            globals()[nm]()
            print(nm, 'ok')
