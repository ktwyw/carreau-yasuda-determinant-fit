"""Graphical abstract (two panels, blood data).  Reads the archived results and the blood data in data/."""
import os, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import cyfit
from make_figures import BLUE, ORANGE, GREEN, INK, RES, FIG, load, data, P
mpl.rcParams.update({'font.size': 9.5, 'axes.labelsize': 9.5, 'legend.fontsize': 8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                     'hatch.color': '0.85', 'hatch.linewidth': 0.6})
M, S = load('skalak'); Z = np.load(os.path.join(RES, 'figure_data.npz'))
fw = S['fit_w']; Smin = S['S_min_w']
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.25))
ax = axs[0]; g = np.geomspace(1e-3, 1e3, 400)
gd, eta = data('skalak')
ax.axvspan(1e-3, gd.min(), color='0.92', zorder=0)
ax.loglog(g, cyfit.cy_eta(g, *P(fw)), '-', color=BLUE, label=rf'best, $\lambda$ = {fw["lam"]:.0f} s')
for (e0, ei, lam, a, n, Sv), (ls, c) in zip(Z['sk_alt'], [('--', ORANGE), (':', GREEN)]):
    ax.loglog(g, cyfit.cy_eta(g, e0, ei, lam, a, n), ls, color=c, label=rf'$\lambda$ = {lam:g} s')
ax.loglog(gd, eta, 'o', mfc='none', mec=INK, mew=0.9, ms=4, label='data')
ax.set_xlabel(r'shear rate (s$^{-1}$)'); ax.set_ylabel(r'viscosity (mPa$\cdot$s)')
ax.legend(loc='upper right', fontsize=7, handlelength=1.6)
ax.set_title('Fits in the 95% set: same data, different $\\eta_0$', loc='left', fontsize=9)
ax = axs[1]
A, N = M['a_grid'], M['n_grid']
pc = ax.pcolormesh(A, N, np.clip(np.log10(M['Smap'] / Smin), 0, 2).T, shading='auto', cmap='viridis', vmin=0, vmax=2)
nr = (M['flag'] != 0).astype(float)
ax.contourf(A, N, nr.T, levels=[0.5, 1.5], colors='none', hatches=['////'])
ax.contour(A, N, (M['Smap'] / Smin).T, levels=[S['thresholds']['2'] / Smin], colors='w', linewidths=1.3)
ax.plot([fw['a']], [fw['n']], '*', color=ORANGE, ms=9, mec='k', mew=0.4)
ax.set_xscale('log'); ax.set_xticks([0.3, 1, 4])
ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel(r'Yasuda parameter $a$'); ax.set_ylabel(r'power-law index $n$')
ax.text(0.04, 0.93, 'hatched: no finite $\\lambda$', transform=ax.transAxes, color='k', fontsize=8, va='top', bbox=dict(facecolor='w', edgecolor='none', alpha=0.85, pad=1.5))
ax.text(0.96, 0.05, '95% region', transform=ax.transAxes, color='w', fontsize=8, ha='right')
ax.set_title('Fit without starting values and profiled map', loc='left', fontsize=9)
cb = fig.colorbar(pc, ax=ax, pad=0.02); cb.set_label(r'$\log_{10}(S_{\rm p}/S_{\min})$', fontsize=8.5); cb.ax.tick_params(direction='in', labelsize=8)
fig.tight_layout(w_pad=0.8)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIG, 'graphical_abstract.' + ext), dpi=400)
print('graphical abstract written')
