"""LaTeX macros and tables for every number quoted in the manuscript.

Generated from the archived results in results/ and, for a few numbers that
involve the measured values (lowest shear rate, residuals of the blood fits),
from the input data in data/, which are not redistributed (see data/README.md).
Writes manuscript/numbers.tex and manuscript/tables/; the manuscript itself is
not part of this repository.
"""
import glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import cyfit
from paperdata import load_data, read_json
RES = os.path.join(HERE, '..', 'results'); MAN = os.path.join(HERE, '..', 'manuscript')
os.makedirs(os.path.join(MAN, 'tables'), exist_ok=True)
macros = {}


def sig(x, n=4):
    """Number to n significant figures, plain or scientific in siunitx form."""
    if x == 0:
        return '0'
    e = int(np.floor(np.log10(abs(x))))
    if -3 <= e < 5:
        dec = max(0, n - 1 - e)
        return f'{x:.{dec}f}'
    m = x / 10 ** e
    return f'{m:.{n-1}f}e{e}'


def num(x, n=4, unit=None):
    s = sig(x, n)
    return rf'\SI{{{s}}}{{{unit}}}' if unit else rf'\num{{{s}}}'


def pct(x):
    return rf'{100*x:.0f}\%'


ps = read_json(os.path.join(RES, 'ps285k_summary.json'))
sk = read_json(os.path.join(RES, 'skalak_summary.json'))
syn = read_json(os.path.join(RES, 'synthetic_summary.json'))
dat = np.c_[load_data('ps285k')]

# polystyrene
fw, fl = ps['fit_w'], ps['fit_log']
macros.update(PSm=str(ps['m']), PSgdmin=num(dat[:, 0].min(), 3, 's^{-1}'),
              PSetazero=num(fw['eta0'], 4, r'Pa.s'), PSetainf=num(fw['etainf'], 4, r'Pa.s'), PSlam=num(fw['lam'], 4, 's'),
              PSa=num(fw['a'], 4), PSn=num(fw['n'], 4), PSSmin=num(ps['S_min_w'], 4),
              PSlogetazero=f"{np.log10(fl['eta0']):.5f}", PSlogetainf=f"{np.log10(fl['etainf']):.5f}",
              PSloglam=num(fl['lam'], 5, 's'), PSloga=f"{fl['a']:.5f}", PSlogn=f"{fl['n']:.5f}", PSSlog=num(fl['S_log'], 6),
              PSnodes=str(ps['n_nodes']), PSnoroot=str(ps['n_edge_hi'] + ps['n_edge_lo']),
              PSdefaulttime=r'\SI{%.1f}{s}' % ps.get('t_default_s', 0.6), PSfinetime=r'\SI{%.1f}{s}' % ps['t_total_s'])
kim = ps['comparison']['kim']
macros.update(PSmclamS=f"{kim['lam_excluded']['S_ratio'][0]:.0f}--{kim['lam_excluded']['S_ratio'][2]:.0f}",
              PSmcetaS=f"{kim['eta0_excluded']['S_ratio'][0]:.0f}--{kim['eta0_excluded']['S_ratio'][2]:.0f}",
              PSmclamRtwo=f"{np.floor(kim['lam_excluded']['R2log_min']*1000)/1000:.3f}",
              PSmcinfo=f"{100*(kim['informed']['S_ratio'][0]-1):.0f}--{100*(kim['informed']['S_ratio'][2]-1):.0f}\\%",
              PSmcwide=f"{kim['wide']['S_ratio'][0]:.1f} to {kim['wide']['S_ratio'][2]:.1f}",
              PSlmrand=pct(ps['comparison']['lm_random']['success']))
F = ps['flow']
macros.update(PSflowmed=pct(F['rel_in_window_median']), PSflowdec=pct(F['rel_1dec_below']))
# extent of the joint 95% region of (a, n) on the zoomed profiled map, and its spread relative to the fit
Zf = np.load(os.path.join(RES, 'figure_data.npz'))
_in = Zf['ps_zoom_S'] <= ps['thresholds']['2']
_a, _n = Zf['ps_zoom_a'][_in.any(axis=1)], Zf['ps_zoom_n'][_in.any(axis=0)]
_fa, _fn = ps['fit_w']['a'], ps['fit_w']['n']
macros.update(PSregalo=f"{_a.min():.2f}", PSregahi=f"{_a.max():.2f}", PSregnlo=f"{_n.min():.3f}", PSregnhi=f"{_n.max():.3f}",
              PSregaminus=f"{100*(1-_a.min()/_fa):.0f}", PSregaplus=f"{100*(_a.max()/_fa-1):.0f}",
              PSregnminus=f"{100*(1-_n.min()/_fn):.0f}", PSregnplus=f"{100*(_n.max()/_fn-1):.0f}")
# one-parameter profile intervals of n and eta0, relative to the fit
_P = ps['profile95_exact']
macros.update(PSprofnminus=f"{100*(1-_P['n']['lo']/_fn):.0f}", PSprofnplus=f"{100*(_P['n']['hi']/_fn-1):.0f}",
              PSprofetaminus=f"{100*(1-_P['eta0']['lo']/ps['fit_w']['eta0']):.0f}",
              PSprofetaplus=f"{100*(_P['eta0']['hi']/ps['fit_w']['eta0']-1):.0f}")
# time constant below which eta_inf >= 0 is active on the optimal-exponent curve (step in F)
_M = np.load(os.path.join(RES, 'ps285k_maps.npz'))
_con = cyfit.determinant(cyfit.Data(*load_data('ps285k')), _M['L'], ps['fit_w']['a'], ps['fit_w']['n'])[4]
_k = np.where(np.diff(_con.astype(int)) != 0)[0]
macros.update(PSconlam=r'\SI{%.2f}{s}' % np.exp(0.5 * (_M['L'][_k[0]] + _M['L'][_k[0] + 1])))
# how close the lowest-rate data come to the zero-shear plateau
macros.update(PSetamaxratio=f"{100*dat[:, 1].max()/ps['fit_w']['eta0']:.0f}\\%")
# blood
fw, fl = sk['fit_w'], sk['fit_log']
macros.update(SKetazero=num(fw['eta0'], 4, r'mPa.s'), SKetainf=num(fw['etainf'], 4, r'mPa.s'), SKlam=num(fw['lam'], 4, 's'),
              SKa=num(fw['a'], 4), SKn=num(fw['n'], 4),
              SKlogetazero=num(fl['eta0'], 4, r'mPa.s'), SKlogetainf=num(fl['etainf'], 4, r'mPa.s'), SKloglam=num(fl['lam'], 4, 's'),
              SKloga=num(fl['a'], 4), SKlogn=num(fl['n'], 4))
Dk = cyfit.Data(*load_data('skalak'))
G = np.array([89.8, 3.03, 14.2, 2.15, 0.339]); Pk = np.array([fl['eta0'], fl['etainf'], fl['lam'], fl['a'], fl['n']])
macros.update(SKSln=num(cyfit.S_log_params(Dk, Pk)[0] * np.log(10) ** 2, 5), SKSlnG=num(cyfit.S_log_params(Dk, G)[0] * np.log(10) ** 2, 5))
pe = sk['profile95_exact']
macros.update(SKregnmax=f"{sk['region_an_p2']['n'][1]:.2f}", SKregnoroot=str(sk['region_an_p2']['edge_nodes_in_region']),
              SKregnodes=str(sk['region_an_p2']['nodes']), SKetainflo=f"{pe['etainf']['lo']:.2f}", SKetainfhi=f"{pe['etainf']['hi']:.2f}",
              SKnhi=f"{pe['n']['hi']:.3f}", SKlamlo=f"{pe['lam']['lo']:.2f}", SKetazerolo=f"{pe['eta0']['lo']:.1f}")
kk = sk['comparison']['kim']['wide']
macros.update(SKmcwide=f"{100*(kk['S_ratio'][0]-1):.0f}--{100*(kk['S_ratio'][2]-1):.0f}\\%", SKmcwidelamlo=f"{kk['lam'][0]:.1f}", SKmcwidelamhi=f"{kk['lam'][1]:.0f}", SKmcwidealo=f"{kk['a'][0]:.2f}", SKmcwideahi=f"{kk['a'][1]:.2f}",
              SKlmrand=pct(sk['comparison']['lm_random']['success']))
F = sk['flow']
macros.update(SKflowmed=pct(F['rel_in_window_median']), SKflowlow=pct(F['rel_at_low_end']), SKflowdec=pct(F['rel_1dec_below']),
              SKflowlindec=pct(F['lin_rel_1dec_below']))
# synthetic
S = syn['summary']
macros.update(SYNnrep=str(syn['nrep']), SYNnfits=str(syn['nrep'] * 24), SYNnstart=str(syn['nstart']))
ours = [v['ours_success'] for v in S.values()]; lm = [v['lm_rand_success'] for v in S.values()]; gross = [v['lm_rand_gross'] for v in S.values()]
hand = [v['hand_success'] for v in S.values()]; cov = [v['cover_an'] for v in S.values()]; tt = [v['t_fit_median'] for v in S.values()]
macros.update(SYNoursmin=pct(min(ours)), SYNlmmin=pct(min(lm)), SYNlmmax=pct(max(lm)), SYNgrossmax=pct(max(gross)),
              SYNhandmin=pct(min(hand)), SYNcovmin=pct(min(cov)), SYNcovmax=pct(max(cov)),
              SYNtmin=f'{min(tt):.2f}', SYNtmax=f'{max(tt):.2f}')
_ttr = [1e3 * v['t_tr_median'] for v in S.values()]
macros.update(SYNtrmin=f'{min(_ttr):.0f}', SYNtrmax=f'{max(_ttr):.0f}')

# flow-rate ratios Q_max/Q_min of the 95 % band
for tag, pre in [('ps285k', 'PS'), ('skalak', 'SK')]:
    M = np.load(os.path.join(RES, f'{tag}_maps.npz')); gw = M['gw']; g0, g1 = M['gd_range']
    i = np.argmin(np.abs(gw - g0)); j = np.argmin(np.abs(gw - g0 / 10))
    inw = (gw >= g0) & (gw <= g1)
    r = M['gapp_hi'] / M['gapp_lo']; rl = M['gapp_lin_hi'] / M['gapp_lin_lo']
    macros[pre + 'flowratiowinmax'] = f'{r[inw].max():.2f}'
    macros[pre + 'flowratiolow'] = f'{r[i]:.2f}'
    macros[pre + 'flowratiodec'] = f'{r[j]:.2f}' if r[j] < 10 else f'{r[j]:.0f}'
    macros[pre + 'flowlinratiodec'] = f'{rl[j]:.2f}' if rl[j] < 10 else f'{rl[j]:.0f}'
    macros[pre + 'flowgwdec'] = num(gw[j], 2, 's^{-1}')
    macros[pre + 'notch'] = num(gw[np.argmin(r)], 1, 's^{-1}')
macros['IDmaxdiff'] = num(max(ps['identity_maxdiff'], sk['identity_maxdiff']), 1)
# finite evaluations; the count varies by a few between platforms, so it is quoted to the nearest thousand
macros['IDnpoints'] = r'\num{%d}' % (1000 * round((ps['identity_npoints'] + sk['identity_npoints']) / 1000))
# robustness checks (scripts/robustness_checks.py)
rb = read_json(os.path.join(RES, 'robustness_summary.json'))
g = rb['global']; gs = g['synthetic']
dev = max(abs(g[t]['ratio'] - 1) for t in ('ps285k', 'skalak'))
dev = max(dev, abs(gs['ratio_max'] - 1), abs(gs['ratio_min'] - 1))
alls = [v for t in ('ps285k', 'skalak') for k in ('window', 'lam_grid', 'an_grid') for v in g[t][k].values()]
griddev = max(max(abs(v / g[t]['S_ours'] - 1) for k in ('window', 'lam_grid', 'an_grid') for v in g[t][k].values())
              for t in ('ps285k', 'skalak'))
lam_ex = max(g['ps285k']['lam_resolution']['max_rel_excess'], g['skalak']['lam_resolution']['max_rel_excess'], gs['lam_rel_excess_max'])
lam_bad = g['ps285k']['lam_resolution']['n_nodes_worse'] + g['skalak']['lam_resolution']['n_nodes_worse'] + gs['lam_nodes_worse_total']
lam_all = g['ps285k']['lam_resolution']['n_nodes'] + g['skalak']['lam_resolution']['n_nodes'] + gs['n'] * 25 * 19
macros.update(RBnsyn=str(gs['n']), RBmaxdev=num(max(dev, 1e-15), 1), RBgriddev=num(max(griddev, 1e-15), 1),
              RBlamexcess=num(lam_ex, 1), RBlamworse=str(lam_bad), RBlamnodes=r'\num{%d}' % lam_all,
              RBmultimin=str(int(max(g['ps285k']['max_local_min'], g['skalak']['max_local_min'],
                                     max(r['max_local_min'] for r in gs['rows'])))))
b = rb['baseline']
macros.update(BLpsrand=pct(b['ps285k']['rand']['success']), BLpslocal=pct(b['ps285k']['rand']['local']),
              BLpsinadm=pct(b['ps285k']['rand']['inadmissible']), BLskrand=pct(b['skalak']['rand']['success']),
              BLskinadm=pct(b['skalak']['rand']['inadmissible']), BLpsones=b['ps285k']['ones'], BLskones=b['skalak']['ones'],
              BLsynn=str(b['synthetic']['n']), BLsynones=pct(b['synthetic']['ones']['success']),
              BLsynhand=pct(b['synthetic']['hand']['success']), BLsynhandinadm=pct(b['synthetic']['hand']['inadmissible']),
              BLsynrand=pct(b['synthetic']['rand']['success']), BLsynrandinadm=pct(b['synthetic']['rand']['inadmissible']))
# software versions of the archived baseline, and the same baseline repeated with another SciPy version
_v = b['versions']
macros.update(SWpython=_v['python'], SWnumpy=_v['numpy'], SWscipy=_v['scipy'])
_alt = sorted(glob.glob(os.path.join(RES, 'robustness_baseline_scipy-*.json')))
if _alt:
    ba = read_json(_alt[-1])['baseline']
    words = {'success': 'reached the minimum', 'local': 'stopped at a local minimum', 'inadmissible': 'ended at inadmissible values'}
    macros.update(BLaltscipy=ba['versions']['scipy'], BLaltpsrand=pct(ba['ps285k']['rand']['success']),
                  BLaltpslocal=pct(ba['ps285k']['rand']['local']), BLaltpsinadm=pct(ba['ps285k']['rand']['inadmissible']),
                  BLaltpsones=words[ba['ps285k']['ones']], BLaltskrand=pct(ba['skalak']['rand']['success']),
                  BLaltsynones=pct(ba['synthetic']['ones']['success']), BLaltsynhand=pct(ba['synthetic']['hand']['success']),
                  BLaltsynrand=pct(ba['synthetic']['rand']['success']))
rd = rb['residuals']; dp, dk = rd['ps285k']['diagnostics'], rd['skalak']['diagnostics']
bt = rd['ps285k']['bootstrap']; bb = bt['intervals']['6']; bi = bt['intervals']['1']; pr = bt['profile']
fwp = ps['fit_w']
iid = max(abs(bi[k][j] / pr[k][j] - 1) for k in pr for j in (0, 1))
macros.update(RSpsruns=str(dp['runs']), RSpsrunsexp=f"{dp['runs_expected']:.0f}", RSpsrunsp=num(dp['runs_p'], 1),
              RSpslag=f"{dp['lag1']:.2f}", RSpsdw=f"{dp['durbin_watson']:.2f}", RSpsmax=f"{100*dp['max_abs']:.0f}\\%",
              RSpsrms=f"{100*dp['rms']:.1f}\\%",
              RSskrunsp=f"{dk['runs_p']:.2f}", RSsklag=f"{dk['lag1']:.2f}", RSbootB=str(bt['B']),
              RSiiddiff=f"{100*iid:.0f}\\%",
              RSbnminus=f"{100*(1-bb['n'][0]/fwp['n']):.0f}", RSbnplus=f"{100*(bb['n'][1]/fwp['n']-1):.0f}",
              RSbamin=f"{bb['a'][0]:.2f}", RSbamax=f"{bb['a'][1]:.2f}",
              RSblamminus=f"{100*(1-bb['lam'][0]/fwp['lam']):.0f}", RSblamplus=f"{100*(bb['lam'][1]/fwp['lam']-1):.0f}",
              RSbetaminus=f"{100*(1-bb['eta0'][0]/fwp['eta0']):.0f}", RSbetaplus=f"{100*(bb['eta0'][1]/fwp['eta0']-1):.0f}",
              RSwidelo=f"{min((bb[k][1]-bb[k][0])/(pr[k][1]-pr[k][0]) for k in ('eta0', 'lam', 'a', 'n')):.1f}",
              RSwidehi=f"{max((bb[k][1]-bb[k][0])/(pr[k][1]-pr[k][0]) for k in ('eta0', 'lam', 'a', 'n')):.1f}")
# sensitivity to the block length, and the flow-rate band of the block-bootstrap fits
_w = {b: [(bt['intervals'][b][k][1] - bt['intervals'][b][k][0]) / (pr[k][1] - pr[k][0]) for k in ('eta0', 'lam', 'a', 'n')]
      for b in ('4', '6', '8')}
_fr = bb['flow_ratio']
macros.update(RSblkwidelo=f"{min(min(v) for v in _w.values()):.1f}", RSblkwidehi=f"{max(max(v) for v in _w.values()):.1f}",
              RSflowbootwin=f"{_fr['in_window_max']:.2f}", RSflowbootdec=f"{_fr['one_decade_below']:.2f}",
              RSflowbootiiddec=f"{bi['flow_ratio']['one_decade_below']:.2f}")
cv = rb['coverage']['range_min_median_max']; P4 = ['n', 'lam', 'eta0', 'etainf', 'a']
nanmax = max(v['wald_nan_n'] for v in rb['coverage']['by_combination'].values())
macros.update(CVprofmin=pct(min(cv['prof_' + k][0] for k in P4)), CVprofmax=pct(max(cv['prof_' + k][2] for k in P4)),
              CVprofmedlo=pct(min(cv['prof_' + k][1] for k in P4)), CVprofmedhi=pct(max(cv['prof_' + k][1] for k in P4)),
              CVwaldmin=pct(min(cv['wald_' + k][0] for k in P4)), CVwaldmax=pct(max(cv['wald_' + k][2] for k in P4)),
              CVwaldnan=pct(nanmax))
fl_ = rb['flow']
psd = max(abs(fl_['ps285k']['optimised_ratio_window'][j] / fl_['ps285k']['cloud41']['ratio'][j] - 1) for j in (0, 1))
macros.update(FLpsdiff=f"{100*psd:.0f}\\%" if psd >= 0.01 else r'1\%',
              FLskcloudsixtyone=f"{fl_['skalak']['cloud61']['ratio'][1]:.0f}",
              FLskoptwin=f"{fl_['skalak']['optimised_ratio_window'][1]:.0f}",
              FLsksisko=f"{fl_['skalak']['optimised_ratio_sisko'][1]:.0f}",
              FLsklowopt=f"{fl_['skalak']['optimised_ratio_window'][0]:.2f}",
              # every sampled or optimised ratio is a lower bound of the true range, so the largest of them, rounded down
              FLskatleast=f"{int(np.floor(max(fl_['skalak']['cloud41']['ratio'][1], fl_['skalak']['cloud61']['ratio'][1], fl_['skalak']['optimised_ratio_window'][1])))}",
              FLlinoversisko=f"{float(macros['SKflowlinratiodec'])/fl_['skalak']['optimised_ratio_sisko'][1]:.0f}")
# goodness of fit and extra-sum-of-squares tests of the simpler models against the full fit
def _pv(x):
    return num(x, 1) if x < 0.01 else f'{x:.2f}'


for _S, pre in ((ps, 'PS'), (sk, 'SK')):
    _g = _S['goodness_of_fit']; _m = {q['name'].split(' ')[0]: q for q in _S['simpler_models']['models']}
    macros.update({pre + 'gofs': f"{100*_g['residual_std_error']:.1f}\\%", pre + 'gofrsq': f"{_g['r_squared_log']:.4f}",
                   pre + 'pcross': _pv(_m['Cross']['p_value']), pre + 'pcarreau': _pv(_m['Carreau']['p_value']),
                   pre + 'psisko': _pv(_m['Sisko']['p_value']),
                   pre + 'Scross': f"{_m['Cross']['S_w']/_g['S_w']:.2f}", pre + 'Scarreau': f"{_m['Carreau']['S_w']/_g['S_w']:.2f}",
                   pre + 'Ssisko': f"{_m['Sisko']['S_w']/_g['S_w']:.2f}"})
# nodes without an interior root: value at the end of the lam window against the infimum beyond it
si = rb['sisko']
macros.update(SIpsone=num(100 * si['ps285k']['max_excess_a_ge_1'], 1) + r'\%', SIskone=f"{100*si['skalak']['max_excess_a_ge_1']:.0f}\\%",
              SIskmax=f"{1 + si['skalak']['max_excess']:.1f}", SIpsmax=f"{1 + si['ps285k']['max_excess']:.1f}",
              SIskregadd=f"{100*(si['skalak']['region_nodes_extended']/si['skalak']['region_nodes']-1):.0f}\\%",
              SIskregn=f"{si['skalak']['region_n_max_extended']:.2f}",
              SIpsregsame=str(si['ps285k']['region_nodes_extended'] == si['ps285k']['region_nodes']))
bs = rb['bisection']
macros['BSbrent'] = num(max(abs(v['brent_minus_bisection']) for v in bs.values()), 1)
# truncated windows (blood-like data that start at or beyond the transition)
tr = rb['truncated']; T = tr['by_combination']
_tv = lambda k: [v[k] for v in T.values()]
macros.update(TRnsets=str(tr['nrep'] * len(T)), TRnrep=str(tr['nrep']),
              TRoursmin=pct(min(_tv('ours_success'))), TRoursmax=pct(max(_tv('ours_success'))),
              TRnmiss=str(round(tr['nrep'] * sum(1 - x for x in _tv('ours_success')))),
              TRnoutside=str(round(tr['nrep'] * sum(_tv('lower_only_outside')))),
              TRexcout=f"{100*max(_tv('ours_excess_max')):.1f}\\%",
              TRninside=str(sum(_tv('n_lower_inside'))), TRexcinside=f"{100*max(_tv('ours_excess_inside_max')):.1f}\\%",
              TRhandmin=pct(min(_tv('hand_success'))), TRrandmin=pct(min(_tv('rand_success'))),
              TRrandoutmax=pct(max(_tv('rand_outside'))),
              TRnspread=str(sum(_tv('n_spread_gt_1dec'))), TRspreadmax=f"{max(_tv('lam_spread_dec_max')):.1f}",
              TRnunflagged=str(sum(_tv('n_spread_unflagged'))),
              TRnorootmax=pct(max(_tv('flag_noroot'))), TRflagmax=pct(max(_tv('flag_any'))),
              TRcovmin=pct(min(v['prof_' + k] for v in T.values() for k in P4)),
              TRcovmax=pct(max(v['prof_' + k] for v in T.values() for k in P4)))
mc = rb['mc']
macros.update(MCtenwide=f"{mc['wide'][0]:.1f}--{mc['wide'][1]:.1f}", MCtenlam=f"{mc['lam_excluded'][0]:.0f}--{mc['lam_excluded'][1]:.0f}")
# joint 95 % region of (a, n) for one realisation of set A (1 % noise) against window width (figure_data.npz)
for w, wn in ((2, 'two'), (3, 'three'), (4, 'four'), (6, 'six')):
    _S = Zf[f'win{w}_S']; _r = _S <= cyfit.thresholds(float(Zf[f'win{w}_Smin']), int(Zf[f'win{w}_m']), 2)
    _nn = Zf['win_n'][_r.any(axis=0)]
    macros[f'WIN{wn}nlo'] = f'{_nn.min():.2f}'; macros[f'WIN{wn}nhi'] = f'{_nn.max():.2f}'
    macros[f'WIN{wn}nodes'] = str(int(_r.sum()))
macros['WINdn'] = f"{Zf['win_n'][1] - Zf['win_n'][0]:.2f}"
# truncation test (scripts/truncation_study.py): lowest-rate points of the PS 285k curve removed one at a time
tc = read_json(os.path.join(RES, 'truncation_summary.json'))
_rows = tc['rows']; _f0 = _rows[0]['fit']; _gd = dat[:, 0]
_x = np.array([_gd[r['removed']] * _f0['lam'] for r in _rows])          # lowest retained rate times lambda*


def _open(c, side='hi'):
    return c[side] is None or c['open_' + side] or c['limited_by_bounds_' + side]


def _fac(x):
    return f'{x:.2f}' if x < 10 else f'{x:.0f}'
_ce = [r['profile95_exact']['eta0'] for r in _rows]; _cl = [r['profile95_exact']['lam'] for r in _rows]
_op = np.array([_open(c) for c in _ce]); _opl = np.array([_open(c) for c in _cl])
assert np.array_equal(_op, _opl) and not any(c['lo'] is None or c['open_lo'] for c in _cl)
_kd = min(r['removed'] for r in _rows if _cl[r['removed']]['limited_by_bounds_lo'])   # lower end reached with a at its bound
_k1 = int(np.argmin(np.abs(np.log(_x))))                                 # truncation closest to gdot_min lambda* = 1
_kc = int(np.nonzero(~_op)[0].max()); _ko = int(np.nonzero(_op)[0].min()) # last closed, first open
assert _ko == _kc + 1
_ka = min(r['removed'] for r in _rows if r['fit']['at_a_bound'] or abs(r['fit']['a'] - tc['a_bounds'][1]) < 1e-6)
_kn = min(r['removed'] for r in _rows if r['fit']['at_lam_bound'])
_prod = [_cl[k]['lo'] * _gd[k] for k in range(len(_rows)) if _op[k]]
_prodw = [_rows[k]['lam_lo_wide_a'] * _gd[k] for k in range(len(_rows)) if _op[k]]
_inside = sum((c['lo'] <= _f0['eta0'] and (_open(c) or _f0['eta0'] <= c['hi'])) and (l['lo'] <= _f0['lam'] and (_open(l) or _f0['lam'] <= l['hi']))
              for c, l in zip(_ce, _cl))
_dr = [r['fit']['eta0'] / _f0['eta0'] for r in _rows]; _nn = [r['fit']['n'] for r in _rows]
# fitted eta0 relative to the full-data value: fits with an interior root, and edge values without one
# (the local refinement can stop within 1 % of the upper end of the lambda window, 1e2/gd_min, where the residual is flat)
_edge = [r['fit']['at_lam_bound'] or r['fit']['lam'] * _gd[k] > 99 for k, r in enumerate(_rows)]
assert all(_edge[_kn:]) and not any(_edge[:_kn])
_dr_root = [d for d, e in zip(_dr, _edge) if not e]
_dr_edge = [d for d, e in zip(_dr, _edge) if e]
_cn = [r['profile95_exact']['n'] for r in _rows]
assert all(c['lo'] is not None and c['hi'] is not None and not c['open_lo'] and not c['open_hi'] for c in _cn)
_kb = tc['band_removed']; _Z = np.load(os.path.join(RES, 'truncation_bands.npz')); _gref = 1e-5
_bw = {k: np.interp(np.log(_gref), np.log(_Z['gg']), np.log(_Z[f'hi_{k}'] / _Z[f'lo_{k}'])) for k in _kb}
macros.update(TCkmax=str(tc['removed_max']), TCnsets=str(len(_rows)), TCxfull=f"{_x[0]:.2f}",
              TCinvlam=num(1 / _f0['lam'], 2, 's^{-1}'),
              TConek=str(_k1), TConex=f"{_x[_k1]:.2f}",
              TConeetalo=f"{_ce[_k1]['lo']/_f0['eta0']:.2f}", TConeetahi=f"{_ce[_k1]['hi']/_f0['eta0']:.2f}",
              TConelamlo=f"{_cl[_k1]['lo']/_f0['lam']:.2f}", TConelamhi=f"{_cl[_k1]['hi']/_f0['lam']:.2f}",
              TCclosedx=f"{_x[_kc]:.1f}", TCclosedetahi=_fac(_ce[_kc]['hi'] / _f0['eta0']), TCclosedlamhi=_fac(_cl[_kc]['hi'] / _f0['lam']),
              TCopenx=f"{_x[_ko]:.1f}", TCabound=f"{_x[_ka]:.1f}", TCnoroot=f"{_x[_kn]:.0f}",
              TCprodmin=f"{min(_prod):.2f}", TCprodmax=f"{max(_prod):.2f}", TCprodwmin=f"{min(_prodw):.2f}", TCprodwmax=f"{max(_prodw):.2f}",
              TCawide=f"{tc['a_wide'][1]:.0f}", TCdepx=f"{_x[_kd]:.1f}", TCinside=str(_inside),
              TCdriftmin=f"{min(_dr_root):.2f}", TCdriftmax=f"{max(_dr_root):.2f}",
              TClastrootx=f"{_x[_kn - 1]:.0f}", TCedgemin=f"{min(_dr_edge):.2f}", TCedgemax=f"{max(_dr_edge):.1f}", TCnmin=f"{min(_nn):.3f}", TCnmax=f"{max(_nn):.3f}",
              TCnlo=f"{min(c['lo'] for c in _cn):.3f}", TCnhi=f"{max(c['hi'] for c in _cn):.3f}",
              TCbandka=str(_kb[1]), TCbandkb=str(_kb[2]), TCbandxa=f"{_x[_kb[1]]:.1f}", TCbandxb=f"{_x[_kb[2]]:.0f}",
              TCbandetaa=f"{_rows[_kb[1]]['fit']['eta0']/_f0['eta0']:.2f}", TCbandwa=f"{np.exp(_bw[_kb[1]]):.1f}",
              TCbandwb=f"{np.exp(_bw[_kb[2]]):.0f}", TCbandgref=num(_gref, 1, 's^{-1}'),
              SKlamloprod=f"{sk['profile95_exact']['lam']['lo'] * Dk.gd.min():.2f}",
              SKinvlamlo=num(1 / sk['profile95_exact']['lam']['lo'], 2, 's^{-1}'))

with open(os.path.join(MAN, 'numbers.tex'), 'w') as f:
    f.write('% generated by scripts/make_numbers.py -- do not edit\n')
    for k_, v in macros.items():
        f.write('\\newcommand{\\%s}{%s}\n' % (k_, v))


# Table: intervals
def tx(x, n=4):
    """Number in LaTeX math, n significant figures, powers of ten for large or small values."""
    if x == 0:
        return '$0$'
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e < 5:
        dec = max(0, n - 1 - e)
        return f'${x:.{dec}f}$'
    return f'${x / 10**e:.{n-1}f}\\times10^{{{e}}}$'


def cell(p, key, scale=1.0, fmt='{:.4g}'):
    d = p['profile95_exact'][key]
    lo = 'open' if d['lo'] is None else tx(d['lo'] * scale, 3) + (r'$^\dagger$' if d.get('limited_by_bounds_lo') else '')
    hi = 'open' if d['hi'] is None else tx(d['hi'] * scale, 3) + (r'$^\dagger$' if d.get('limited_by_bounds_hi') else '')
    return f'[{lo}, {hi}]'


def wcell(p, key, scale=1.0, fmt='{:.4g}'):
    lo, hi = p['wald95'][key]
    return f'[{tx(lo*scale, 3)}, {tx(hi*scale, 3)}]'


rows = [('$\\eta_0$', 'eta0'), ('$\\eta_\\infty$', 'etainf'), ('$\\lambda$ (s)', 'lam'), ('$a$', 'a'), ('$n$', 'n')]
L = [r'\begin{tabular}{lccc}', r'\toprule', r'Parameter & fit & 95\% profile interval & 95\% linearised interval\\']
for P, name, unit in [(ps, 'PS 285k', r'Pa$\cdot$s'), (sk, 'Blood', r'mPa$\cdot$s')]:
    L += [r'\midrule', r'\multicolumn{4}{l}{\textit{' + name + r'}, viscosities in ' + unit + r'}\\']
    for lab, key in rows:
        L.append(f"{lab} & {tx(P['fit_w'][key])} & {cell(P, key)} & {wcell(P, key)}\\\\")
L += [r'\bottomrule', r'\end{tabular}']
with open(os.path.join(MAN, 'tables', 'intervals.tex'), 'w') as f:
    f.write('\n'.join(L) + '\n')

# Table: Monte Carlo
names = [('informed', 'informed'), ('wide', 'wide'), ('lam_excluded', r'wide, excludes $\lambda^\ast$'), ('eta0_excluded', r'wide, excludes $\eta_0^\ast$')]
L = [r'\begin{tabular}{llcccc}', r'\toprule', r'Data & Box & $S_{\mathrm{w}}/S_{\min}$ & min.\ $R^2$ & $a$ & $\lambda$ (s)\\', r'\midrule']
for tag, P in [('PS 285k', ps), ('Blood', sk)]:
    for i, (key, lab) in enumerate(names):
        v = P['comparison']['kim'][key]
        L.append(f"{tag if i == 0 else ''} & {lab} & {v['S_ratio'][0]:#.3g}--{v['S_ratio'][2]:#.3g} & {np.floor(v['R2log_min']*1e4)/1e4:.4f} & {v['a'][0]:.2f}--{v['a'][1]:.2f} & {tx(v['lam'][0], 3)}--{tx(v['lam'][1], 3)}\\\\")
    if tag == 'PS 285k':
        L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}']
with open(os.path.join(MAN, 'tables', 'montecarlo.tex'), 'w') as f:
    f.write('\n'.join(L) + '\n')
print(len(macros), 'macros written')
