"""make_behavior_figs.py - model-structure / behavior figures from the FROZEN nested estimators (nested3.py); no new model family.
Fits: Hammerstein (40 ALS its) on the full unique period (A-C, instance 20, circular lags) or the full record minus 60-sample edges (D) to extract static curve and FIR.
Held-out residual spectra: same fold fits as e10 (A-C 2-fold halves; D 10 folds, margin 40), stitched. Display modulation: 16-QAM for every condition (instance 20 for A-C).
Outputs: figs/fig_hier.pdf, fig_resp.pdf, fig_resid_AB.pdf, fig_resid_CD.pdf, fig_map.pdf, fig_interface.pdf ; results/res8_model_params.json
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import scipy.signal as sg
import nested3 as n
from common import load, periods
from dcommon import loadD
n.W = list(range(-3, 9))
OUT = os.path.join(str(RESULTS), 'figs'); RES = str(RESULTS); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.grid': True, 'grid.alpha': .3, 'figure.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False})
norm = lambda x, y: (x / np.sqrt(np.mean(abs(x) ** 2)) * 0.5, y / np.sqrt(np.mean(abs(y) ** 2)) * 0.5)
Q = {'A': ('D-Band_GaN', '7GBd'), 'B': ('D-Band_GaN', '1GBd'), 'C': ('H-Band_InGaAs', '1GBd')}
MOD = {1: 'QPSK', 2: '16QAM', 3: '64QAM'}
NAME = {'M0': 'Static nonlinear', 'M1a': 'Static + linear dynamics', 'M1H': 'Hammerstein', 'M2': 'Nonlinear memory'}
COL = {'M0': '#7f7f7f', 'M1a': '#1f77b4', 'M1H': '#2ca02c', 'M2': '#d62728'}
W = n.W; i0 = W.index(0)


def get(c, i, inst=20):
    if c in Q:
        X, Y, Ts, fc = load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{MOD[i]}_{Q[c][1]}_aligned.mat'); xs, ys = periods(X, Y)
        x, y = norm(xs[inst], ys[inst]); return x, y, 1 / Ts, True, n.folds_period(3000)
    X, Y, Ts = loadD(i); x, y = norm(X, Y); return x, y, 1 / Ts, False, n.folds_block(len(x), 10, 40)


# ---------- extracted Hammerstein parameters (full-record fit)
P = {}
for c in 'ABCD':
    for i in (1, 2, 3):
        x, y, fs, circ, folds = get(c, i); Bd = n.build(x, circ)
        rows = np.arange(len(x)) if circ else np.arange(n.EDGE, len(x) - n.EDGE)
        h, cc = n.hammer(Bd['T'][rows], y[rows])
        P[f'{c}{i}'] = dict(fs=fs, B99=float(n.bands(x, fs)), h=[[float(v.real), float(v.imag)] for v in h], c=[[float(v.real), float(v.imag)] for v in cc],
                            a99=float(np.percentile(abs(x), 99.9)))
json.dump(P, open(f'{RES}/res8_model_params.json', 'w'), indent=1)
print('params done', flush=True)
cplx = lambda l: np.array([complex(a, b) for a, b in l])

# ---------- Fig: extracted static curve + linear-dynamic response, A vs B
fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.9))
cA, cB = '#d62728', '#1f77b4'
for tag, col, lab in (('A', cA, '134 GHz, 7 GBd'), ('B', cB, '134 GHz, 1 GBd')):
    for i in (1, 2, 3):
        p = P[f'{tag}{i}']; c = cplx(p['c']); a = np.linspace(1e-3, p['a99'], 200)
        F = sum(c[k] * a * a ** (o - 1) for k, o in enumerate(n.ORD))
        g = 20 * np.log10(abs(F) / a) - 20 * np.log10(abs(c[0])); ph = np.degrees(np.angle(F / a / c[0]))
        xa = 20 * np.log10(a / p['a99'])
        axs[0, 0].plot(xa, g, color=col, lw=1, alpha=.8, label=lab if i == 1 else None)
        axs[1, 0].plot(xa, ph, color=col, lw=1, alpha=.8)
axs[0, 0].set_ylabel('AM/AM: gain re small signal (dB)'); axs[1, 0].set_ylabel('AM/PM (deg)')
axs[1, 0].set_xlabel('input amplitude re 99.9th pct. (dB)'); axs[0, 0].legend(frameon=False, fontsize=6.5); axs[0, 0].set_title('(a) static nonlinearity', fontsize=8)
for j, (tag, col, lab) in enumerate((('A', cA, '134 GHz, 7 GBd'), ('B', cB, '134 GHz, 1 GBd'))):
    for i in (1, 2, 3):
        p = P[f'{tag}{i}']; h = cplx(p['h']); fs = p['fs']; B99 = p['B99']
        f = np.linspace(-0.75 * B99, 0.75 * B99, 601); H = np.array([np.sum(h * np.exp(-2j * np.pi * f_ / fs * np.array(W))) for f_ in f])
        ph = np.unwrap(np.angle(H)); gd = -np.gradient(ph, 2 * np.pi * f) * 1e12            # ps
        mid = (abs(f) <= B99 / 2)
        axs[0, 1 + j].plot(f / 1e9, 20 * np.log10(abs(H) / abs(H[len(f) // 2])), color=col, lw=1, alpha=.8, label=MOD[i])
        axs[1, 1 + j].plot(f / 1e9, gd - np.mean(gd[mid]), color=col, lw=1, alpha=.8)
    for r in (0, 1): axs[r, 1 + j].axvspan(-B99 / 2e9, B99 / 2e9, color='k', alpha=.06)
    axs[0, 1 + j].set_title(f'({"bc"[j]}) linear dynamics, {lab}', fontsize=8); axs[1, 1 + j].set_xlabel('baseband frequency (GHz)')
    axs[0, 1 + j].set_ylabel('|H| re band centre (dB)'); axs[1, 1 + j].set_ylabel('group delay re mean (ps)')
    axs[0, 1 + j].legend(frameon=False, fontsize=6, loc='lower center', ncol=3)
    ylo = {0: -4, 1: -1.5}
fig.tight_layout(); fig.savefig(f'{OUT}/fig_resp.pdf'); plt.close(fig)
# numeric summary for the text
summ = {}
for tag in 'ABCD':
    for i in (1, 2, 3):
        p = P[f'{tag}{i}']; h = cplx(p['h']); fs = p['fs']; B99 = p['B99']
        f = np.linspace(-B99 / 2, B99 / 2, 401); H = np.array([np.sum(h * np.exp(-2j * np.pi * f_ / fs * np.array(W))) for f_ in f])
        mag = 20 * np.log10(abs(H)); ph = np.unwrap(np.angle(H)); gd = -np.gradient(ph, 2 * np.pi * f) * 1e12
        summ[f'{tag}{i}'] = dict(mag_ripple_dB=float(mag.max() - mag.min()), mag_edge_minus_centre_dB=[float(mag[0] - mag[200]), float(mag[-1] - mag[200])], gd_pp_ps=float(gd.max() - gd.min()),
                                   Ts_ps=1e12 / fs, gd_mean_ps=float(gd.mean()), hnorm_offcentre=float(np.sqrt(np.sum(abs(h) ** 2) - 1)))
json.dump(summ, open(f'{RES}/res8_response_summary.json', 'w'), indent=1)
print('resp done', flush=True)

# ---------- held-out residual spectra (stitched), 16QAM
TIERS = ['M0', 'M1H', 'M2']
SP = {}
for c in 'ABCD':
    x, y, fs, circ, folds = get(c, 2); Bd = n.build(x, circ); N = len(y)
    pred = {t: np.zeros(N, complex) for t in ('M0', 'M1a', 'M1H', 'M2')}; valid = np.zeros(N, bool)
    for te, tr in folds:
        o = n.predict_models(Bd, tr, te, y); valid[te] = True
        for t in pred: pred[t][te] = o[t][0]
    nper = 256 if circ else 512
    def psd(z):
        f, Pz = sg.welch(z[valid], fs, nperseg=nper, detrend=False, return_onesided=False); o = np.argsort(f); return f[o], Pz[o]
    f, Py = psd(y); B99 = n.bands(x, fs)
    SP[c] = dict(f=f, B99=B99, Py=Py, R={t: psd(y - pred[t])[1] for t in pred})
    print(c, 'spec', flush=True)


def spec_panel(ax, c, ttl, xl=1.8):
    s = SP[c]; ref = s['Py'].max(); f = s['f'] / s['B99']
    ax.plot(f, 10 * np.log10(s['Py'] / ref), color='k', lw=1, label='measured output')
    for t, ls in (('M0', '-'), ('M1H', '-'), ('M2', '-')):
        ax.plot(f, 10 * np.log10(s['R'][t] / ref), color=COL[t], lw=.9, ls=ls, label=f'residual: {NAME[t].lower()}')
    ax.axvspan(-.5, .5, color='k', alpha=.06); ax.axvspan(.5, 1.5, color='orange', alpha=.07); ax.axvspan(-1.5, -.5, color='orange', alpha=.07)
    ax.set_xlim(-xl, xl); ax.set_title(ttl, fontsize=8); ax.set_xlabel('frequency / $B_{99}$')


for name, cs, ttls in (('AB', 'AB', ('(a) 134 GHz, 7 GBd', '(b) 134 GHz, 1 GBd')), ('CD', 'CD', ('(a) 280 GHz, 1 GBd', '(b) 309 GHz, 1.6 GBd'))):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, c, t in zip(axs, cs, ttls): spec_panel(ax, c, t)
    axs[0].set_ylabel('PSD re peak of measured (dB)'); axs[0].legend(frameon=False, fontsize=6, loc='lower center', ncol=1)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_resid_{name}.pdf'); plt.close(fig)

# ---------- map figure from res7_map.json
M = json.load(open(f'{RES}/res7_map.json')); order = ['B', 'A', 'C', 'D']
lab = {'A': '134 GHz\n7 GBd', 'B': '134 GHz\n1 GBd', 'C': '280 GHz\n1 GBd', 'D': '309 GHz\n1.6 GBd'}
verdict = {'B': 'Static\nnonlinear', 'A': '+ Linear\ndynamics', 'C': '+ Linear dynamics\n(+ nonlinear memory\nfor adjacent band)', 'D': '+ Nonlinear\nmemory'}
fig, ax = plt.subplots(figsize=(7.2, 2.9)); x = np.arange(4); w = .26
d01 = [M[c]['metrics']['nmse']['d01'] for c in order]; d12 = [M[c]['metrics']['nmse']['d12'] for c in order]; b12 = [M[c]['metrics']['band']['d12'] for c in order]
ax.bar(x - w, [d[0] for d in d01], w, yerr=[d[1] for d in d01], color='#1f77b4', capsize=2, label='linear dynamics (full-band NMSE)')
ax.bar(x, [d[0] for d in d12], w, yerr=[d[1] for d in d12], color='#d62728', capsize=2, label='nonlinear memory (full-band NMSE)')
ax.bar(x + w, [d[0] for d in b12], w, yerr=[d[1] for d in b12], color='white', edgecolor='#d62728', hatch='///', capsize=2, label='nonlinear memory (adjacent-band NMSE, post hoc)')
ax.axhline(1.5, color='k', ls='--', lw=.8); ax.text(-.48, 1.62, '1.5 dB', ha='left', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([lab[c] for c in order]); ax.set_ylabel('held-out gain of added structure (dB)'); ax.set_ylim(-0.3, 8.2)
for xi, c in zip(x, order): ax.text(xi, 7.1, verdict[c], ha='center', va='bottom', fontsize=7, fontweight='bold')
ax.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(.5, -.28), ncol=3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_map.pdf'); plt.close(fig)


# ---------- block diagrams
def box(ax, xy, w, h, txt, fc='#f2f2f2', ec='k', fs=7.5, lw=.9):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle='round,pad=0.01,rounding_size=0.03', fc=fc, ec=ec, lw=lw)); ax.text(xy[0] + w / 2, xy[1] + h / 2, txt, ha='center', va='center', fontsize=fs)


def arr(ax, p, q, **k): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=.9, color=k.get('c', 'k'), shrinkA=0, shrinkB=0))


fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]; ax.set_xlim(0, 1.6); ax.set_ylim(0, 1); ax.axis('off'); ax.set_title('(a) Levels I--III, additive realization', fontsize=8)
ax.text(0.02, .52, '$x[n]$', fontsize=8, ha='right', va='center'); ax.plot([.04, .12], [.52, .52], 'k', lw=.9)
for yy, t, c in ((.76, 'static nonlinearity $F(x)$\n(AM/AM, AM/PM)', '#d9d9d9'), (.47, 'linear dynamics\n$\\sum_m h_m\\,x[n-m]$', '#c6dbef'), (.18, 'nonlinear-memory terms $R$\n$x[n-m]|x[n-m-\\ell]|^{p-1}$', '#fcbba1')):
    box(ax, (.30, yy - .09), .80, .18, t, fc=c); ax.plot([.12, .12], [.47, yy], 'k', lw=.9); arr(ax, (.12, yy), (.30, yy)); ax.plot([1.10, 1.22], [yy, yy], 'k', lw=.9)
ax.plot([1.22, 1.22], [.18, .76], 'k', lw=.9); ax.add_patch(Circle((1.30, .47), .05, fc='w', ec='k', lw=.9)); ax.text(1.30, .47, '$\\Sigma$', ha='center', va='center', fontsize=8)
ax.plot([1.22, 1.25], [.47, .47], 'k', lw=.9); arr(ax, (1.35, .47), (1.52, .47)); ax.text(1.55, .47, '$\\hat y[n]$', fontsize=8, va='center')
for yy, t, c in ((.76, 'Level I: static nonlinearity', '#555'), (.47, 'Level II: + linear dynamics', '#1f77b4'), (.18, 'Level III: + nonlinear memory', '#d62728')):
    ax.text(.30, yy + .095, t, fontsize=6.5, color=c, ha='left', va='bottom')
ax.text(.80, .02, 'Level III contains Levels I and II (both realizations)', fontsize=6.3, ha='center', color='#333')
ax = axs[1]; ax.set_xlim(0, 1.2); ax.set_ylim(0, 1); ax.axis('off'); ax.set_title('(b) Level II, Hammerstein realization', fontsize=8)
ax.text(.02, .6, '$x[n]$', fontsize=8, ha='right', va='center'); arr(ax, (.04, .6), (.14, .6))
box(ax, (.14, .48), .38, .24, 'static\nnonlinearity $F$', fc='#d9d9d9'); arr(ax, (.52, .6), (.62, .6)); box(ax, (.62, .48), .38, .24, 'linear dynamics\n$H(z)$', fc='#c6dbef'); arr(ax, (1.0, .6), (1.1, .6)); ax.text(1.12, .6, '$\\hat y$', fontsize=8, va='center')
ax.text(.6, .22, '$\\hat y[n]=\\sum_m h_m\\,F(x[n-m])$\nstatic curve identifiable;\nsame lag support as (a)', ha='center', va='center', fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_hier.pdf'); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 1.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis('off')
ax.text(.05, 1.35, '$x_{\\rm TX}[n]$\n(from baseband/\nTX model)', ha='right', va='center', fontsize=7.5); arr(ax, (.1, 1.35), (1.4, 1.35))
box(ax, (1.4, .85), 2.2, 1.0, 'delay $z^{-3}$\n(fixed 3-sample latency)', fc='#f2f2f2'); arr(ax, (3.6, 1.35), (4.1, 1.35))
box(ax, (4.1, .85), 2.6, 1.0, 'PA behavioral model\n$\\mathrm{P}_{\\Theta(o)}[\\cdot]$', fc='#fcbba1'); arr(ax, (6.7, 1.35), (8.2, 1.35)); ax.text(8.25, 1.35, '$x_{\\rm channel}[n]$\n(to channel/RX)', ha='left', va='center', fontsize=7.5)
box(ax, (4.1, 2.0), 2.6, .5, 'operating condition $o=(f_c,R_s,P_{\\rm in},\\mathrm{DUT})$', fc='#fff7bc', fs=6.8); arr(ax, (5.4, 2.0), (5.4, 1.85))
box(ax, (4.1, 0.05), 2.6, .5, 'validated domain / structure from map', fc='#e5f5e0', fs=6.8); arr(ax, (5.4, .55), (5.4, .85))
fig.tight_layout(); fig.savefig(f'{OUT}/fig_interface.pdf'); plt.close(fig)
print('all done')
