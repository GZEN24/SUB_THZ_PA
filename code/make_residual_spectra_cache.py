"""make_residual_spectra_cache.py - regenerates results/figure_residual_spectra.npz.
Held-out residual PSDs (Welch) of M0/M1a/M1H/M2 for the 16-QAM record of A, B, C (instance 20) and D (10-fold stitched),
using the frozen estimators in nested3.py. Plot code (make_behavior_figs.py) reads the cache; it does no fitting.
Run: python make_residual_spectra_cache.py [out_dir]   (writes <out_dir>/figure_residual_spectra.npz; needs data, ~minutes)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))

import scipy.signal as sg
import nested3 as n
from common import load, periods
from dcommon import loadD
n.W = list(range(-3, 9))
OUT = sys.argv[1] if len(sys.argv) > 1 else str(RESULTS)
os.makedirs(OUT, exist_ok=True)
norm = lambda x, y: (x / np.sqrt(np.mean(abs(x) ** 2)) * 0.5, y / np.sqrt(np.mean(abs(y) ** 2)) * 0.5)
Q = {'A': ('D-Band_GaN', '7GBd'), 'B': ('D-Band_GaN', '1GBd'), 'C': ('H-Band_InGaAs', '1GBd')}
MOD = {1: 'QPSK', 2: '16QAM', 3: '64QAM'}
NAME = {'M0': 'Static nonlinear', 'M1a': 'Static + linear dynamics', 'M1H': 'Hammerstein', 'M2': 'Nonlinear memory'}
COL = {'M0': '#777777', 'M1a': '#0072B2', 'M1H': '#009E73', 'M2': '#D55E00'}
STYLE = {'M0': '-', 'M1a': '--', 'M1H': '-.', 'M2': ':'}
HATCH = {'M0': '', 'M1a': '///', 'M1H': '\\\\\\', 'M2': 'xx'}
MOD_STYLE = {1: '-', 2: '--', 3: ':'}
W = n.W; i0 = W.index(0)


def get(c, i, inst=20):
    if c in Q:
        X, Y, Ts, fc = load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{MOD[i]}_{Q[c][1]}_aligned.mat'); xs, ys = periods(X, Y)
        x, y = norm(xs[inst], ys[inst]); return x, y, 1 / Ts, True, n.folds_period(3000)
    X, Y, Ts = loadD(i); x, y = norm(X, Y); return x, y, 1 / Ts, False, n.folds_block(len(x), 10, 40)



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

arrays = {}
for c, s in SP.items():
    for key in ('f', 'B99', 'Py'): arrays[f'{c}_{key}'] = s[key]
    for tier, psd_ in s['R'].items(): arrays[f'{c}_{tier}'] = psd_
np.savez(os.path.join(OUT, 'figure_residual_spectra.npz'), **arrays)
print('wrote', os.path.join(OUT, 'figure_residual_spectra.npz'))
