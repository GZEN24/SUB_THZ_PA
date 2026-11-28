import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, json, time

import numpy as np, scipy.signal as sg
from common import load, periods
from dcommon import loadD

W = list(range(-3, 9))          # common lag support for every model
ORD = (1, 3, 5, 7)              # odd polynomial orders (same as before)
XORD = (3, 5, 7)
GL = (-2, -1, 1, 2)             # envelope lead/lag offsets for cross terms
EDGE = 60


def lag(x, m, circ):
    return np.roll(x, m)        # lag(x,m)[n]=x[n-m]; edges dropped by caller when not circular


def build(x, circ):
    """Return dict of column groups; all share lag support W."""
    L = {m: lag(x, m, circ) for m in W}
    g0 = [x * np.abs(x) ** (k - 1) for k in ORD]
    g1 = [L[m] for m in W if m != 0]
    g2 = [L[m] * np.abs(L[m]) ** (k - 1) for k in XORD for m in W if m != 0]
    g3 = []
    for k in XORD:
        for l in GL:
            for m in W:
                if (m + l) in L:
                    g3.append(L[m] * np.abs(L[m + l]) ** (k - 1))
    T = np.stack([np.stack([L[m] * np.abs(L[m]) ** (k - 1) for k in ORD], 1) for m in W], 1)  # N x |W| x |ORD|
    f = lambda g: np.array(g).T
    return dict(g0=f(g0), g1=f(g1), g2=f(g2), g3=f(g3), T=T)


def ridge(A, y, lam_rel):
    s = np.sqrt(np.mean(np.abs(A) ** 2, axis=0))
    As = A / s
    G = As.conj().T @ As
    lam = lam_rel * np.trace(G).real / G.shape[0]
    th = np.linalg.solve(G + lam * np.eye(G.shape[0]), As.conj().T @ y)
    return th / s


def hammer(T, y, it=40):
    nm, no = T.shape[1], T.shape[2]
    i0 = W.index(0)
    c = np.zeros(no, complex); c[0] = 1
    h = np.zeros(nm, complex); h[i0] = 1
    c = ridge(T[:, i0, :], y, 1e-9)       # static init (h=delta0)
    for _ in range(it):
        Z = np.einsum('nmk,k->nm', T, c)
        h = ridge(Z, y, 1e-12); h = h / h[i0]
        U = np.einsum('nmk,m->nk', T, h)
        c = ridge(U, y, 1e-12)
    return h, c


def predict_models(Bd, tr, te, y):
    """Fit all nested models on rows tr, predict rows te. Return dict name -> (yhat_te, train_mse)."""
    out = {}
    g0, g1, g2, g3, T = Bd['g0'], Bd['g1'], Bd['g2'], Bd['g3'], Bd['T']
    sets = {
        'M0': np.hstack([g0]),
        'M1a': np.hstack([g0, g1]),
        'M2': np.hstack([g0, g1, g2, g3]),
    }
    for nm, A in sets.items():
        th = ridge(A[tr], y[tr], 1e-9)
        out[nm] = (A[te] @ th, np.mean(np.abs(y[tr] - A[tr] @ th) ** 2))
    th = ridge(sets['M2'][tr], y[tr], 1e-6)
    out['M2r'] = (sets['M2'][te] @ th, np.mean(np.abs(y[tr] - sets['M2'][tr] @ th) ** 2))
    h, c = hammer(T[tr], y[tr])
    Hp = lambda idx: np.einsum('nmk,m,k->n', T[idx], h, c)
    out['M1H'] = (Hp(te), np.mean(np.abs(y[tr] - Hp(tr)) ** 2))
    return out


def bands(x, fs):
    f, P = sg.welch(x, fs, nperseg=min(1024, len(x) // 4), detrend=False, return_onesided=False)
    o = np.argsort(f); f, P = f[o], P[o]
    af = np.abs(f); idx = np.argsort(af); cs = np.cumsum(P[idx]); cs /= cs[-1]
    fo = af[idx][np.searchsorted(cs, 0.99)]
    return 2 * fo          # occupied bandwidth B99


def bandpow(z, fs, lo, hi, nper):
    f, P = sg.welch(z, fs, nperseg=nper, detrend=False, return_onesided=False)
    m = (np.abs(f) >= lo) & (np.abs(f) <= hi)
    return np.sum(P[m]) * (f[1] - f[0])


def adj_err(y, yh, fs, B99):
    nper = min(256, len(y) // 4)
    lo, hi = B99 / 2, 1.5 * B99
    pm, pp = bandpow(y, fs, lo, hi, nper), bandpow(yh, fs, lo, hi, nper)
    pin = bandpow(y, fs, 0, B99 / 2, nper)
    return 10 * np.log10(pp / pm), 10 * np.log10(pm / pin)       # model-meas (dB), measured adj power (dBc)


def noise_flag(y, fs, B99):
    nper = 256
    f, P = sg.welch(y, fs, nperseg=nper, detrend=False, return_onesided=False)
    nyq = fs / 2
    m = np.abs(f) > 0.85 * nyq
    fl = np.median(P[m]) if m.any() else np.nan
    lo, hi = B99 / 2, 1.5 * B99
    ma = (np.abs(f) >= lo) & (np.abs(f) <= hi)
    return 10 * np.log10(np.mean(P[ma]) / fl) if m.any() else np.nan


def run_record(x, y, fs, folds, circ, tag):
    Bd = build(x, circ)
    B99 = bands(x, fs)
    res = {k: dict(nmse=[], adj=[], tr=[], bnm=[]) for k in ['M0', 'M1a', 'M1H', 'M2', 'M2r']}
    meas_adj = []
    for te, tr in folds:
        o = predict_models(Bd, tr, te, y)
        for k, (yh, trm) in o.items():
            res[k]['nmse'].append(10 * np.log10(np.sum(np.abs(y[te] - yh) ** 2) / np.sum(np.abs(y[te]) ** 2)))
            e, mdb = adj_err(y[te], yh, fs, B99)
            res[k]['adj'].append(e)
            nper_ = min(256, len(y[te]) // 4); lo_, hi_ = B99 / 2, 1.5 * B99
            res[k]['bnm'].append(10 * np.log10(bandpow(y[te] - yh, fs, lo_, hi_, nper_) / bandpow(y[te], fs, lo_, hi_, nper_)))
            res[k]['tr'].append(10 * np.log10(trm / np.mean(np.abs(y[tr]) ** 2)))
        meas_adj.append(mdb)
    return dict(tag=tag, B99=B99, fs=fs, meas_adj_dBc=float(np.mean(meas_adj)),
                noise_margin_dB=float(noise_flag(y, fs, B99)),
                **{k: {kk: [float(v) for v in vv] for kk, vv in d.items()} for k, d in res.items()})


def folds_period(P):
    h = P // 2
    a, b = np.arange(0, h), np.arange(h, P)
    return [(a, b), (b, a)]


def folds_block(N, nb=10, marg=40):
    edges = np.linspace(EDGE, N - EDGE, nb + 1).astype(int); out = []
    for b in range(nb):
        te = np.arange(edges[b], edges[b + 1])
        tr = np.r_[np.arange(EDGE, max(EDGE, edges[b] - marg)), np.arange(min(N - EDGE, edges[b + 1] + marg), N - EDGE)]
        out.append((te, tr))
    return out


NAMES = {
    'A': ['WfrmA1_D-Band_GaN_CrossLink_QPSK_7GBd_aligned.mat', 'WfrmA2_D-Band_GaN_CrossLink_16QAM_7GBd_aligned.mat', 'WfrmA3_D-Band_GaN_CrossLink_64QAM_7GBd_aligned.mat'],
    'B': ['WfrmB1_D-Band_GaN_CrossLink_QPSK_1GBd_aligned.mat', 'WfrmB2_D-Band_GaN_CrossLink_16QAM_1GBd_aligned.mat', 'WfrmB3_D-Band_GaN_CrossLink_64QAM_1GBd_aligned.mat'],
    'C': ['WfrmC1_H-Band_InGaAs_CrossLink_QPSK_1GBd_aligned.mat', 'WfrmC2_H-Band_InGaAs_CrossLink_16QAM_1GBd_aligned.mat', 'WfrmC3_H-Band_InGaAs_CrossLink_64QAM_1GBd_aligned.mat'],
}

if __name__ == '__main__':
    which = sys.argv[1]
    out = {}
    t0 = time.time()
    if which in 'ABC':
        for r, nm in enumerate(NAMES[which], 1):
            X, Y, Ts, fc = load(nm)
            xs, ys = periods(X, Y)
            fs = 1 / Ts
            recs = []
            for inst in (5, 20, 35):
                recs.append(run_record(xs[inst], ys[inst], fs, folds_period(3000), True, f'{which}{r}_p{inst}'))
            out[f'{which}{r}'] = recs
            print(which, r, 'done', round(time.time() - t0), 's', flush=True)
    else:
        for r in (1, 2, 3):
            X, Y, Ts = loadD(r)
            fs = 1 / Ts
            out[f'D{r}'] = [run_record(X, Y, fs, folds_block(len(X)), False, f'D{r}')]
            print('D', r, 'done', round(time.time() - t0), 's', flush=True)
    json.dump(out, open(os.path.join(str(RESULTS), f'res2_{which}.json'), 'w'))
