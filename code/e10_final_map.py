"""e10: final nested M0->M1->M2 structural-sufficiency evidence on A/B/C/D (frozen nested3 protocol, no new model family).
 - Held-out predictions come from the SAME fold fits as the tier map (res2 protocol): A-C 2-fold halves x instances (5,20,35), circular; D 10 folds, margin 40.
 - EVM / ACPR are computed on the stitched held-out predictions WITHOUT any refit (equalizer fitted on measured y only, applied identically).
 - Per-fold values -> paired tier gains + fold SD -> predeclared relevance rule (>1.5 dB and > fold SD) -> condition->min-sufficient-tier map.
Output: results/res7_final_map.json
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, os, json, numpy as np
import nested3 as n
from common import load, periods
from dcommon import loadD
n.W = list(range(-3, 9))
norm = lambda x, y: (x / np.sqrt(np.mean(abs(x) ** 2)) * 0.5, y / np.sqrt(np.mean(abs(y) ** 2)) * 0.5)
TIERS = ['M0', 'M1a', 'M1H', 'M2']; EQ = list(range(-6, 7)); TRIM = 6
lagm = lambda z: np.array([np.roll(z, m) for m in EQ]).T
Q = {'A': ('D-Band_GaN', '7GBd'), 'B': ('D-Band_GaN', '1GBd'), 'C': ('H-Band_InGaAs', '1GBd')}


def record_metrics(x, y, fs, folds, circ):
    Bd = n.build(x, circ); N = len(y)
    pred = {t: np.zeros(N, complex) for t in TIERS}; valid = np.zeros(N, bool)
    for te, tr in folds:
        o = n.predict_models(Bd, tr, te, y); valid[te] = True
        for t in TIERS: pred[t][te] = o[t][0]
    B99 = n.bands(x, fs); nper = min(256, N // 4)
    th = n.ridge(lagm(y)[valid], x[valid], 1e-9)            # equalizer from MEASURED y only
    Z = {k: lagm(v) @ th for k, v in dict(meas=y, **pred).items()}
    rows = {t: dict(nmse=[], band=[], adjerr=[], evm_err=[], acpr_err=[]) for t in TIERS}
    for te, _ in folds:
        s = te[TRIM:-TRIM]
        ev = lambda z: 10 * np.log10(np.sum(abs(x[s] - z[s]) ** 2) / np.sum(abs(x[s]) ** 2))
        ac = lambda z: 10 * np.log10(n.bandpow(z[s], fs, B99 / 2, 1.5 * B99, nper) / n.bandpow(z[s], fs, 0, B99 / 2, nper))
        em, am = ev(Z['meas']), ac(Z['meas'])
        for t in TIERS:
            r = rows[t]
            r['nmse'].append(10 * np.log10(np.sum(abs(y[te] - pred[t][te]) ** 2) / np.sum(abs(y[te]) ** 2)))
            r['adjerr'].append(abs(n.adj_err(y[te], pred[t][te], fs, B99)[0]))
            r['evm_err'].append(abs(ev(Z[t]) - em)); r['acpr_err'].append(abs(ac(Z[t]) - am))
            # band-restricted NMSE (post hoc), same definition as the tier map
            import scipy.signal as sg
            f, P = sg.welch(y[te] - pred[t][te], fs, nperseg=min(256, len(te) // 4), detrend=False, return_onesided=False)
            f2, P2 = sg.welch(y[te], fs, nperseg=min(256, len(te) // 4), detrend=False, return_onesided=False)
            m = (abs(f) >= B99 / 2) & (abs(f) <= 1.5 * B99)
            r['band'].append(10 * np.log10(P[m].sum() / P2[m].sum()))
    return rows, dict(meas_evm=float(em), meas_acpr=float(am))


out = {}
for c in 'ABC':
    agg = {t: {k: [] for k in ('nmse', 'band', 'adjerr', 'evm_err', 'acpr_err')} for t in TIERS}
    for i, q in zip((1, 2, 3), ('QPSK', '16QAM', '64QAM')):
        X, Y, Ts, fc = load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{q}_{Q[c][1]}_aligned.mat'); xs, ys = periods(X, Y)
        for inst in (5, 20, 35):
            x, y = norm(xs[inst], ys[inst]); rows, _ = record_metrics(x, y, 1 / Ts, n.folds_period(3000), True)
            for t in TIERS:
                for k in agg[t]: agg[t][k] += rows[t][k]
    out[c] = agg; print(c, 'done', flush=True)
agg = {t: {k: [] for k in ('nmse', 'band', 'adjerr', 'evm_err', 'acpr_err')} for t in TIERS}
for i in (1, 2, 3):
    X, Y, Ts = loadD(i); x, y = norm(X, Y); rows, _ = record_metrics(x, y, 1 / Ts, n.folds_block(len(x), 10, 40), False)
    for t in TIERS:
        for k in agg[t]: agg[t][k] += rows[t][k]
out['D'] = agg; print('D done', flush=True)
json.dump(out, open(os.path.join(str(RESULTS), 'res7_final_map.json'), 'w'))

# ---- paired gains + relevance rule + map
METRICS = [('nmse', 'NMSE (predeclared)'), ('band', 'adj-band NMSE (post hoc)'), ('adjerr', 'adj-band power err'), ('evm_err', 'EVM err'), ('acpr_err', 'ACPR err')]
res = {}
for c in 'ABCD':
    a = {t: {k: np.array(v) for k, v in out[c][t].items()} for t in TIERS}
    m1 = min(('M1a', 'M1H'), key=lambda t: a[t]['nmse'].mean())
    res[c] = dict(M1star=m1, metrics={})
    for k, lab in METRICS:
        d01 = a['M0'][k] - a[m1][k]; d12 = a[m1][k] - a['M2'][k]
        rel = lambda d: bool(d.mean() > 1.5 and d.mean() > d.std(ddof=1))
        res[c]['metrics'][k] = dict(d01=[float(d01.mean()), float(d01.std(ddof=1))], d12=[float(d12.mean()), float(d12.std(ddof=1))], rel01=rel(d01), rel12=rel(d12),
                                    mean={t: float(a[t][k].mean()) for t in TIERS})
    def tier(keys):
        if any(res[c]['metrics'][k]['rel12'] for k in keys): return 'M2'
        if any(res[c]['metrics'][k]['rel01'] for k in keys): return 'M1 (' + m1 + ')'
        return 'M0'
    res[c]['min_tier_predeclared_NMSE'] = tier(['nmse'])
    res[c]['min_tier_all_metrics'] = tier([k for k, _ in METRICS])
json.dump(res, open(os.path.join(str(RESULTS), 'res7_map.json'), 'w'), indent=1)
for c in 'ABCD':
    r = res[c]; print(f"\n{c}: M1*={r['M1star']}  min tier (NMSE only) = {r['min_tier_predeclared_NMSE']} | (all metrics) = {r['min_tier_all_metrics']}")
    for k, lab in METRICS:
        m = r['metrics'][k]; print(f"   {lab:26s} d01 {m['d01'][0]:+.2f}±{m['d01'][1]:.2f} {'REL' if m['rel01'] else '   '} | d12 {m['d12'][0]:+.2f}±{m['d12'][1]:.2f} {'REL' if m['rel12'] else '   '} | means " + ' '.join(f"{t}:{m['mean'][t]:.2f}" for t in TIERS))
