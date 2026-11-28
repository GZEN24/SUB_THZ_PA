"""e8.py - Paper-1 experiment batch (frozen protocol; nested3 = M0/M1a/M1H/M2).
usage: python e8.py C | D1 | D2 | D3     (one heavy job at a time)
Per record, held-out (cross-validated) results for:
  own tiers M0, M1a, M1H(Hammerstein), M2
  CW-anchored cascade (CW static curve fixed -> 12-tap FIR), AM/PM sign +1 and -1,
     curve variants: single-frequency, bandwidth-averaged, +/- drive-scale nuisance (1 scalar, dB, fitted on train rows)
  CW shape-only (1 complex gain) and CW-shape+11-tap FIR (as e5)
  chain proxy: ideal-linear-equalized EVM (equalizer fitted on measured y->x, applied identically to y and model output)
               and ACPR (adjacent [B99/2,1.5*B99] over in-band [0,B99/2]) for y and each tier's stitched held-out output
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, json, os, time, numpy as np

exec(open(os.path.join(HERE, 'e5.py')).read().split("def evaluate")[0])   # n, load, periods, loadD, nm, norm, curve, interp_curve, cw_out
OUT = os.path.join(str(RESULTS), '')
DB_GRID = np.arange(-4.0, 4.01, 0.5)
if len(sys.argv) > 1 and sys.argv[1][0] == 'D': DB_GRID = np.arange(-8.0, 4.01, 0.5)   # D power is de-embedded: wider offset range
EQ_LAGS = list(range(-6, 7))


def avg_curve(freqs):
    cs = [interp_curve(f) for f in freqs]
    lo = max(c[0].min() for c in cs); hi = min(c[0].max() for c in cs)
    pg = np.linspace(lo, hi, 200)
    g = np.mean([np.interp(pg, c[0], c[1]) for c in cs], 0)
    p = np.mean([np.interp(pg, c[0], c[2]) for c in cs], 0)
    return pg, g, p


def lagmat(z, lags):
    return np.array([np.roll(z, m) for m in lags]).T


def cascade_fit(x, y, Pin, cv, sgn, folds, nuis):
    """CW static fixed; FIR (n.W taps, Hammerstein-linear) fitted on train rows. nuis: fit drive offset dB on train rows."""
    pred = np.full(len(y), np.nan + 0j); deltas = []
    for te, tr in folds:
        best = None
        for d in (DB_GRID if nuis else [0.0]):
            H = lagmat(cw_out(x, Pin + d, cv, sgn), n.W)
            th = n.ridge(H[tr], y[tr], 1e-9); r = np.sum(abs(y[tr] - H[tr] @ th) ** 2)
            if best is None or r < best[0]: best = (r, d, H, th)
        _, d, H, th = best; pred[te] = H[te] @ th; deltas.append(d)
    return pred, deltas


def stitched(Bd, y, folds):
    out = {k: np.full(len(y), np.nan + 0j) for k in ('M0', 'M1a', 'M1H', 'M2')}
    for te, tr in folds:
        o = n.predict_models(Bd, tr, te, y)
        for k in out: out[k][te] = o[k][0]
    return out


def fold_nm(y, yh, folds):
    return float(np.mean([nm(y[te], yh[te]) for te, _ in folds]))


def chain_proxy(x, y, preds, fs, valid):
    valid = valid.copy()
    for m in range(-max(map(abs, EQ_LAGS)), max(map(abs, EQ_LAGS)) + 1): valid &= np.roll(valid, m)   # erode by equalizer span
    preds = {k: np.nan_to_num(z) for k, z in preds.items()}
    E = lagmat(y, EQ_LAGS)
    th = n.ridge(E[valid], x[valid], 1e-9)
    ev = lambda z: float(10 * np.log10(np.sum(abs(x[valid] - lagmat(z, EQ_LAGS)[valid] @ th) ** 2) / np.sum(abs(x[valid]) ** 2)))
    B99 = n.bands(x, fs); nper = min(256, len(y) // 4)
    acpr = lambda z: float(10 * np.log10(n.bandpow(z[valid], fs, B99 / 2, 1.5 * B99, nper) / n.bandpow(z[valid], fs, 0, B99 / 2, nper)))
    res = {'meas': dict(evm_dB=ev(y), acpr_dBc=acpr(y)), 'B99': float(B99), 'noise_margin_dB': float(n.noise_flag(y[valid], fs, B99))}
    for k, z in preds.items(): res[k] = dict(evm_dB=ev(z), acpr_dBc=acpr(z))
    return res


def run(tag, x, y, fs, Pin, fcw, circ, folds, variants):
    valid = np.zeros(len(y), bool)
    for te, _ in folds: valid[te] = True
    Bd = n.build(x, circ)
    own = stitched(Bd, y, folds)
    preds = dict(own)
    R = {'tag': tag, 'fs': fs, 'Pin_dBm': Pin, 'own': {k: fold_nm(y, v, folds) for k, v in own.items()}}
    # CW shape-only / shape+FIR (as e5) for both AM/PM signs
    cv0 = interp_curve(fcw); R['cw_shape'] = {}
    G = lagmat(x, [m for m in n.W if m != 0])
    for sgn in (+1, -1):
        yc = cw_out(x, Pin, cv0, sgn); a = np.vdot(yc, y) / np.vdot(yc, yc)
        A = np.hstack([yc[:, None], G]); pr = np.full(len(y), np.nan + 0j)
        for te, tr in folds:
            th = n.ridge(A[tr], y[tr], 1e-9); pr[te] = A[te] @ th
        R['cw_shape'][f'{sgn:+d}'] = dict(shape_only=float(nm(y[valid], a * yc[valid])), shape_fir=fold_nm(y, pr, folds),
                                           Pout_dBm=float(10 * np.log10(np.mean(abs(yc) ** 2))))
    R['cascade'] = {}
    for vname, fl in variants.items():
        cv = interp_curve(fl[0]) if len(fl) == 1 else avg_curve(fl)
        for sgn in (+1, -1):
            for nuis in (False, True):
                pr, dl = cascade_fit(x, y, Pin, cv, sgn, folds, nuis)
                key = f'{vname}|sgn{sgn:+d}|{"nuis" if nuis else "fixed"}'
                R['cascade'][key] = dict(nmse=fold_nm(y, pr, folds), deltas_dB=[float(d) for d in dl])
                preds[f'CW[{key}]'] = pr
    # best (lowest NMSE) sign-+1 cascade for chain proxy, plus the plain single-frequency fixed one
    k1 = 'single|sgn+1|fixed'
    kb = min((k for k in R['cascade'] if '|sgn+1|' in k), key=lambda k: R['cascade'][k]['nmse'])
    R['cascade_best_sgn+1'] = kb
    keep = {k: preds[k] for k in ('M0', 'M1a', 'M1H', 'M2')}
    keep['CW_single'] = preds[f'CW[{k1}]']; keep['CW_best'] = preds[f'CW[{kb}]']
    R['chain'] = chain_proxy(x, y, keep, fs, valid)
    return R


if __name__ == '__main__':
    which = sys.argv[1]; t0 = time.time(); out = {}
    if which == 'C':
        names = [f'WfrmC{i}_H-Band_InGaAs_CrossLink_{q}_1GBd_aligned.mat' for i,q in zip((1,2,3),('QPSK','16QAM','64QAM'))]; pins = (-12.9, -13.2, -13.5)
        variants = {'single': [280], 'bw1GHz': [279, 280, 281], 'bw5GHz': [275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285]}
        for i in (1, 2, 3):
            X, Y, Ts, fc = load(names[i - 1]); xs, ys = periods(X, Y)
            x, y = norm(xs[20], ys[20])
            out[f'C{i}'] = run(f'C{i}', x, y, 1 / Ts, pins[i - 1], 280, True, n.folds_period(3000), variants)
            print(f'C{i} done {time.time()-t0:.0f}s', flush=True)
    else:
        i = int(which[1]); pins = {1: -16.5, 2: -16.5, 3: -20.5}
        X, Y, Ts = loadD(i); x, y = norm(X, Y)
        out[which] = run(which, x, y, 1 / Ts, pins[i], 309, False, n.folds_block(len(x), 5, 64), {'single': [309]})
        print(f'{which} done {time.time()-t0:.0f}s', flush=True)
    json.dump(out, open(OUT + f'res4_{which}.json', 'w'), indent=1)
    print(json.dumps({k: {'own': v['own'], 'cascade': {kk: round(vv['nmse'], 2) for kk, vv in v['cascade'].items()}, 'chain': v['chain']} for k, v in out.items()}, indent=1))
