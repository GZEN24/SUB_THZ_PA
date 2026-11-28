"""make_figs.py - regenerates every figure and LaTeX table of Paper 1 from the result JSONs.
Run:  python make_figs.py <dir_with_JSONs> <out_dir>
JSONs read: res2_{A,B,C,D}.json, res3_{BR,OD,CH}.json, e3.json, res4_{C,D1,D2,D3}.json, res5_e7_baselines.json
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, json, os, glob, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
SRC = sys.argv[1] if len(sys.argv) > 1 else str(REF)
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(str(RESULTS), 'figs')
os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(SRC, f)))
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.grid': True, 'grid.alpha': .3, 'figure.dpi': 150,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': .02})
COL = {'M0': '#777777', 'M1a': '#0072B2', 'M1H': '#009E73', 'M2': '#D55E00',
       'CW_single': '#CC79A7', 'CW_best': '#E69F00'}
HATCH = {'M0': '', 'M1a': '///', 'M1H': '\\\\\\', 'M2': 'xx', 'CW_single': '..', 'CW_best': '++'}
STYLE = {'M0': ('-', 'o'), 'M1a': ('--', 's'), 'M1H': ('-.', '^'), 'M2': (':', 'D')}
TIERS = ['M0', 'M1a', 'M1H', 'M2']   # internal keys (result JSONs); public names below
NAME = {'M0': 'Static nonlinear', 'M1a': 'Static + linear dyn.', 'M1H': 'Hammerstein', 'M2': 'Nonlinear memory'}


def legend_below(fig, axes, ncol=4, bottom=.27, fontsize=8):
    axes = np.atleast_1d(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.subplots_adjust(bottom=bottom)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .015),
               ncol=ncol, frameon=False, fontsize=fontsize, columnspacing=1.1,
               handlelength=1.6, borderaxespad=0)

R2 = {}
for f in glob.glob(os.path.join(SRC, 'res2_?.json')): R2.update(json.load(open(f)))
R3 = {}
for f in glob.glob(os.path.join(SRC, 'res3_*.json')): R3.update(json.load(open(f)))


def pool(recs, k, q):                       # recs: list of records (instances); mean over folds/instances
    return float(np.mean(np.concatenate([r[k][q] for r in recs])))


def cond(cs, key='nmse'):                   # condition-level (mean over its modulations)
    out = {}
    for t in TIERS:
        out[t] = float(np.mean([pool(R2[c], t, key) for c in cs]))
    return out


GROUPS = [('A 134 GHz\n7 GBd', ['A1', 'A2', 'A3']), ('B 134 GHz\n1 GBd', ['B1', 'B2', 'B3']),
          ('C 280 GHz\n1 GBd', ['C1', 'C2', 'C3']), ('D 309 GHz\n1.6 GBd', ['D1', 'D2', 'D3'])]
TAB = {}
for g, cs in GROUPS: TAB[g.replace('\n', ' ')] = cond(cs)
for k, lab in (('BR_100SC', 'Brno 100SC'), ('BR_200SC', 'Brno 200SC'), ('BR_320SC', 'Brno 320SC'),
               ('OD_APA_200MHz', 'OpenDPD APA'), ('OD_APA_200MHz_b', 'OpenDPD APA-b')):
    TAB[lab] = {t: pool(R3[k], t, 'nmse') for t in TIERS}
json.dump(TAB, open(os.path.join(OUT, 'table_nested.json'), 'w'), indent=1)

# NOTE: 'wf' = waveform-fit; 'LD' = linear dynamics; 'NL mem.' = nonlinear memory.
# ---- F1 nested NMSE per condition
fig, ax = plt.subplots(figsize=(7.2, 2.7))
labs = list(TAB); x = np.arange(len(labs)); w = .2
for i, t in enumerate(TIERS):
    ax.bar(x + (i - 1.5) * w, [TAB[l][t] for l in labs], w, label=NAME[t], color=COL[t], hatch=HATCH[t], edgecolor='black', linewidth=.25)
ax.set_xticks(x); ax.set_xticklabels(['A\n134 GHz\n7 GBd','B\n134 GHz\n1 GBd','C\n280 GHz\n1 GBd','D\n309 GHz\n1.6 GBd','Brno\n100SC','Brno\n200SC','Brno\n320SC','OpenDPD\nAPA','OpenDPD\nAPA-b'], fontsize=8)
ax.set_ylabel('held-out NMSE (dB)')
ax.axvline(3.5, color='k', lw=.6, ls=':'); ax.text(1.5, ax.get_ylim()[1] * .85, 'sub-THz (this work)', ha='center', fontsize=8)
ax.text(6, ax.get_ylim()[1] * .85, 'cross-class context', ha='center', fontsize=8)
legend_below(fig, ax, bottom=.37)
fig.savefig(os.path.join(OUT, 'fig_nested.pdf')); plt.close(fig)

# ---- F2 adjacent-band error (|model-meas|, dB) sub-THz
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ab = {}
for g, cs in GROUPS:
    ab[g] = {t: float(np.mean([np.mean(np.abs(np.concatenate([r[t]['adj'] for r in R2[c]]))) for c in cs])) for t in TIERS}
x = np.arange(4)
for i, t in enumerate(TIERS):
    ax.bar(x + (i - 1.5) * w, [ab[g][t] for g, _ in GROUPS], w, label=NAME[t].replace(' + ', ' +\n'), color=COL[t], hatch=HATCH[t], edgecolor='black', linewidth=.25)
ax.set_xticks(x); ax.set_xticklabels([g.split('\n')[0].split(' ')[0] for g, _ in GROUPS])
ax.set_ylabel('adjacent-band power\nerror |E| (dB)')
legend_below(fig, ax, ncol=2, bottom=.34, fontsize=7)
fig.savefig(os.path.join(OUT, 'fig_adjband.pdf')); plt.close(fig)
json.dump(ab, open(os.path.join(OUT, 'table_adjband.json'), 'w'), indent=1)

# ---- F3 learning curves
E3 = J('e3.json'); fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=False)
for ax, (k, ttl) in zip(axs, (('D1', 'D1 (309 GHz)'), ('APA', 'OpenDPD APA'), ('BR320', 'Brno 320SC'))):
    ns = sorted(E3[k], key=int)
    for t in TIERS: ax.plot([int(v) for v in ns], [E3[k][v][t] for v in ns], ls=STYLE[t][0], marker=STYLE[t][1], ms=3, color=COL[t], label=NAME[t])
    ax.set_xscale('log'); ax.set_title(ttl, fontsize=8); ax.set_xlabel('training samples')
    lo = min(E3[k][ns[-1]][t] for t in TIERS); ax.set_ylim(lo - 1, lo + 14)
axs[0].set_ylabel('held-out NMSE (dB)')
legend_below(fig, axs, bottom=.32)
fig.savefig(os.path.join(OUT, 'fig_learning.pdf')); plt.close(fig)

# ---- F4 CW-anchored vs waveform-trained static tiers; F5 baselines
R4 = {}
for f in ('res4_C.json', 'res4_D1.json', 'res4_D2.json', 'res4_D3.json'): R4.update(J(f))
recs = ['C1', 'C2', 'C3', 'D1', 'D2', 'D3']
fig, ax = plt.subplots(figsize=(3.4, 2.5)); x = np.arange(6); w4 = .2
series = [('CW shape (1 gain)', [R4[r]['cw_shape']['+1']['shape_only'] for r in recs], '#CC79A7'),
          ('static nonlinear\n(waveform-fit)', [R4[r]['own']['M0'] for r in recs], COL['M0']),
          ('CW shape + FIR', [R4[r]['cw_shape']['+1']['shape_fir'] for r in recs], '#E69F00'),
          ('static + lin. dyn.\n(waveform-fit)', [R4[r]['own']['M1a'] for r in recs], COL['M1a'])]
for i, (l, v, c) in enumerate(series): ax.bar(x + (i - 1.5) * w4, v, w4, label=l, color=c, hatch=['..', HATCH['M0'], '++', HATCH['M1a']][i], edgecolor='black', linewidth=.25)
ax.set_xticks(x); ax.set_xticklabels(recs); ax.set_ylabel('held-out NMSE (dB)')
legend_below(fig, ax, ncol=2, bottom=.36, fontsize=7)
fig.savefig(os.path.join(OUT, 'fig_cwanchor.pdf')); plt.close(fig)

B7 = J('res5_e7_baselines.json'); fig, ax = plt.subplots(figsize=(3.4, 2.6)); rr = list(B7); x = np.arange(len(rr))
names = ['Rapp', 'Saleh', 'Ghorbani', 'poly', 'CW-interp']; cc = ['#E69F00', '#D55E00', '#009E73', '#56B4E9', '#CC79A7']; mk = ['o', 's', '^', 'D', 'v']
for i, k in enumerate(names): ax.plot(x + (i - 2) * .08, [B7[r][k]['plus_fir'] for r in rr], mk[i], ms=4, color=cc[i], markerfacecolor='white' if i%2 else cc[i], markeredgewidth=.8, label=k, ls='none')
ax.plot(x, [B7[r]['own_M1a'] for r in rr], '_', color=COL['M1a'], ms=22, mew=1.5, label='static + lin. dyn.\n(waveform-fit)')
ax.set_xticks(x); ax.set_xticklabels(rr); ax.set_xlim(-.5, len(rr) - .5); ax.set_ylabel('held-out NMSE,\nCW static + FIR (dB)')
legend_below(fig, ax, ncol=2, bottom=.4, fontsize=7)
fig.savefig(os.path.join(OUT, 'fig_baselines.pdf')); plt.close(fig)

# ---- F6 cascade gap closure
fig, ax = plt.subplots(figsize=(3.4, 2.5)); x = np.arange(6)
cs_ = [('CW fixed', lambda r: R4[r]['cascade']['single|sgn+1|fixed']['nmse'], '#aec7e8'),
       ('+ drive offset', lambda r: R4[r]['cascade']['single|sgn+1|nuis']['nmse'], '#1f77b4'),
       ('+ 5-GHz avg + offset', lambda r: R4[r]['cascade'].get('bw5GHz|sgn+1|nuis', R4[r]['cascade']['single|sgn+1|nuis'])['nmse'], '#08306b'),
       ('Hammerstein\n(waveform-fit)', lambda r: R4[r]['own']['M1H'], COL['M1H'])]
for i, (l, f, c) in enumerate(cs_): ax.bar(x + (i - 1.5) * w4, [f(r) for r in recs], w4, label=l.replace('+ 5-GHz avg + offset', '+ 5-GHz avg\n+ offset'), color=['#CC79A7','#E69F00','#56B4E9',COL['M1H']][i], hatch=['..','++','oo',HATCH['M1H']][i], edgecolor='black', linewidth=.25)
ax.set_xticks(x); ax.set_xticklabels(recs); ax.set_ylabel('held-out NMSE (dB)'); ax.set_ylim(-36, -10)
legend_below(fig, ax, ncol=2, bottom=.36, fontsize=7)
fig.savefig(os.path.join(OUT, 'fig_cascade.pdf')); plt.close(fig)

# ---- F7 chain proxy (EVM, ACPR error vs measured)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4)); tt = ['M0', 'M1a', 'M1H', 'M2', 'CW_single', 'CW_best']; x = np.arange(6); w7 = .13
for j, (k, ttl) in enumerate((('evm_dB', 'EVM after ideal linear equalizer: model - measured (dB)'), ('acpr_dBc', 'ACPR: model - measured (dB)'))):
    for i, t in enumerate(tt):
        axs[j].bar(x + (i - 2.5) * w7, [R4[r]['chain'][t][k] - R4[r]['chain']['meas'][k] for r in recs], w7, label={'M0': 'Static nonlinear', 'M1a': 'Static + lin. dyn.', 'M1H': 'Hammerstein', 'M2': 'Nonlinear memory', 'CW_single': 'CW cascade', 'CW_best': 'CW cascade (best)'}[t], color=COL[t], hatch=HATCH[t], edgecolor='black', linewidth=.25)
    axs[j].set_xticks(x); axs[j].set_xticklabels(recs); axs[j].set_title(ttl.replace(': ', ':\n'), fontsize=8); axs[j].axhline(0, color='k', lw=.6)
legend_below(fig, axs, ncol=3, bottom=.32)
fig.savefig(os.path.join(OUT, 'fig_chain.pdf')); plt.close(fig)

# ---- LaTeX tables
f2 = lambda v: f'{v:.1f}'
with open(os.path.join(OUT, 'tab_nested.tex'), 'w') as f:
    f.write('\\begin{tabular}{lrrrrrr}\n\\toprule\nRecord & Static & Static+LD & Hamm. & NL mem. & $\\Delta_{\\rm LD}$ & $\\Delta_{\\rm NM}$ \\\\\n\\midrule\n')
    for l, d in TAB.items():
        b1 = min(d['M1a'], d['M1H'])
        f.write(f"{l} & {f2(d['M0'])} & {f2(d['M1a'])} & {f2(d['M1H'])} & {f2(d['M2'])} & {f2(d['M0']-b1)} & {f2(b1-d['M2'])} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')
with open(os.path.join(OUT, 'tab_cw.tex'), 'w') as f:
    f.write('\\begin{tabular}{lrrrrr}\n\\toprule\nRec. & CW shape & Static (wf) & CW+FIR & Static+LD (wf) & $\\Delta$ \\\\\n\\midrule\n')
    for r in recs:
        a = R4[r]['cw_shape']['+1']; o = R4[r]['own']
        f.write(f"{r} & {a['shape_only']:.2f} & {o['M0']:.2f} & {a['shape_fir']:.2f} & {o['M1a']:.2f} & {a['shape_fir']-o['M1a']:+.2f} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')
with open(os.path.join(OUT, 'tab_cascade.tex'), 'w') as f:
    f.write('\\begin{tabular}{lrrrrr}\n\\toprule\nRec. & fixed & $+\\delta$ & 5-GHz avg.$+\\delta$ & Hamm. (wf) & gap \\\\\n\\midrule\n')
    for r in recs:
        c = R4[r]['cascade']; b = c.get('bw5GHz|sgn+1|nuis', c['single|sgn+1|nuis'])['nmse']
        f.write(f"{r} & {c['single|sgn+1|fixed']['nmse']:.2f} & {c['single|sgn+1|nuis']['nmse']:.2f} & {b if 'bw5GHz|sgn+1|nuis' in c else float('nan'):.2f} & {R4[r]['own']['M1H']:.2f} & {min(b, c['single|sgn+1|nuis']['nmse'])-R4[r]['own']['M1H']:+.2f} \\\\\n".replace('nan', '--'))
    f.write('\\bottomrule\n\\end{tabular}\n')
with open(os.path.join(OUT, 'tab_sign.tex'), 'w') as f:
    f.write('\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{shape only} & \\multicolumn{2}{c}{cascade, fixed} \\\\\nRec. & $+1$ & $-1$ & $+1$ & $-1$ \\\\\n\\midrule\n')
    for r in recs:
        s = R4[r]['cw_shape']; c = R4[r]['cascade']
        f.write(f"{r} & {s['+1']['shape_only']:.2f} & {s['-1']['shape_only']:.2f} & {c['single|sgn+1|fixed']['nmse']:.2f} & {c['single|sgn-1|fixed']['nmse']:.2f} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')
with open(os.path.join(OUT, 'tab_chain.tex'), 'w') as f:
    f.write('\\begin{tabular}{lr' + 'r' * 6 + '}\n\\toprule\nRec. & meas. & Static & Static+LD & Hamm. & NL mem. & CW & CW$^\\ast$ \\\\\n\\midrule\n')
    for key, lab in (('evm_dB', 'EVM (dB)'), ('acpr_dBc', 'ACPR (dBc)')):
        f.write(f'\\multicolumn{{8}}{{l}}{{\\emph{{{lab}}}}} \\\\\n')
        for r in recs:
            c = R4[r]['chain']; f.write(f"{r} & {c['meas'][key]:.1f} & " + ' & '.join(f"{c[t][key]:.1f}" for t in tt) + ' \\\\\n')
    f.write('\\bottomrule\n\\end{tabular}\n')
with open(os.path.join(OUT, 'tab_audit.tex'), 'w') as f:
    f.write('\\begin{tabular}{lrrrr}\n\\toprule\nRecord & $f_s$ (GS/s) & $B_{99}$ (GHz) & $B_{99}/f_s$ & adj. margin (dB) \\\\\n\\midrule\n')
    for k in ['A1', 'A2', 'A3', 'B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'D1', 'D2', 'D3']:
        r = R2[k][0]; f.write(f"{k} & {r['fs']/1e9:.0f} & {r['B99']/1e9:.2f} & {r['B99']/r['fs']:.2f} & {r['noise_margin_dB']:.0f} \\\\\n")
    for k, lab in (('BR_100SC', 'Brno 100SC'), ('BR_200SC', 'Brno 200SC'), ('BR_320SC', 'Brno 320SC')):
        r = R3[k][0]; f.write(f"{lab} & -- & -- & {r['B99']/r['fs']:.2f} & {r['noise_margin_dB']:.0f} \\\\\n")
    r = R3['OD_APA_200MHz'][0]; f.write(f"OpenDPD APA & {r['fs']/1e9:.2f} & {r['B99']/1e9:.2f} & {r['B99']/r['fs']:.2f} & {r['noise_margin_dB']:.0f} \\\\\n")
    r = R3['CH_-29.1dBm'][0]; f.write(f"Chalmers & {r['fs']/1e9:.2f} & {r['B99']/1e9:.4f} & {r['B99']/r['fs']:.3f} & {r['noise_margin_dB']:.0f} \\\\\n")
    f.write('\\bottomrule\n\\end{tabular}\n')
print('ok', os.listdir(OUT))
