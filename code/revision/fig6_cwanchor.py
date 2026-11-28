"""make_figs.py - regenerates every figure and LaTeX table of Paper 1 from the result JSONs.
Run:  python make_figs.py <dir_with_JSONs> <out_dir>
JSONs read: res2_{A,B,C,D}.json, res3_{BR,OD,CH}.json, e3.json, res4_{C,D1,D2,D3}.json, res5_e7_baselines.json
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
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


# Round-2 revision (R1.2, R2.1): Fig. 6 relabelled. Values unchanged; only labels and axis text.
R4 = {}
for f in ('res4_C.json', 'res4_D1.json', 'res4_D2.json', 'res4_D3.json'): R4.update(J(f))
recs = ['C1', 'C2', 'C3', 'D1', 'D2', 'D3']
fig, ax = plt.subplots(figsize=(3.4, 2.6)); x = np.arange(6); w4 = .2
series = [('CW shape\n(gain fitted on full record)', [R4[r]['cw_shape']['+1']['shape_only'] for r in recs], '#CC79A7'),
          ('static nonlinear\n(waveform-fit, held out)', [R4[r]['own']['M0'] for r in recs], COL['M0']),
          ('CW additive\n(held out)', [R4[r]['cw_shape']['+1']['shape_fir'] for r in recs], '#E69F00'),
          ('static + lin. dyn.\n(waveform-fit, held out)', [R4[r]['own']['M1a'] for r in recs], COL['M1a'])]
for i, (l, v, c) in enumerate(series): ax.bar(x + (i - 1.5) * w4, v, w4, label=l, color=c, hatch=['..', HATCH['M0'], '++', HATCH['M1a']][i], edgecolor='black', linewidth=.25)
for l, v, c in series: print(l.replace('\n', ' '), ['%.2f' % t for t in v])
ax.set_xticks(x); ax.set_xticklabels(recs); ax.set_ylabel('NMSE (dB)')
legend_below(fig, ax, ncol=2, bottom=.40, fontsize=7)
fig.savefig(os.path.join(OUT, 'fig_cwanchor.pdf')); fig.savefig(os.path.join(OUT, 'fig_cwanchor_preview.png'), dpi=200); plt.close(fig)
