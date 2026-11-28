import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
# Round-2 revision (R2.2): Fig. 5 with the Level-II realization chosen inside the training rows (Appendix F) as the primary result.
# A and C are unchanged (Hammerstein chosen in every fold either way); B and D are replaced by nest_primary_BD.json.
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RES, NEST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.grid': True, 'grid.alpha': .3, 'figure.dpi': 150, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02})
COL = {'M0': '#777777', 'M1a': '#0072B2', 'M1H': '#009E73', 'M2': '#D55E00'}
HATCH = {'M0': '', 'M1a': '///', 'M1H': '\\\\\\', 'M2': 'xx'}
M = json.load(open(f'{RES}/res7_map.json')); NP = json.load(open(NEST))
for c in 'BD':
    M[c]['metrics']['nmse']['d01'] = NP[c]['d01']; M[c]['metrics']['nmse']['d12'] = NP[c]['d12']; M[c]['metrics']['band']['d12'] = NP[c]['band_d12']
order = ['B', 'A', 'C', 'D']
lab = {'A': '134 GHz\n7 GBd', 'B': '134 GHz\n1 GBd', 'C': '280 GHz\n1 GBd', 'D': '309 GHz\n1.6 GBd'}
verdict = {'B': 'Static\nnonlinear', 'A': '+ Linear\ndynamics', 'C': '+ Linear dynamics\n(+ nonlinear memory\nfor adjacent band)', 'D': '+ Nonlinear\nmemory'}
fig, ax = plt.subplots(figsize=(7.2, 2.9)); x = np.arange(4); w = .26
d01 = [M[c]['metrics']['nmse']['d01'] for c in order]; d12 = [M[c]['metrics']['nmse']['d12'] for c in order]; b12 = [M[c]['metrics']['band']['d12'] for c in order]
for c in order: print(c, 'd01 %.3f±%.3f d12 %.3f±%.3f band %.3f±%.3f' % (*M[c]['metrics']['nmse']['d01'], *M[c]['metrics']['nmse']['d12'], *M[c]['metrics']['band']['d12']))
ax.bar(x - w, [d[0] for d in d01], w, yerr=[d[1] for d in d01], color=COL['M1a'], hatch=HATCH['M1a'], edgecolor='black', linewidth=.25, capsize=2, label='linear dynamics\n(full-band NMSE)')
ax.bar(x, [d[0] for d in d12], w, yerr=[d[1] for d in d12], color=COL['M2'], hatch=HATCH['M2'], edgecolor='black', linewidth=.25, capsize=2, label='nonlinear memory\n(full-band NMSE)')
ax.bar(x + w, [d[0] for d in b12], w, yerr=[d[1] for d in b12], color='white', edgecolor=COL['M2'], hatch='///', capsize=2, label='nonlinear memory\n(adjacent-band NMSE, post hoc)')
ax.axhline(1.5, color='k', ls='--', lw=.8); ax.text(-.48, 1.62, '1.5 dB', ha='left', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([lab[c] for c in order]); ax.set_ylabel('held-out gain of\nadded structure (dB)'); ax.set_ylim(-0.3, 8.2)
for xi, c in zip(x, order): ax.text(xi, 7.8, verdict[c], ha='center', va='top', fontsize=8, fontweight='bold')
handles, labels = ax.get_legend_handles_labels()
fig.tight_layout(rect=(0, .32, 1, 1)); fig.subplots_adjust(bottom=.34)
fig.legend(handles, labels, frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(.5, .01), ncol=3)
fig.savefig(f'{OUT}/fig_map.pdf'); fig.savefig(f'{OUT}/fig_map_preview.png', dpi=200); plt.close(fig)
