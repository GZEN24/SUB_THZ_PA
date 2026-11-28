"""Round-2 overrides of three tables written by code/make_figs.py and code/revision/build_tables.py.

 - Table 4 (tab_cw.tex): the column "CW+FIR" is relabelled "CW additive" (reviewer comments R1.2 / R2.1).
 - Table A1 (tab_nested.tex), row D: Delta_LD and Delta_NM use the Level-II realization chosen inside the training rows
   (Appendix F, primary result): values from results/revision/nest_primary_BD.json, rounded to one decimal.
   Rows A-C are unchanged; row B is checked for consistency with the same file.
 - Table A6 (tab_selnest.tex): the two column groups written by build_tables.py are swapped, so that the selection inside the
   training rows (primary) comes first and the evaluation-fold selection is the sensitivity check; the numbers are unchanged.

usage: python final_tables.py <make_figs_output_dir> <build_tables_output_dir> <output_dir>
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import REF
src, bt, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
P = json.load(open(os.path.join(str(REF), 'revision', 'nest_primary_BD.json')))

# ---- Table 4
cw = open(os.path.join(src, 'tab_cw.tex')).read()
assert 'CW+FIR' in cw
open(os.path.join(out, 'tab_cw.tex'), 'w').write(cw.replace('CW+FIR', 'CW additive').rstrip('\n'))

# ---- Table A1, rows B (check) and D (override)
rows = open(os.path.join(src, 'tab_nested.tex')).read().split('\n')
fmt = lambda v: f'{v:.1f}'
for i, r in enumerate(rows):
    if r.startswith('B 134 GHz 1 GBd') or r.startswith('D 309 GHz 1.6 GBd'):
        key = 'B' if r.startswith('B') else 'D'
        cells = r.rstrip('\\ ').split('&')
        d01, d12 = fmt(P[key]['d01'][0]), fmt(P[key]['d12'][0])
        if key == 'B':
            assert cells[-2].strip() == d01 and cells[-1].strip() == d12, (cells[-2:], d01, d12)
        else:
            cells[-2], cells[-1] = f' {d01} ', f' {d12}'
            rows[i] = '&'.join(cells) + ' \\\\'
open(os.path.join(out, 'tab_nested.tex'), 'w').write('\n'.join(rows))

# ---- Table A6
HEAD = (r' & & \multicolumn{3}{c}{Selected inside the training rows (primary, Table~\ref{tab:nested})} & '
        r'\multicolumn{3}{c}{Selected on the evaluation folds (sensitivity check)}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}')
sn = open(os.path.join(bt, 'tab_selnest.tex')).read().split('\n')
sn[1] = HEAD
for i, r in enumerate(sn):
    if r[:2] in ('A ', 'B ', 'C ', 'D '):
        c = [x.strip() for x in r.rstrip('\\ ').split('&')]
        c = c[:2] + c[5:8] + c[2:5]
        sn[i] = ' & '.join(c) + r'\\'
open(os.path.join(out, 'tab_selnest.tex'), 'w').write('\n'.join(sn))
print('wrote tab_cw.tex, tab_nested.tex, tab_selnest.tex to', out)
