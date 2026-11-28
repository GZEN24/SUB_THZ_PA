"""Summarise nest_bd.json into nest_primary_BD.json (Appendix F, round-2 primary result).

Primary = Level-II realization chosen inside the training rows ('nest'); evalfold = realization chosen on the
evaluation folds, i.e. the better of additive/Hammerstein per condition ('ham' for B and D), kept as sensitivity check.
Reproduces the stored results/revision/nest_primary_BD.json exactly (tests/ checks this).
usage: python nest_summary.py [nest_bd.json] [out.json]
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import REVISION
src = sys.argv[1] if len(sys.argv) > 1 else str(REVISION / 'nest_bd.json')
dst = sys.argv[2] if len(sys.argv) > 2 else str(REVISION / 'nest_primary_BD_regenerated.json')
N = json.load(open(src))
ms = lambda d: [float(d.mean()), float(d.std(ddof=1))]
out = {}
for c in 'BD':
    s = {k: np.array(v) for k, v in N[c].items()}
    out[c] = dict(d01=ms(s['M0'] - s['nest']), d12=ms(s['nest'] - s['M2']), band_d12=ms(s['b_nest'] - s['b_M2']),
                  hamm_share=float(s['choice'].mean()),
                  evalfold=dict(d01=ms(s['M0'] - s['ham']), d12=ms(s['ham'] - s['M2']), band_d12=ms(s['b_ham'] - s['b_M2'])))
json.dump(out, open(dst, 'w'), indent=1)
print(json.dumps(out, indent=1))
