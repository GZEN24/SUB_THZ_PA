#!/usr/bin/env python3
"""Check that supplementary/S1_fixed_coefficient_sets.csv matches the coefficient sets stored by code/revision/w4.py
(results/revision/coef_{A,B,C}.json). Prints the largest difference over all 3 x 196 listed numbers (CSV carries 10 significant digits)."""
import csv, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [r for r in csv.reader(l for l in open(os.path.join(ROOT, 'supplementary', 'S1_fixed_coefficient_sets.csv')) if not l.startswith('#'))][1:]
worst = 0.0; n = 0
for c in 'ABC':
    J = json.load(open(os.path.join(ROOT, 'results', 'revision', f'coef_{c}.json')))
    sel = lambda model: [(float(r[3]), float(r[4])) for r in rows if r[0] == c and r[1] == model]
    pairs = {'Level I': J['level1'], 'Level III': J['level3'], 'Level II Hammerstein': J['c_hammerstein'] + J['h_hammerstein']}
    for model, ref in pairs.items():
        got = sel(model); assert len(got) == len(ref), (c, model, len(got), len(ref))
        for (re, im), (rr, ri) in zip(got, ref):
            worst = max(worst, abs(re - rr), abs(im - ri)); n += 1
    cs = {r[2]: float(r[3]) for r in rows if r[0] == c and r[1] == 'constants'}
    worst = max(worst, abs(cs['sx'] - J['sx']), abs(cs['sy'] - J['sy'])); n += 2
print(f'{n} numbers compared; max |CSV - JSON| = {worst:.2e}')
raise SystemExit(0 if worst < 1e-8 else 1)
