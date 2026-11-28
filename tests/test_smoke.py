#!/usr/bin/env python3
"""Smoke test (about a minute, needs only DaRUS-5816 record C1): re-fit record C1, instance 20, with the frozen
estimators in code/nested3.py and compare held-out NMSE of the four model families with the stored results/res2_C.json.
Also checks that nest_summary.py reproduces results/revision/nest_primary_BD.json.
usage: python tests/test_smoke.py   (set PA_DATA_ROOT if the data are not in data/raw)
"""
import json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import nested3 as n
from common import load, periods

ref = json.load(open(os.path.join(ROOT, 'results', 'res2_C.json')))['C1']
rec = [r for r in ref if r['tag'] == 'C1_p20'][0]
X, Y, Ts, fc = load('WfrmC1_H-Band_InGaAs_CrossLink_QPSK_1GBd_aligned.mat')
xs, ys = periods(X, Y)
new = n.run_record(xs[20], ys[20], 1 / Ts, n.folds_period(3000), True, 'C1_p20')
worst = 0.0
for m in ('M0', 'M1a', 'M1H', 'M2'):
    for key in ('nmse', 'adj', 'bnm'):
        d = np.max(np.abs(np.array(new[m][key]) - np.array(rec[m][key])))
        worst = max(worst, d)
        print(f'{m:4s} {key:5s} max |diff| = {d:.2e} dB   (stored {np.round(rec[m][key], 3)})')
ok1 = worst < 1e-6
print('C1 instance 20 re-fit vs stored res2_C.json:', 'PASS' if ok1 else 'FAIL', f'(worst {worst:.2e} dB)')

out = os.path.join(ROOT, 'results_rerun', 'revision', 'nest_primary_BD_regenerated.json')
subprocess.run([sys.executable, os.path.join(ROOT, 'code', 'revision', 'nest_summary.py')], check=True, stdout=subprocess.DEVNULL)
a = json.load(open(out)); b = json.load(open(os.path.join(ROOT, 'results', 'revision', 'nest_primary_BD.json')))
same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
print('nest_summary.py vs stored nest_primary_BD.json:', 'PASS (identical)' if same else 'FAIL')
sys.exit(0 if (ok1 and same) else 1)
