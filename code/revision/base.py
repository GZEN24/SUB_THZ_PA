import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
os.chdir(REVISION)   # these scripts read/write their intermediate files in the working directory
import sys, json, numpy as np

import nested3 as n
from common import load, periods
from dcommon import loadD
n.W=list(range(-3,9))
norm=lambda x,y:(x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5)
Q={'A':('D-Band_GaN','7GBd'),'B':('D-Band_GaN','1GBd'),'C':('H-Band_InGaAs','1GBd')}
T=['M0','M1a','M1H','M2']
def rec(x,y,folds,circ,fit=None):
    Bd=n.build(x,circ); out={t:[] for t in T}
    for te,tr in folds:
        o=n.predict_models(Bd,tr,te,y)
        for t in T: out[t].append(10*np.log10(np.sum(abs(y[te]-o[t][0])**2)/np.sum(abs(y[te])**2)))
    return out
agg={}
for c in 'ABCD':
    a={t:[] for t in T}
    if c!='D':
        for i,q in zip((1,2,3),('QPSK','16QAM','64QAM')):
            X,Y,Ts,fc=load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{q}_{Q[c][1]}_aligned.mat'); xs,ys=periods(X,Y)
            for inst in (5,20,35):
                x,y=norm(xs[inst],ys[inst]); r=rec(x,y,n.folds_period(3000),True)
                for t in T: a[t]+=r[t]
    else:
        for i in (1,2,3):
            X,Y,Ts=loadD(i); x,y=norm(X,Y); r=rec(x,y,n.folds_block(len(x),10,40),False)
            for t in T: a[t]+=r[t]
    agg[c]={t:np.array(v) for t,v in a.items()}
    m1=min(('M1a','M1H'),key=lambda t:agg[c][t].mean())
    d01=agg[c]['M0']-agg[c][m1]; d12=agg[c][m1]-agg[c]['M2']
    print(c,len(d01),'means',{t:round(float(agg[c][t].mean()),2) for t in T},m1,f'dLD {d01.mean():.2f}±{d01.std(ddof=1):.2f} dNM {d12.mean():.2f}±{d12.std(ddof=1):.2f}',flush=True)
np.savez('baseline_rows.npz',**{f'{c}_{t}':agg[c][t] for c in agg for t in T})
