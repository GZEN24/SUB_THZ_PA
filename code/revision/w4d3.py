import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
import sys, numpy as np

import nested3 as n
from dcommon import loadD
n.W=list(range(-3,9)); rms=lambda z:np.sqrt(np.mean(abs(z)**2))
db=lambda y,yh:10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
A=lambda B,k:{'M0':B['g0'],'M1a':np.hstack([B['g0'],B['g1']]),'M2':np.hstack([B['g0'],B['g1'],B['g2'],B['g3']])}[k]
for i in (1,2):
    X,Y,Ts=loadD(i); sx=0.5/rms(X[:40060]); sy=0.5/rms(Y[:40060])
    xs,ys=X[:30000],Y[:30000]; xs2,ys2=X[30000:40060],Y[30000:40060]
    B1=n.build(xs*sx,False); B2=n.build(xs2*sx,False); t=np.arange(60,29940)
    out=[]
    for k in ('M0','M2'):
        th=n.ridge(A(B1,k)[t],(ys*sy)[t],1e-9); yh=A(B2,k)@th
        out.append((k,db((ys2*sy)[60:-60],yh[60:-60])))
    print('D%d same-record (30000 train/10000 test, constants from train)'%i,' '.join(f'{k} {v:.2f}' for k,v in out))
