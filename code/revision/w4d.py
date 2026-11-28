import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
import sys, json, numpy as np

import nested3 as n
from dcommon import loadD
n.W=list(range(-3,9)); rms=lambda z:np.sqrt(np.mean(abs(z)**2))
db=lambda y,yh:10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
def rows(i,a,b): X,Y,Ts=loadD(i); return X[a:b],Y[a:b],1/Ts
for tri,tei in ((1,2),(2,1)):
    xt,yt,fs=rows(tri,0,40060); xe,ye,_=rows(tei,60,40060+60)
    sx=0.5/rms(xt); sy=0.5/rms(yt)
    Bt=n.build(xt*sx,False); sl=slice(60,-60); tr=np.arange(60,len(xt)-60)
    A={'M0':Bt['g0'],'M1a':np.hstack([Bt['g0'],Bt['g1']]),'M2':np.hstack([Bt['g0'],Bt['g1'],Bt['g2'],Bt['g3']])}
    th={k:n.ridge(a[tr],(yt*sy)[tr],1e-9) for k,a in A.items()}; th['M1H']=n.hammer(Bt['T'][tr],(yt*sy)[tr])
    Be=n.build(xe*sx,False); Ae={'M0':Be['g0'],'M1a':np.hstack([Be['g0'],Be['g1']]),'M2':np.hstack([Be['g0'],Be['g1'],Be['g2'],Be['g3']])}
    o={k:Ae[k]@th[k] for k in Ae}; h,c=th['M1H']; o['M1H']=np.einsum('nmk,m,k->n',Be['T'],h,c)
    r={k:db((ye*sy)[sl],v[sl]) for k,v in o.items()}; B99=n.bands(xe*sx,fs)
    ad={k:n.adj_err((ye*sy)[sl],v[sl],fs,B99)[0] for k,v in o.items()}
    print(f'D train D{tri} (40000 rows) -> test D{tei}: NMSE I {r["M0"]:.2f} IIadd {r["M1a"]:.2f} IIHamm {r["M1H"]:.2f} III {r["M2"]:.2f} | dLD {r["M0"]-r["M1H"]:.2f} dNM {r["M1H"]-r["M2"]:.2f} | adj-pwr err I {ad["M0"]:+.2f} H {ad["M1H"]:+.2f} III {ad["M2"]:+.2f} | drive diff {20*np.log10(rms(xe)/rms(xt)):+.2f} dB',flush=True)
