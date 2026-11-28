import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, numpy as np, json
import nested3 as n, newdata as nd
from dcommon import loadD
n.W=list(range(-3,9))
nm=lambda y,yh: 10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
norm=lambda x,y:(x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5)
d=nd.allnew()
recs={'D1':norm(*loadD(1)[:2]),'APA':norm(d['OD_APA_200MHz'][0],d['OD_APA_200MHz'][1]),'BR320':norm(d['BR_320SC'][0][:200000],d['BR_320SC'][1][:200000])}
rng=np.random.default_rng(0); out={}
for k,(x,y) in recs.items():
    N=len(x); cut=int(0.8*N); Bd=n.build(x,False); te=np.arange(cut,N-60)
    A2=np.hstack([Bd['g0'],Bd['g1'],Bd['g2'],Bd['g3']]); A1=np.hstack([Bd['g0'],Bd['g1']]); A0=Bd['g0']
    res={}
    for Nt in (300,1000,3000,10000,30000,min(90000,cut-200)):
        r={'M0':[],'M1a':[],'M1H':[],'M2':[]}
        for rep in range(3):
            s=int(rng.integers(60,cut-Nt-60)); tr=np.arange(s,s+Nt)
            for nme,A in (('M0',A0),('M1a',A1),('M2',A2)):
                th=n.ridge(A[tr],y[tr],1e-9); r[nme].append(nm(y[te],A[te]@th))
            h,c=n.hammer(Bd['T'][tr],y[tr]); r['M1H'].append(nm(y[te],np.einsum('nmk,m,k->n',Bd['T'][te],h,c)))
        res[Nt]={m:float(np.mean(v)) for m,v in r.items()}
        print(k,Nt,{m:round(v,2) for m,v in res[Nt].items()},flush=True)
    out[k]=res
json.dump(out,open(os.path.join(str(RESULTS), 'e3.json'),'w'))
