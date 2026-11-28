import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, json, time
import numpy as np
import nested3 as n
import newdata as nd
which=sys.argv[1]; NMAX=int(sys.argv[2]) if len(sys.argv)>2 else 150000
data=nd.allnew()
keys=[k for k in data if k.startswith(which)]
out={}
for k in keys:
    t0=time.time(); x,y,fs,meta=data[k]
    x=x[:NMAX]; y=y[:NMAX]
    x=x/np.sqrt(np.mean(abs(x)**2))*0.5; y=y/np.sqrt(np.mean(abs(y)**2))*0.5   # per-record scale gauge (rms 0.5), as in A-D
    # window selection with M1a only (pre-registered, not using M2): last 20% as validation
    N=len(x); cut=int(0.8*N); best=None; sc={}
    for hi in (8,16,32):
        n.W=list(range(-3,hi+1)); Bd=n.build(x,False)
        tr=np.arange(60,cut-60); te=np.arange(cut,N-60)
        A=np.hstack([Bd['g0'],Bd['g1']]); th=n.ridge(A[tr],y[tr],1e-9)
        sc[hi]=10*np.log10(np.sum(abs(y[te]-A[te]@th)**2)/np.sum(abs(y[te])**2))
    bestv=min(sc.values()); hi=min(h for h in sc if sc[h]<=bestv+0.3)
    n.W=list(range(-3,hi+1))
    res=n.run_record(x,y,fs,n.folds_block(N,5,64),False,k)
    res['hi']=hi; res['win_scan']=sc; res['meta']=meta; res['N']=N
    out[k]=[res]
    r=res; print(k,'hi',hi,{m:round(float(np.mean(r[m]['nmse'])),2) for m in ['M0','M1a','M1H','M2']},'scan',{h:round(v,2) for h,v in sc.items()},round(time.time()-t0),'s',flush=True)
json.dump(out,open(os.path.join(str(RESULTS), f'res3_{which}.json'),'w'))
