"""e9: static AM/AM compression at 99.9th-pct amplitude, memoryless vs Hammerstein (A-C, instance 20). Output: results/res6_compression.json"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys,json,numpy as np,os
import nested3 as n
from common import load, periods
n.W=list(range(-3,9)); ORD=(1,3,5,7)
norm=lambda x,y:(x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5)
Q={'A':('D-Band_GaN','7GBd'),'B':('D-Band_GaN','1GBd'),'C':('H-Band_InGaAs','1GBd')}
out={}
for c in 'ABC':
    mem=[];ham=[];add=[]
    for i,q in zip((1,2,3),('QPSK','16QAM','64QAM')):
        X,Y,Ts,fc=load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{q}_{Q[c][1]}_aligned.mat'); xs,ys=periods(X,Y); x,y=norm(xs[20],ys[20])
        a99=np.percentile(abs(x),99.9); Bd=n.build(x,True)
        cm=n.ridge(Bd['g0'],y,1e-9); th=n.ridge(np.hstack([Bd['g0'],Bd['g1']]),y,1e-9)[:4]; h,ch=n.hammer(Bd['T'],y)
        for lst,cc in ((mem,cm),(add,th),(ham,ch)):
            g=lambda a: abs(sum(ck*a**(k-1) for ck,k in zip(cc,ORD)))
            lst.append(float(20*np.log10(g(a99)/abs(cc[0]))))
    out[c]=dict(memoryless=mem,additive_FIR=add,hammerstein=ham)
    print(c,{k:np.round(v,2) for k,v in out[c].items()})
json.dump(out,open(os.path.join(str(RESULTS), 'res6_compression.json'),'w'),indent=1)
