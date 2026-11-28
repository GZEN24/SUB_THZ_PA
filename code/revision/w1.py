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
db=lambda y,yh,idx:10*np.log10(np.sum(abs(y[idx]-yh)**2)/np.sum(abs(y[idx])**2))
def l2fit(Bd,tr,te,y,kind):
    if kind=='add':
        A=np.hstack([Bd['g0'],Bd['g1']]); th=n.ridge(A[tr],y[tr],1e-9); return A[te]@th
    h,c=n.hammer(Bd['T'][tr],y[tr]); return np.einsum('nmk,m,k->n',Bd['T'][te],h,c)
def inner_choice(Bd,tr,y,marg=40):
    k=len(tr)//2; a,b=tr[:k],tr[k:]
    s={'add':0.0,'ham':0.0}
    for fit,val in ((a,b),(b,a)):
        # drop fit rows within marg of validation block (non-circular only matters; harmless otherwise)
        for kind in s: s[kind]+=db(y,l2fit(Bd,fit,val,y,kind),val)
    return min(s,key=s.get)
rows={}
def run(c,x,y,folds,circ,store):
    Bd=n.build(x,circ)
    for te,tr in folds:
        o=n.predict_models(Bd,tr,te,y)
        store['M0'].append(db(y,o['M0'][0],te)); store['M2'].append(db(y,o['M2'][0],te))
        store['add'].append(db(y,o['M1a'][0],te)); store['ham'].append(db(y,o['M1H'][0],te))
        ch=inner_choice(Bd,tr,y); store['nest'].append(store[ch][-1]); store['choice'].append(1.0 if ch=='ham' else 0.0)
res={}
for c in 'ABCD':
    st={k:[] for k in ('M0','M2','add','ham','nest','choice')}
    if c!='D':
        for i,q in zip((1,2,3),('QPSK','16QAM','64QAM')):
            X,Y,Ts,fc=load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{q}_{Q[c][1]}_aligned.mat'); xs,ys=periods(X,Y)
            for inst in (5,20,35):
                x,y=norm(xs[inst],ys[inst]); run(c,x,y,n.folds_period(3000),True,st)
    else:
        for i in (1,2,3):
            X,Y,Ts=loadD(i); x,y=norm(X,Y); run(c,x,y,n.folds_block(len(x),10,40),False,st)
    st={k:np.array(v) for k,v in st.items()}; res[c]=st
    out=f'{c}: inner picks Hammerstein in {st["choice"].mean()*100:.0f}% of {len(st["choice"])} folds'
    for lab in ('nest','ham','add'):
        d01=st['M0']-st[lab]; d12=st[lab]-st['M2']
        rel=lambda d:d.mean()>1.5 and d.mean()>d.std(ddof=1)
        lvl='III' if rel(d12) else ('II' if rel(d01) else 'I')
        out+=f'\n   {lab:5s} L2 mean {st[lab].mean():.2f} dLD {d01.mean():.2f}±{d01.std(ddof=1):.2f} dNM {d12.mean():.2f}±{d12.std(ddof=1):.2f} -> selects Level {lvl}'
    print(out,flush=True)
np.savez('w1_rows.npz',**{f'{c}_{k}':v for c in res for k,v in res[c].items()})
