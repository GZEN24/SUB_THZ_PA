import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, numpy as np
exec(open(os.path.join(HERE, 'e5.py')).read().split("def evaluate")[0])
def cw_ham(tag,x,y,Pin,f,circ,folds):
    cv=interp_curve(f); yc=cw_out(x,Pin,cv,+1)
    H=np.array([np.roll(yc,mm) for mm in n.W]).T           # f_cw(x[n-m]) -> linear in taps h_m
    Bd=n.build(x,circ); T=Bd['T']
    r=[];o=[];o2=[]
    for te,tr in folds:
        th=n.ridge(H[tr],y[tr],1e-9); r.append(nm(y[te],H[te]@th))
        h,c=n.hammer(T[tr],y[tr]); o.append(nm(y[te],np.einsum('nmk,m,k->n',T[te],h,c)))
        A=np.hstack([Bd['g0'],Bd['g1'],Bd['g2'],Bd['g3']]); th=n.ridge(A[tr],y[tr],1e-9); o2.append(nm(y[te],A[te]@th))
    print(f'{tag}: CW-Hammerstein (static from CW, 12 linear taps) {np.mean(r):7.2f} | own Hammerstein {np.mean(o):7.2f} | own M2 {np.mean(o2):7.2f}')
f2=n.folds_period(3000)
for i,Pin in zip((1,2,3),(-12.9,-13.2,-13.5)):
    X,Y,Ts,fc=load(f'WfrmC{i}_H-Band_InGaAs_CrossLink_{["QPSK","16QAM","64QAM"][i-1]}_1GBd_aligned.mat'); xs,ys=periods(X,Y); x,y=norm(xs[20],ys[20])
    cw_ham(f'C{i}',x,y,Pin,280,True,f2)
for i,Pin in zip((1,2,3),(-16.5,-16.5,-20.5)):
    x,y=norm(*loadD(i)[:2]); cw_ham(f'D{i}',x,y,Pin,309,False,n.folds_block(len(x),5,64))
