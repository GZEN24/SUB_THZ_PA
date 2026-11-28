import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, numpy as np

import nested3 as n, newdata as nd
from common import load, periods
from dcommon import loadD
n.W=list(range(-3,9)); ORD=(1,3,5,7)
def stat(x): return np.array([x*np.abs(x)**(k-1) for k in ORD]).T
def lagcols(x,circ): return np.array([np.roll(x,m) for m in n.W if m!=0]).T
def nm(y,yh): return 10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
def transfer(xs,ys,xt,yt,circ,folds):
    cs=n.ridge(stat(xs)[60:-60] if not circ else stat(xs),ys[60:-60] if not circ else ys,1e-9)   # source static shape
    fs_=stat(xt)@cs                                   # frozen source shape on target input
    G=lagcols(xt,circ); S=stat(xt)
    res={'xfer_scalar':[],'xfer_fir':[],'own_M0':[],'own_M1a':[]}
    for te,tr in folds:
        for nme,A in (('xfer_scalar',fs_[:,None]),('xfer_fir',np.hstack([fs_[:,None],G])),('own_M0',S),('own_M1a',np.hstack([S,G]))):
            th=n.ridge(A[tr],yt[tr],1e-9); res[nme].append(nm(yt[te],A[te]@th))
    return {k:float(np.mean(v)) for k,v in res.items()}
def norm(x,y): return x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5
rows=[]
# A/B (periodic): instance 20, 2 folds circular
AB={}
for c,names in (('A',n.__dict__.get('NAMES')),):
    pass
NAMES={'A':['WfrmA1_D-Band_GaN_CrossLink_QPSK_7GBd_aligned.mat','WfrmA2_D-Band_GaN_CrossLink_16QAM_7GBd_aligned.mat','WfrmA3_D-Band_GaN_CrossLink_64QAM_7GBd_aligned.mat'],
 'B':['WfrmB1_D-Band_GaN_CrossLink_QPSK_1GBd_aligned.mat','WfrmB2_D-Band_GaN_CrossLink_16QAM_1GBd_aligned.mat','WfrmB3_D-Band_GaN_CrossLink_64QAM_1GBd_aligned.mat'],
 'C':['WfrmC1_H-Band_InGaAs_CrossLink_QPSK_1GBd_aligned.mat','WfrmC2_H-Band_InGaAs_CrossLink_16QAM_1GBd_aligned.mat','WfrmC3_H-Band_InGaAs_CrossLink_64QAM_1GBd_aligned.mat']}
rec={}
for c in 'ABC':
    for i,nme in enumerate(NAMES[c],1):
        X,Y,Ts,fc=load(nme); xs,ys=periods(X,Y); rec[f'{c}{i}']=norm(xs[20],ys[20])
f2=n.folds_period(3000)
print('pair | xfer scalar-only | xfer + FIR refit | own M0 | own M1a | gap(xfer+FIR - own M1a)')
def show(tag,r): print(f"{tag:12s} {r['xfer_scalar']:7.2f} {r['xfer_fir']:7.2f} {r['own_M0']:7.2f} {r['own_M1a']:7.2f} gap={r['xfer_fir']-r['own_M1a']:+.2f}")
for i in (1,2,3):
    show(f'B{i}->A{i}',transfer(*rec[f'B{i}'],*rec[f'A{i}'],True,f2))
    show(f'A{i}->B{i}',transfer(*rec[f'A{i}'],*rec[f'B{i}'],True,f2))
show('B1->C1 (DUT ctl)',transfer(*rec['B1'],*rec['C1'],True,f2))
show('C1->B1 (DUT ctl)',transfer(*rec['C1'],*rec['B1'],True,f2))
show('B1->B2 (mod)',transfer(*rec['B1'],*rec['B2'],True,f2))
show('A1->A2 (mod)',transfer(*rec['A1'],*rec['A2'],True,f2))
# Brno: BW axis
d=nd.allnew(); fb=n.folds_block(100000,5,64)
def prep(k,N=100000): x,y,fs,m=d[k]; return norm(x[:N],y[:N])
for a,b in (('BR_100SC','BR_320SC'),('BR_320SC','BR_100SC'),('BR_100SC','BR_200SC'),('BR_200SC','BR_320SC')):
    show(f'{a}->{b}',transfer(*prep(a),*prep(b),False,fb))
# OpenDPD APA <-> APA_b
fo=n.folds_block(98304,5,64)
show('APA->APA_b',transfer(*prep('OD_APA_200MHz',98304),*prep('OD_APA_200MHz_b',98304),False,fo))
show('APA_b->APA',transfer(*prep('OD_APA_200MHz_b',98304),*prep('OD_APA_200MHz',98304),False,fo))
# D power/modulation
Dd={i:norm(*loadD(i)[:2]) for i in (1,2,3)}
fd=n.folds_block(len(Dd[1][0]),5,64)
for a,b in ((1,3),(3,1),(1,2),(2,3)):
    show(f'D{a}->D{b}',transfer(*Dd[a],*Dd[b],False,fd))
