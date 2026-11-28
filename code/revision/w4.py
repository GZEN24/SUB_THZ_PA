import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
os.chdir(REVISION)   # these scripts read/write their JSON files in the working directory
import sys, json, numpy as np

import nested3 as n
from common import load, periods
from dcommon import loadD
n.W=list(range(-3,9))
Q={'A':('D-Band_GaN','7GBd'),'B':('D-Band_GaN','1GBd'),'C':('H-Band_InGaAs','1GBd')}
MODS=('QPSK','16QAM','64QAM'); rms=lambda z:np.sqrt(np.mean(abs(z)**2))
db=lambda y,yh:10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
def stack(Bs): return {k:np.concatenate([b[k] for b in Bs],0) for k in Bs[0]}
def fit(Btr,ytr):
    A={'M0':Btr['g0'],'M1a':np.hstack([Btr['g0'],Btr['g1']]),'M2':np.hstack([Btr['g0'],Btr['g1'],Btr['g2'],Btr['g3']])}
    th={k:n.ridge(a,ytr,1e-9) for k,a in A.items()}; th['M1H']=n.hammer(Btr['T'],ytr); return th
def pred(B,th):
    A={'M0':B['g0'],'M1a':np.hstack([B['g0'],B['g1']]),'M2':np.hstack([B['g0'],B['g1'],B['g2'],B['g3']])}
    o={k:A[k]@th[k] for k in A}; h,c=th['M1H']; o['M1H']=np.einsum('nmk,m,k->n',B['T'],h,c); return o
def run(c,trainmods,testmod,fs,load_rec,circ,insts_tr,insts_te):
    # fixed constants from TRAINING records only: sx=0.5/rms(x_train), sy=0.5/rms(y_train)
    tr=[load_rec(m,insts_tr) for m in trainmods]
    sx=0.5/np.sqrt(np.mean([rms(x)**2 for x,_ in tr])); sy=0.5/np.sqrt(np.mean([rms(y)**2 for _,y in tr]))
    Btr=stack([n.build(x*sx,circ) for x,_ in tr]); ytr=np.concatenate([y*sy for _,y in tr])
    th=fit(Btr,ytr); out=[]
    for x,y in [load_rec(testmod,[i]) for i in insts_te]:
        xs,ys=x*sx,y*sy; o=pred(n.build(xs,circ),th); B99=n.bands(xs,fs)
        sl=slice(0,None) if circ else slice(60,-60)
        r={k:db(ys[sl],v[sl]) for k,v in o.items()}
        r.update({'adj_'+k:n.adj_err(ys[sl],v[sl],fs,B99)[0] for k,v in o.items()}); r['drive_dB_vs_train']=20*np.log10(rms(x)/ (1/sx*0.5))
        out.append(r)
    return out,(sx,sy),th
res={}
for c in 'ABC':
    cache={}
    def lr(m,insts,c=c):
        i=MODS.index(m)+1; key=(m)
        if key not in cache:
            X,Y,Ts,fc=load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{m}_{Q[c][1]}_aligned.mat'); cache[key]=periods(X,Y)+(Ts,)
        xs,ys,Ts=cache[key]
        return (np.concatenate([xs[k] for k in insts]),np.concatenate([ys[k] for k in insts]))
    Ts=load(f'Wfrm{c}1_{Q[c][0]}_CrossLink_QPSK_{Q[c][1]}_aligned.mat')[2]; fs=1/Ts
    res[c]={}
    for te in MODS:
        trm=[m for m in MODS if m!=te]
        out,sc,th=run(c,trm,te,fs,lr,True,[5],[20,35])
        res[c][te]=out
        mean=lambda k:np.mean([o[k] for o in out])
        print(f'{c} test {te:5s} (train {"+".join(trm)}, N=6000): NMSE I {mean("M0"):.2f} IIadd {mean("M1a"):.2f} IIHamm {mean("M1H"):.2f} III {mean("M2"):.2f} | dLD {mean("M0")-mean("M1H"):.2f} dNM {mean("M1H")-mean("M2"):.2f} | adj-pwr err I {mean("adj_M0"):+.2f} H {mean("adj_M1H"):+.2f} III {mean("adj_M2"):+.2f} | drive vs train {mean("drive_dB_vs_train"):+.2f} dB',flush=True)
    # exported configuration: train QPSK+16QAM, test 64QAM; save coefficients
    out,sc,th=run(c,['QPSK','16QAM'],'64QAM',fs,lr,True,[5],[20,35])
    hm,cm=th['M1H']
    json.dump(dict(cond=c,sx=sc[0],sy=sc[1],c_hammerstein=[[z.real,z.imag] for z in cm],h_hammerstein=[[z.real,z.imag] for z in hm],
                   level1=[[z.real,z.imag] for z in th['M0']],level3=[[z.real,z.imag] for z in th['M2']],lags=n.W),open(f'coef_{c}.json','w'))
json.dump(res,open('w4_res.json','w'))
