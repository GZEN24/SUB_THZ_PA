import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
os.chdir(REVISION)   # these scripts read/write their JSON files in the working directory
import sys, json, numpy as np

import nested3 as n
from common import load, periods
n.W=list(range(-3,9))
norm=lambda x,y:(x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5)
Q={'A':('D-Band_GaN','7GBd'),'B':('D-Band_GaN','1GBd'),'C':('H-Band_InGaAs','1GBd')}
db=lambda y,yh,idx:10*np.log10(np.sum(abs(y[idx]-yh)**2)/np.sum(abs(y[idx])**2))
SIZES=(300,500,750,1000,1500); LAMS=(1e-9,1e-7,1e-5,1e-4,1e-3,1e-2)
res={}
for c in 'ABC':
    LC={N:{'M1H':[],'M1a':[],'M2':[]} for N in SIZES}; SW={l:{'M1a':[],'M2':[]} for l in LAMS}
    for i,q in zip((1,2,3),('QPSK','16QAM','64QAM')):
        X,Y,Ts,fc=load(f'Wfrm{c}{i}_{Q[c][0]}_CrossLink_{q}_{Q[c][1]}_aligned.mat'); xs,ys=periods(X,Y)
        for inst in (5,20,35):
            x,y=norm(xs[inst],ys[inst]); Bd=n.build(x,True)
            A1=np.hstack([Bd['g0'],Bd['g1']]); A2=np.hstack([Bd['g0'],Bd['g1'],Bd['g2'],Bd['g3']])
            for te,tr in n.folds_period(3000):
                for N in SIZES:
                    t=tr[:N]
                    h,cc=n.hammer(Bd['T'][t],y[t]); LC[N]['M1H'].append(db(y,np.einsum('nmk,m,k->n',Bd['T'][te],h,cc),te))
                    LC[N]['M1a'].append(db(y,A1[te]@n.ridge(A1[t],y[t],1e-9),te))
                    LC[N]['M2'].append(db(y,A2[te]@n.ridge(A2[t],y[t],1e-9),te))
                for l in LAMS:
                    SW[l]['M1a'].append(db(y,A1[te]@n.ridge(A1[tr],y[tr],l),te)); SW[l]['M2'].append(db(y,A2[te]@n.ridge(A2[tr],y[tr],l),te))
    res[c]=dict(LC={str(N):{k:[float(v) for v in vs] for k,vs in d.items()} for N,d in LC.items()},SW={str(l):{k:[float(v) for v in vs] for k,vs in d.items()} for l,d in SW.items()})
    print(c,'learning curve (mean over 18 rows): N, L2(Hamm), L3, dNM(Hamm->III), dNM(add->III)',flush=True)
    for N in SIZES:
        d=LC[N]; mh=np.mean(d['M1H']); m2=np.mean(d['M2']); ma=np.mean(d['M1a'])
        print(f'   N={N:5d}  Hamm {mh:7.2f}  add {ma:7.2f}  III {m2:7.2f}  dNM(H) {mh-m2:5.2f}  dNM(add) {ma-m2:5.2f}',flush=True)
    print(c,'ridge sweep at N=1500 (matched lambda, add vs III):',flush=True)
    for l in LAMS:
        ma=np.mean(SW[l]['M1a']); m2=np.mean(SW[l]['M2']); print(f'   lam={l:.0e}  add {ma:7.2f}  III {m2:7.2f}  dNM(add) {ma-m2:5.2f}',flush=True)
json.dump(res,open('w2_res.json','w'))
