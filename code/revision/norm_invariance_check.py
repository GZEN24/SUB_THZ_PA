import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
import numpy as np, scipy.io as sio, nested3 as n
n.W=list(range(-3,9))
D=os.path.join(str(DARUS_5816), '')
db=lambda y,yh,idx:10*np.log10(np.sum(abs(y[idx]-yh)**2)/np.sum(abs(y[idx])**2))
r=lambda z:np.sqrt(np.mean(abs(z)**2))
def go(x,y,folds,circ,tag):
    mx=[]
    for te,tr in folds:
        # (a) whole-segment constants, as in the paper
        xa,ya=0.5*x/r(x),0.5*y/r(y)
        # (b) training-rows-only constants
        xb,yb=0.5*x/r(x[tr]),0.5*y/r(y[tr])
        oa=n.predict_models(n.build(xa,circ),tr,te,ya); ob=n.predict_models(n.build(xb,circ),tr,te,yb)
        for k in oa: mx.append(abs(db(ya,oa[k][0],te)-db(yb,ob[k][0],te)))
    print(tag,'max |NMSE(a)-NMSE(b)| over folds and models = %.2e dB'%max(mx))
m=sio.loadmat(D+'WfrmC1_H-Band_InGaAs_CrossLink_QPSK_1GBd_aligned.mat',squeeze_me=True)
X,Y=np.asarray(m['X']),np.asarray(m['Y'])
go(X[20*3000:21*3000],Y[20*3000:21*3000],n.folds_period(3000),True,'C1 seg20')
m=sio.loadmat(D+'WfrmD1_H-Band_InGaAs_TimeDomain_QPSK_1GBd6.mat',squeeze_me=True)
X,Y=np.asarray(m['X']),np.asarray(m['Y'])
go(X,Y,n.folds_block(len(X),10,40),False,'D1')
