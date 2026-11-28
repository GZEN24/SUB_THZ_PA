import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import scipy.io as sio, numpy as np, scipy.signal as sg
R=os.path.join(str(DARUS_5816), '')
def loadD(i):
    nm={1:'WfrmD1_H-Band_InGaAs_TimeDomain_QPSK_1GBd6',2:'WfrmD2_H-Band_InGaAs_TimeDomain_16QAM_1GBd6',3:'WfrmD3_H-Band_InGaAs_TimeDomain_64QAM_1GBd6'}[i]
    m=sio.loadmat(R+nm+'.mat',squeeze_me=True); return np.asarray(m['X']),np.asarray(m['Y']),float(m['Ts'])
def nmse(y,yh): return 10*np.log10(np.sum(np.abs(y-yh)**2)/np.sum(np.abs(y)**2))
