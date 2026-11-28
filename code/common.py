import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import scipy.io as sio, numpy as np
D=os.path.join(str(DARUS_5816), '')
def load(name):
    m=sio.loadmat(D+name,squeeze_me=True)
    return np.asarray(m['X']),np.asarray(m['Y']),float(m['Ts']),float(m['fc'])
def periods(x,y,P=3000):
    n=len(x)//P
    return x[:n*P].reshape(n,P), y[:n*P].reshape(n,P)
