import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
import scipy.io as sio, numpy as np
D=os.path.join(str(DARUS_5127), '')
m=sio.loadmat(D+'HBandMPA_M260-003_AMAM_AMPM.mat',squeeze_me=True)
F=np.asarray(m['Freq'])[0]; Pi=np.asarray(m['P_in_meas'],float); Po=np.asarray(m['P_out'],float); Pis=np.asarray(m['P_in_set'],float)
print('freqs',F[0],F[-1],len(F),'steps',sorted(set(np.diff(F))))
def col(f): return list(F).index(f)
def gain_at(f,p):
    c=col(f); o=np.argsort(Pi[:,c]); return float(np.interp(p,Pi[o,c],(Po-Pi)[o,c]))
print('Pin_meas range at 280: %.1f..%.1f dBm; set-meas offset mean %.2f max|.| %.2f dB'%(Pi[:,col(280)].min(),Pi[:,col(280)].max(),np.mean(Pi[:,col(280)]-Pis[:,col(280)]),np.max(abs(Pi[:,col(280)]-Pis[:,col(280)]))))
print('all-freq set-meas offset: mean %.2f, max|.| %.2f'%(np.mean(Pi-Pis),np.max(abs(Pi-Pis))))
for f in (275,280,285):
    c=col(f); print('f',f,'small-signal gain (lowest Pin) %.2f dB; Psat(max Pout) %.2f dBm; P1dB-ish'%((Po-Pi)[np.argmin(Pi[:,c]),c],Po[:,c].max()))
print('C drive gains @280 (file Pin -12.88,-13.14,-13.35):',[round(gain_at(280,p),2) for p in (-12.88,-13.14,-13.35)])
print('C drive gains @280 (overview Pin -12.9,-13.2,-13.5):',[round(gain_at(280,p),2) for p in (-12.9,-13.2,-13.5)])
for f in (305,310):
    c=col(f); print('f',f,'Psat %.2f dBm'%Po[:,c].max(),' small-signal gain %.2f'%((Po-Pi)[np.argmin(Pi[:,c]),c]))
    print('   gains at Pin -16.5/-20.5:',round(gain_at(f,-16.5),2),round(gain_at(f,-20.5),2))
print('D mix 0.2*305+0.8*310 gains at -16.5:',round(0.2*gain_at(305,-16.5)+0.8*gain_at(310,-16.5),2),' at -20.5:',round(0.2*gain_at(305,-20.5)+0.8*gain_at(310,-20.5),2))
print('Psat over 270-330 GHz: %.2f..%.2f dBm'%(min(Po[:,i].max() for i in range(len(F))),max(Po[:,i].max() for i in range(len(F)))))
for f in (270,280,290,300,310,320,330):
    c=col(f); print(f,'Psat %.2f'%Po[:,c].max(),end=' | ')
print()
