import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
import sys
import numpy as np, scipy.io as sio
from common import load
from dcommon import loadD
D=os.path.join(str(DARUS_5127), '')
m=sio.loadmat(D+'HBandMPA_M260-003_AMAM_AMPM.mat',squeeze_me=True)
F=list(np.asarray(m['Freq'])[0]); Pi=np.asarray(m['P_in_meas'],float); Po=np.asarray(m['P_out'],float)
def gain_at(f,p):
    c=F.index(f); o=np.argsort(Pi[:,c]); return float(np.interp(p,Pi[o,c],(Po-Pi)[o,c]))
dbm=lambda z:10*np.log10(np.mean(abs(z)**2)/100*1e3)
rows=[]
for i,q in zip((1,2,3),('QPSK','16QAM','64QAM')):
    X,Y,Ts,fc=load(f'WfrmC{i}_H-Band_InGaAs_CrossLink_{q}_1GBd_aligned.mat')
    pin=dbm(X); wf=dbm(Y)-dbm(X); cw=gain_at(280,pin)
    rows.append((f'C{i}',pin,cw,wf))
ov={'D1':(-16.5,2.2),'D2':(-16.5,2.1),'D3':(-20.5,-2.5)}
for k,(pi,po) in ov.items():
    cw=0.2*gain_at(305,pi)+0.8*gain_at(310,pi); rows.append((k,pi,cw,po-pi))
L=[]
for r,pin,cw,wf in rows:
    d=1 if r.startswith('D') else 2
    L.append('%s & $%s$ & $%.*f$ & $%.*f$ & $%+.*f$\\\\'%(r,('%.1f'%pin).replace('-','{-}'),d,cw,d,wf,d,cw-wf))
    print(r,'Pin %.2f CW gain %.2f wf gain %.2f diff %+.2f'%(pin,cw,wf,cw-wf))
L.insert(3,'\\midrule')
open(os.path.join(str(REVISION), 'Figures', 'tab_cwcons.tex'),'w').write("\\begin{tabular}{lrrrr}\\toprule\nRecord & $P_{\\rm in}$ (dBm) & CW gain (dB) & Record gain (dB) & Difference (dB)\\\\\\midrule\n"+"\n".join(L).replace('$+','${+}').replace('$-','${-}')+"\n\\bottomrule\\end{tabular}\n")
print('--- D scale')
for i in (1,2,3):
    X,Y,Ts=loadD(i); rx=np.sqrt(np.mean(abs(X)**2)); ry=np.sqrt(np.mean(abs(Y)**2)); print('D%d rms X %.3f rms Y %.3f Y/X %.2f dB'%(i,rx,ry,20*np.log10(ry/rx)))
