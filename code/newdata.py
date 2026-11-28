import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import numpy as np, scipy.io as sio, pandas as pd, scipy.signal as sg
R=os.path.join(str(DATA_ROOT), '')
def chalmers():
    m=sio.loadmat(R+'Chalmers_dataset/RFWebLab_GaN_2p14GHz_full.mat',squeeze_me=True)
    out={}
    for r in m['results']:
        out[f"CH_{float(r['RMSin']):+.1f}dBm"]=(np.asarray(r['x']),np.asarray(r['y']),200e6,dict(RMSin=float(r['RMSin']),RMSout=float(r['RMSout']),delay=int(r['delay']),nmse=float(r['NMSE_dB'])))
    return out
def brno():
    out={}
    for sc,p in ((100,19),(200,19),(320,20)):
        m=sio.loadmat(R+f'Brno_dataset/sync_OFDM_{sc}SC_QAM16_Pavgin_minus{p}_long.mat',squeeze_me=True)
        out[f'BR_{sc}SC']=(np.asarray(m['sorig']),np.asarray(m['sigrxSync']),1.0,dict(Pavgin=-p))
    return out
def opendpd():
    out={}
    for d in ('APA_200MHz','APA_200MHz_b'):
        base=R+f'OpenDPD-main/datasets/{d}/'
        xs=[];ys=[]
        for s in ('train','val','test'):
            xi=pd.read_csv(base+f'{s}_input.csv').values; yo=pd.read_csv(base+f'{s}_output.csv').values
            xs.append(xi[:,0]+1j*xi[:,1]); ys.append(yo[:,0]+1j*yo[:,1])
        out['OD_'+d]=(np.concatenate(xs),np.concatenate(ys),983.04e6,dict())
    return out
def allnew():
    d={}; d.update(chalmers()); d.update(brno()); d.update(opendpd()); return d
if __name__=='__main__':
    for k,(x,y,fs,meta) in allnew().items():
        N=len(x); xn=x/np.sqrt(np.mean(abs(x)**2))
        # periodicity audit: max normalized xcorr of first 4096 samples vs rest
        a=xn[:4096]; F=np.fft.fft(xn,2*N); G=np.fft.fft(a,2*N)
        c=np.abs(np.fft.ifft(F*np.conj(G)))[:N-4096]/ (np.linalg.norm(a)*np.sqrt(np.convolve(np.abs(xn)**2,np.ones(4096),'valid')[:N-4096]+1e-30))
        lag=np.argmax(c[100:])+100
        f,P=sg.welch(xn,fs,nperseg=4096,detrend=False,return_onesided=False); o=np.argsort(f);f,P=f[o],P[o]
        af=np.abs(f);i=np.argsort(af);cs=np.cumsum(P[i]);cs/=cs[-1];B99=2*af[i][np.searchsorted(cs,0.99)]
        papr=10*np.log10(np.max(abs(x)**2)/np.mean(abs(x)**2))
        # y/x gain stats
        g=np.vdot(x,y)/np.vdot(x,x)
        print(f"{k:22s} N={N:7d} fs={fs:.3g} B99/fs={B99/fs:.3f} PAPR={papr:.1f}dB self-xcorr(max, lag>100)={c[lag]:.3f}@{lag}  |LSgain|={abs(g):.3f} meta={meta}")
