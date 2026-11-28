import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
import sys, numpy as np

import nested3 as n
from dcommon import loadD
n.W=list(range(-3,9)); rms=lambda z:np.sqrt(np.mean(abs(z)**2))
db=lambda y,yh:10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
def rows(i,a,b): X,Y,Ts=loadD(i); return X[a:b],Y[a:b],1/Ts
for tri,tei in ((1,2),(2,1)):
    xt,yt,fs=rows(tri,0,40060); xe,ye,_=rows(tei,60,40060+60); sx=0.5/rms(xt); sy=0.5/rms(yt)
    Bt=n.build(xt*sx,False); tr=np.arange(60,len(xt)-60); sl=slice(60,-60)
    A=lambda B,k:{'M0':B['g0'],'M1a':np.hstack([B['g0'],B['g1']]),'M2':np.hstack([B['g0'],B['g1'],B['g2'],B['g3']])}[k]
    Be=n.build(xe*sx,False)
    for k in ('M0','M2'):
        th=n.ridge(A(Bt,k)[tr],(yt*sy)[tr],1e-9); yh=A(Be,k)@th; y=(ye*sy)
        a=np.vdot(yh[sl],y[sl])/np.vdot(yh[sl],yh[sl])
        print(f'train D{tri}->test D{tei} {k}: raw NMSE {db(y[sl],yh[sl]):.2f}; best complex scalar a={abs(a):.3f}∠{np.degrees(np.angle(a)):.1f}° -> NMSE {db(y[sl],a*yh[sl]):.2f} dB')
    # self-check: same-record in-sample (first 30000 train, next 10000 test) for reference
    xs=xt[:30000]; ys=yt[:30000]; xs2=xt[30000:40060]; ys2=yt[30000:40060]
    B1=n.build(xs*sx,False); B2=n.build(xs2*sx,False); t=np.arange(60,29940)
    th=n.ridge(A(B1,'M0')[t],(ys*sy)[t],1e-9); yh=A(B2,'M0')@th; print(f' same-record check D{tri} Level I NMSE {db((ys2*sy)[60:-60],yh[60:-60]):.2f} dB')
