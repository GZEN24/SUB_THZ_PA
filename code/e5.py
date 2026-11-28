import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, numpy as np, scipy.io as sio
import nested3 as n
from common import load, periods
from dcommon import loadD
n.W=list(range(-3,9)); ORD=(1,3,5,7)
nm=lambda y,yh: 10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
norm=lambda x,y:(x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5)
R5=os.path.join(str(DARUS_5127), 'HBandMPA_M260-003_AMAM_AMPM.mat')
m=sio.loadmat(R5,squeeze_me=True); F=np.asarray(m['Freq'])[0]
Pi=np.asarray(m['P_in_meas'],float); Po=np.asarray(m['P_out'],float); Ph=np.asarray(m['Phase_norm'],float)
def curve(f):
    c=list(F).index(f); o=np.argsort(Pi[:,c]); return Pi[o,c],(Po-Pi)[o,c],Ph[o,c]
def interp_curve(f):
    if f in F: return curve(int(f))
    lo=max(x for x in F if x<=f); hi=min(x for x in F if x>=f); w=(f-lo)/(hi-lo)
    a=curve(int(lo)); b=curve(int(hi)); pg=np.linspace(max(a[0].min(),b[0].min()),min(a[0].max(),b[0].max()),200)
    ga=np.interp(pg,a[0],a[1]); gb=np.interp(pg,b[0],b[1]); pa=np.interp(pg,a[0],a[2]); pb=np.interp(pg,b[0],b[2])
    return pg,(1-w)*ga+w*gb,(1-w)*pa+w*pb
def cw_out(x,Pin_avg,cv,sgn):
    xp=x/np.sqrt(np.mean(abs(x)**2))*np.sqrt(10**(Pin_avg/10))     # sqrt(mW)
    p=10*np.log10(np.abs(xp)**2+1e-30)
    g=np.interp(p,cv[0],cv[1]); ph=np.interp(p,cv[0],cv[2])
    g[p<cv[0][0]]=cv[1][0]; ph[p<cv[0][0]]=cv[2][0]
    return xp*10**(g/20)*np.exp(1j*sgn*np.deg2rad(ph))
def evaluate(tag,x,y,Pin,Pout_ov,f,circ,folds):
    cv=interp_curve(f); out=[]
    for sgn in (+1,-1):
        yc=cw_out(x,Pin,cv,sgn)
        Pout_cw=10*np.log10(np.mean(abs(yc)**2))
        a=np.vdot(yc,y)/np.vdot(yc,yc); shape=nm(y,a*yc)
        G=np.array([np.roll(x,mm) for mm in n.W if mm!=0]).T
        xr=[];own=[];lin=[]
        S=np.array([x*np.abs(x)**(k-1) for k in ORD]).T
        for te,tr in folds:
            for lst,A in ((xr,np.hstack([yc[:,None],G])),(own,np.hstack([S,G])),(lin,np.hstack([x[:,None],G]))):
                th=n.ridge(A[tr],y[tr],1e-9); lst.append(nm(y[te],A[te]@th))
        out.append((sgn,Pout_cw,shape,np.mean(xr),np.mean(own),np.mean(lin)))
    print(f'{tag}: overview Pin {Pin} Pout {Pout_ov} dBm; CW@{f} GHz')
    for sgn,Pc,shape,xr,own,lin in out:
        print(f'   AM/PM sign {sgn:+d}: CW-implied Pout {Pc:6.2f} dBm | CW-shape only (1 complex gain) {shape:7.2f} dB | CW shape+FIR {xr:7.2f} | own M1a {own:7.2f} | linear+FIR {lin:7.2f}')
f2=n.folds_period(3000)
for i,(Pin,Po_) in zip((1,2,3),((-12.9,3.3),(-13.2,2.8),(-13.5,1.2))):
    X,Y,Ts,fc=load(f'WfrmC{i}_H-Band_InGaAs_CrossLink_{["QPSK","16QAM","64QAM"][i-1]}_1GBd_aligned.mat'); xs,ys=periods(X,Y); x,y=norm(xs[20],ys[20])
    evaluate(f'C{i}',x,y,Pin,Po_,280,True,f2)
for i,(Pin,Po_) in zip((1,2,3),((-16.5,2.2),(-16.5,2.1),(-20.5,-2.5))):
    x,y=norm(*loadD(i)[:2]); fd=n.folds_block(len(x),5,64)
    evaluate(f'D{i}',x,y,Pin,Po_,309,False,fd)
