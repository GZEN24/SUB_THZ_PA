import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS  # noqa: F401
import sys, json, os, numpy as np

RES={}
from scipy.optimize import curve_fit
exec(open(os.path.join(HERE, 'e5.py')).read().split("def evaluate")[0])
# parametric fits of CW AM/AM and AM/PM at one frequency (amplitudes in sqrt(mW))
def fit_models(f):
    pi,g,ph=curve(f); A=np.sqrt(10**(pi/10)); Ao=A*10**(g/20)
    out={}
    def tryfit(fun,p0s,y,bounds=(-np.inf,np.inf)):
        best=None
        for p0 in p0s:
            try:
                p,_=curve_fit(fun,A,y,p0=p0,maxfev=20000,bounds=bounds); r=np.sum((fun(A,*p)-y)**2)
                if best is None or r<best[0]: best=(r,p)
            except Exception: pass
        return best[1] if best else None
    g0=Ao[0]/A[0]; vs=Ao.max()
    rapp=lambda a,g,v,p: g*a/(1+(g*a/v)**(2*p))**(1/(2*p))
    saleh=lambda a,al,be: al*a/(1+be*a**2)
    ghor=lambda a,x1,x2,x3,x4: x1*a**x2/(1+x3*a**x2)+x4*a
    poly=lambda a,*c: sum(ci*a**(2*i+1) for i,ci in enumerate(c))
    amam={'Rapp':tryfit(rapp,[(g0,vs*1.2,p) for p in (1,2,3)],Ao,([0,0,0.1],[np.inf,np.inf,20])),
          'Saleh':tryfit(saleh,[(g0,b) for b in (0.1,1,10)],Ao,([0,0],[np.inf,np.inf])),
          'Ghorbani':tryfit(ghor,[(g0*2,1.0,1.0,0.0),(g0,2,10,0.1)],Ao),
          'poly':None}
    # 9th-order odd-in-amplitude polynomial on AM/AM (as per 3GPP-style; 5 odd terms)
    X=np.array([A**(2*i+1) for i in range(5)]).T; amam['poly']=np.linalg.lstsq(X,Ao,rcond=None)[0]
    rapp_pm=lambda a,al,be,q: al*(a/be)**q/(1+(a/be)**q)
    saleh_pm=lambda a,al,be: al*a**2/(1+be*a**2)
    ghor_pm=lambda a,y1,y2,y3,y4: y1*a**y2/(1+y3*a**y2)+y4*a
    ampm={'Rapp':tryfit(rapp_pm,[(ph[-1],A.max()/2,2),(ph[-1],A.max(),1)],ph,([-2000,1e-6,0.1],[2000,100,20])),
          'Saleh':tryfit(saleh_pm,[(ph[-1],1.0),(ph[-1]*10,10)],ph),
          'Ghorbani':tryfit(ghor_pm,[(ph[-1],1,1,0),(ph[-1],2,10,0.1)],ph)}
    Xp=np.array([A**(2*i) for i in range(5)]).T; ampm['poly']=np.linalg.lstsq(Xp,ph,rcond=None)[0]
    fun={'Rapp':(rapp,rapp_pm),'Saleh':(saleh,saleh_pm),'Ghorbani':(ghor,ghor_pm)}
    models={}
    for k in ('Rapp','Saleh','Ghorbani'):
        if amam[k] is None or ampm[k] is None: continue
        models[k]=(lambda a,k=k:fun[k][0](a,*amam[k]), lambda a,k=k:fun[k][1](a,*ampm[k]))
    models['poly']=(lambda a:sum(ci*a**(2*i+1) for i,ci in enumerate(amam['poly'])), lambda a:sum(ci*a**(2*i) for i,ci in enumerate(ampm['poly'])))
    # nonparametric CW interpolation
    cv=curve(f)
    models['CW-interp']=(lambda a:a*10**(np.interp(10*np.log10(a**2+1e-30),cv[0],cv[1])/20), lambda a:np.interp(10*np.log10(a**2+1e-30),cv[0],cv[2]))
    return models,(A,Ao,ph)
def run(tag,x,y,Pin,f,circ,folds):
    models,(A,Ao,ph)=fit_models(f)
    xp=x/np.sqrt(np.mean(abs(x)**2))*np.sqrt(10**(Pin/10)); a=np.abs(xp)
    G=np.array([np.roll(x,mm) for mm in n.W if mm!=0]).T
    S=np.array([x*np.abs(x)**(k-1) for k in ORD]).T
    row={}
    for k,(am,pm) in models.items():
        yc=am(a)*xp/np.maximum(a,1e-12)*np.exp(1j*np.deg2rad(pm(a)))
        s=np.vdot(yc,y)/np.vdot(yc,yc); shape=nm(y,s*yc)
        xr=[]
        for te,tr in folds:
            Am=np.hstack([yc[:,None],G]); th=n.ridge(Am[tr],y[tr],1e-9); xr.append(nm(y[te],Am[te]@th))
        row[k]=(shape,np.mean(xr))
    own0=nm(y,S@n.ridge(S,y,1e-9)) if circ else nm(y[60:-60],(S@n.ridge(S[60:-60],y[60:-60],1e-9))[60:-60])
    ownm=[]
    for te,tr in folds:
        Am=np.hstack([S,G]); th=n.ridge(Am[tr],y[tr],1e-9); ownm.append(nm(y[te],Am[te]@th))
    RES[tag]=dict(cw_freq=f,own_M0=float(own0),own_M1a=float(np.mean(ownm)),**{k:dict(shape_only=float(a),plus_fir=float(b)) for k,(a,b) in row.items()})
    print(tag,{k:(round(a,2),round(b,2)) for k,(a,b) in row.items()},round(own0,2),round(float(np.mean(ownm)),2))
f2=n.folds_period(3000)
for i,Pin in zip((1,2,3),(-12.9,-13.2,-13.5)):
    X,Y,Ts,fc=load(f'WfrmC{i}_H-Band_InGaAs_CrossLink_{["QPSK","16QAM","64QAM"][i-1]}_1GBd_aligned.mat'); xs,ys=periods(X,Y); x,y=norm(xs[20],ys[20]); run(f'C{i}',x,y,Pin,280,True,f2)
for i,Pin in zip((1,3),(-16.5,-20.5)):
    x,y=norm(*loadD(i)[:2]); run(f'D{i}',x,y,Pin,310,False,n.folds_block(len(x),5,64))

json.dump(RES,open(os.path.join(str(RESULTS), 'res5_e7_baselines.json'),'w'),indent=1)
