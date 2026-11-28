import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
os.chdir(REVISION)   # these scripts read/write their JSON files in the working directory
import numpy as np, scipy.io as sio, json, nested3 as n
n.W=list(range(-3,9))
D=os.path.join(str(DARUS_5816), '')
norm=lambda x,y:(x/np.sqrt(np.mean(abs(x)**2))*0.5, y/np.sqrt(np.mean(abs(y)**2))*0.5)
db=lambda y,yh,idx:10*np.log10(np.sum(abs(y[idx]-yh)**2)/np.sum(abs(y[idx])**2))
def l2fit(Bd,tr,te,y,kind):
    if kind=='add':
        A=np.hstack([Bd['g0'],Bd['g1']]); th=n.ridge(A[tr],y[tr],1e-9); return A[te]@th
    h,c=n.hammer(Bd['T'][tr],y[tr]); return np.einsum('nmk,m,k->n',Bd['T'][te],h,c)
def inner_choice(Bd,tr,y):
    k=len(tr)//2; a,b=tr[:k],tr[k:]; s={'add':0.0,'ham':0.0}
    for fit,val in ((a,b),(b,a)):
        for kind in s: s[kind]+=db(y,l2fit(Bd,fit,val,y,kind),val)
    return min(s,key=s.get)
def bnm(y,yh,te,fs,B99):
    nper=min(256,len(y[te])//4); lo,hi=B99/2,1.5*B99
    return 10*np.log10(n.bandpow(y[te]-yh,fs,lo,hi,nper)/n.bandpow(y[te],fs,lo,hi,nper))
def run(x,y,fs,folds,circ,st):
    Bd=n.build(x,circ); B99=n.bands(x,fs)
    for te,tr in folds:
        o=n.predict_models(Bd,tr,te,y)
        for k,lab in (('M0','M0'),('M1a','add'),('M1H','ham'),('M2','M2')):
            st[lab].append(db(y,o[k][0],te)); st['b_'+lab].append(bnm(y,o[k][0],te,fs,B99))
        ch=inner_choice(Bd,tr,y); st['choice'].append(1.0 if ch=='ham' else 0.0)
        st['nest'].append(st[ch][-1]); st['b_nest'].append(st['b_'+ch][-1])
res={}
for c in 'BD':
    st={k:[] for k in ('M0','add','ham','M2','nest','choice','b_M0','b_add','b_ham','b_M2','b_nest')}
    if c=='B':
        for i,q in zip((1,2,3),('QPSK','16QAM','64QAM')):
            m=sio.loadmat(D+f'WfrmB{i}_D-Band_GaN_CrossLink_{q}_1GBd_aligned.mat',squeeze_me=True)
            X,Y,Ts=np.asarray(m['X']),np.asarray(m['Y']),float(m['Ts'])
            for inst in (5,20,35):
                x,y=norm(X[inst*3000:(inst+1)*3000],Y[inst*3000:(inst+1)*3000]); run(x,y,1/Ts,n.folds_period(3000),True,st)
    else:
        nm={1:'WfrmD1_H-Band_InGaAs_TimeDomain_QPSK_1GBd6',2:'WfrmD2_H-Band_InGaAs_TimeDomain_16QAM_1GBd6',3:'WfrmD3_H-Band_InGaAs_TimeDomain_64QAM_1GBd6'}
        for i in (1,2,3):
            m=sio.loadmat(D+nm[i]+'.mat',squeeze_me=True); X,Y,Ts=np.asarray(m['X']),np.asarray(m['Y']),float(m['Ts'])
            x,y=norm(X,Y); run(x,y,1/Ts,n.folds_block(len(x),10,40),False,st)
    st={k:np.array(v) for k,v in st.items()}; res[c]={k:v.tolist() for k,v in st.items()}
    ms=lambda d:'%.3f±%.3f'%(d.mean(),d.std(ddof=1))
    print(c,'n=%d hamm %.0f%%'%(len(st['M0']),100*st['choice'].mean()))
    print('  means I %.2f add %.2f ham %.2f III %.2f'%(st['M0'].mean(),st['add'].mean(),st['ham'].mean(),st['M2'].mean()))
    for lab in ('ham','nest'):
        print('  %-4s dLD %s dNM %s dNMband %s  nestL2mean %.2f'%(lab,ms(st['M0']-st[lab]),ms(st[lab]-st['M2']),ms(st['b_'+lab]-st['b_M2']),st[lab].mean()))
json.dump(res,open('nest_bd.json','w'))
