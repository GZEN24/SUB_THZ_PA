import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
os.chdir(REVISION)   # these scripts read/write their JSON files in the working directory
import sys, json, numpy as np

import nested3 as n
from common import load, periods
O=os.path.join(str(REVISION), 'Figures') + os.sep
f2=lambda v,d=2:('$%s$'%('%.*f'%(d,v)).replace('-','{-}')) if v<0 else '$%.*f$'%(d,v)
# ---------------- Appendix F: nested Level-II selection
r=np.load('w1_rows.npz')
Q=['A','B','C','D']
def rule(d): return d.mean()>1.5 and d.mean()>d.std(ddof=1)
lines=[]
for c in Q:
    M0,M2,add,ham,nest,ch=[r[f'{c}_{k}'] for k in ('M0','M2','add','ham','nest','choice')]
    def row(lab):
        d01=M0-lab; d12=lab-M2; lvl='III' if rule(d12) else ('II' if rule(d01) else 'I')
        return d01,d12,lvl
    a=row(ham); b=row(nest)
    nm={'A':'A 134 GHz, 7 GBd','B':'B 134 GHz, 1 GBd','C':'C 280 GHz, 1 GBd','D':'D 309 GHz, 1.6 GBd'}[c]
    lines.append(f"{nm} & {100*ch.mean():.0f}\\% & ${a[0].mean():.2f}\\pm{a[0].std(ddof=1):.2f}$ & ${a[1].mean():.2f}\\pm{a[1].std(ddof=1):.2f}$ & {a[2]} & ${b[0].mean():.2f}\\pm{b[0].std(ddof=1):.2f}$ & ${b[1].mean():.2f}\\pm{b[1].std(ddof=1):.2f}$ & {b[2]}\\\\")
    print(c,lines[-1])
open(O+'tab_selnest.tex','w').write("\\begin{tabular}{lrrrcrrc}\\toprule\n & & \\multicolumn{3}{c}{Table~\\ref{tab:nested} (selected on the evaluation folds)} & \\multicolumn{3}{c}{Selected inside the training rows}\\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nCond. & Hamm.\\ chosen & $\\Delta_{\\LD}$ & $\\Delta_{\\NM}$ & Level & $\\Delta_{\\LD}$ & $\\Delta_{\\NM}$ & Level\\\\\\midrule\n"+"\n".join(lines)+"\n\\bottomrule\\end{tabular}\n")
# ---------------- Appendix G: learning curves + ridge
w=json.load(open('w2_res.json')); N=[300,500,750,1000,1500]
L=[]
for c in 'ABC':
    d=[np.mean(w[c]['LC'][str(k)]['M1H'])-np.mean(w[c]['LC'][str(k)]['M2']) for k in N]
    nm={'A':'A 134 GHz, 7 GBd','B':'B 134 GHz, 1 GBd','C':'C 280 GHz, 1 GBd'}[c]
    L.append(nm+' & '+' & '.join(f2(v) for v in d)+f' & ${d[-1]-d[-2]:.2f}$\\\\')
    print(c,[round(v,2) for v in d],round(d[-1]-d[-2],2))
open(O+'tab_lcAC.tex','w').write("\\begin{tabular}{lrrrrrr}\\toprule\nCond. & $N=300$ & 500 & 750 & 1000 & 1500 & $\\Delta_{\\NM}(1500){-}\\Delta_{\\NM}(1000)$\\\\\\midrule\n"+"\n".join(L)+"\n\\bottomrule\\end{tabular}\n")
LAMS=['1e-09','1e-07','1e-05','0.0001','0.001','0.01']
R=[]
for c in 'ABC':
    m2=[np.mean(w[c]['SW'][l]['M2']) for l in LAMS]; ma=[np.mean(w[c]['SW'][l]['M1a']) for l in LAMS]
    mh=np.mean(w[c]['LC']['1500']['M1H']); k=int(np.argmin(m2))
    nm={'A':'A','B':'B','C':'C'}[c]
    R.append(f"{nm} & {f2(m2[0])} & $10^{{{int(round(np.log10(float(LAMS[k]))))}}}$ & {f2(m2[k])} & ${m2[0]-m2[k]:.2f}$ & ${mh-m2[k]:.2f}$ & ${ma[k]-m2[k]:.2f}$\\\\")
    print(c,'best lam',LAMS[k],'III',round(m2[k],2),'impr',round(m2[0]-m2[k],2),'dNM vs default Hamm',round(mh-m2[k],2),'add->III matched',round(ma[k]-m2[k],2), 'sweep add-III',[round(a-b,2) for a,b in zip(ma,m2)])
open(O+'tab_ridge.tex','w').write("\\begin{tabular}{lrrrrrr}\\toprule\nCond. & III, default & best $\\lambda_{\\rm rel}$ & III, best & gain & $\\Delta_{\\NM}$ vs.\\ Hamm. & $\\Delta_{\\NM}$ vs.\\ add.\\\\\\midrule\n"+"\n".join(R)+"\n\\bottomrule\\end{tabular}\n")
# ---------------- Appendix H: fixed set on unseen modulation
w4=json.load(open('w4_res.json')); T=[]
mods=('QPSK','16QAM','64QAM'); gains={}
for c in 'ABC':
    for te in mods:
        o=w4[c][te]; mean=lambda k:np.mean([x[k] for x in o])
        M0,Ma,Mh,M2=mean('M0'),mean('M1a'),mean('M1H'),mean('M2')
        gains[(c,te)]=(M0-Mh,Mh-M2,M0-Ma,Ma-M2)
        T.append(f"{c} & {te} & {f2(M0)} & {f2(Ma)} & {f2(Mh)} & {f2(M2)} & ${M0-Mh:.2f}$ & ${Mh-M2:.2f}$ & ${mean('drive_dB_vs_train'):+.2f}$\\\\".replace('+','{+}').replace('-','{-}') if False else
                 f"{c} & {te} & {f2(M0)} & {f2(Ma)} & {f2(Mh)} & {f2(M2)} & ${M0-Mh:.2f}$ & ${Mh-M2:.2f}$ & {f2(mean('drive_dB_vs_train'))}\\\\")
    T.append('\\midrule' if c!='C' else '')
print('fixed-set gains (LD_H,NM_H,LD_add,NM_add):'); [print(k,[round(x,2) for x in v]) for k,v in gains.items()]
open(O+'tab_fixed.tex','w').write("\\begin{tabular}{llrrrrrrr}\\toprule\nCond. & Test mod. & I & II (add.) & II (Hamm.) & III & $\\Delta_{\\LD}$ & $\\Delta_{\\NM}$ & Drive vs.\\ train (dB)\\\\\\midrule\n"+"\n".join(t for t in T if t!='')+"\n\\bottomrule\\end{tabular}\n")
# ---------------- coefficients table (documented configuration) + round-trip check
def cx(z): return complex(z[0],z[1])
def fmt(z):
    def s(v):
        t='%.4g'%v
        if 'e' in t:
            m,e=t.split('e'); t=m+r'\!\times\!10^{%d}'%int(e)
        return t.replace('-','{-}') if not t.startswith('{') else t
    re,im=z.real,z.imag
    return '$%s%s%sj$'%(s(re),'{-}' if im<0 else '{+}',s(abs(im)))
co={c:json.load(open(f'coef_{c}.json')) for c in 'ABC'}
rows=[]
for k,p in enumerate((1,3,5,7)):
    rows.append(f"$c_{p}$ & {fmt(cx(co['A']['c_hammerstein'][k]))} & {fmt(cx(co['B']['level1'][k]))} & {fmt(cx(co['C']['c_hammerstein'][k]))}\\\\")
rows.append('\\midrule')
for i,m in enumerate(range(-3,9)):
    if m==0: continue
    rows.append(f"$h_{{{m}}}$ & {fmt(cx(co['A']['h_hammerstein'][i]))} & -- & {fmt(cx(co['C']['h_hammerstein'][i]))}\\\\")
rows.append('\\midrule')
rows.append(f"$s_x$ & ${co['A']['sx']:.4f}$ & ${co['B']['sx']:.4f}$ & ${co['C']['sx']:.4f}$\\\\")
rows.append(f"$s_y$ & ${co['A']['sy']:.4f}$ & ${co['B']['sy']:.4f}$ & ${co['C']['sy']:.4f}$\\\\")
rows.append(f"$20\\log_{{10}}(s_x/s_y)$ (dB) & ${20*np.log10(co['A']['sx']/co['A']['sy']):.2f}$ & ${20*np.log10(co['B']['sx']/co['B']['sy']):.2f}$ & ${20*np.log10(co['C']['sx']/co['C']['sy']):.2f}$\\\\")
open(O+'tab_coef.tex','w').write("\\begin{tabular}{lccc}\\toprule\n & A (Level II, Hamm.) & B (Level I) & C (Level II, Hamm.)\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
# round trip: rebuild prediction from the 4-sig-digit coefficients, 64QAM, instance 20
n.W=list(range(-3,9)); Qd={'A':('D-Band_GaN','7GBd'),'B':('D-Band_GaN','1GBd'),'C':('H-Band_InGaAs','1GBd')}
rt={}
for c in 'ABC':
    X,Y,Ts,fc=load(f'Wfrm{c}3_{Qd[c][0]}_CrossLink_64QAM_{Qd[c][1]}_aligned.mat'); xs,ys=periods(X,Y)
    x=xs[20]*co[c]['sx']; y=ys[20]*co[c]['sy']; B=n.build(x,True)
    rd=lambda z:complex(float('%.4g'%z[0]),float('%.4g'%z[1]))
    if c=='B':
        cc=np.array([rd(z) for z in co[c]['level1']]); yh=B['g0']@cc
    else:
        cc=np.array([rd(z) for z in co[c]['c_hammerstein']]); hh=np.array([rd(z) for z in co[c]['h_hammerstein']])
        yh=np.einsum('nmk,m,k->n',B['T'],hh,cc)
    nm=10*np.log10(np.sum(abs(y-yh)**2)/np.sum(abs(y)**2))
    o=w4[c]['64QAM'][0]; ref=o['M0'] if c=='B' else o['M1H']
    rt[c]=(nm,ref); print('round-trip',c,'NMSE from printed coefficients %.3f vs stored %.3f'%(nm,ref))
