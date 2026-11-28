import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
# Regenerates Fig. A6 (fig_lc_AC.pdf) from w2_res.json with embeddable TrueType fonts (pdf.fonttype 42).
import json, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=json.load(open(sys.argv[1])); OUT=sys.argv[2]
plt.rcParams.update({'font.size':8.5,'font.family':'serif','axes.grid':True,'grid.alpha':.25,'pdf.fonttype':42,'ps.fonttype':42,
  'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','savefig.pad_inches':.02})
cond=[('A','A 134 GHz, 7 GBd','#1f4e79','o'),('B','B 134 GHz, 1 GBd','#c55a11','s'),('C','C 280 GHz, 1 GBd','#548235','^')]
Ns=['300','500','750','1000','1500']; x=[int(n) for n in Ns]
fig,(a,b)=plt.subplots(1,2,figsize=(7.3,2.8))
for k,lab,c,m in cond:
    LC=d[k]['LC']
    h=np.array([np.mean(LC[n]['M1H']) for n in Ns]); l3=np.array([np.mean(LC[n]['M2']) for n in Ns])
    a.plot(x,l3,'-',marker=m,color=c,ms=4,lw=1.2); a.plot(x,h,'--',color=c,lw=1.1)
    g=np.array([np.array(LC[n]['M1H'])-np.array(LC[n]['M2']) for n in Ns])
    b.errorbar(x,g.mean(1),yerr=g.std(1,ddof=1),marker=m,color=c,ms=4,lw=1.2,capsize=2,label=lab)
a.set_xticks(x); a.set_xlabel('Training rows $N$'); a.set_ylabel('Held-out NMSE (dB)'); a.set_title('(a) Level III (solid), Hammerstein (dashed)',fontsize=8.5)
b.set_xticks(x); b.set_xlabel('Training rows $N$'); b.set_ylabel(r'$\Delta_{\mathrm{NM}}$ (dB)'); b.set_title('(b) Gain of nonlinear memory',fontsize=8.5)
b.axhline(1.5,color='k',lw=.9,ls=':'); b.text(300,1.62,'1.5-dB rule',fontsize=8); b.axhline(0,color='gray',lw=.6); b.set_ylim(-5.6,2.1)
b.legend(frameon=False,loc='lower right',fontsize=8)
fig.tight_layout(); fig.savefig(OUT)
