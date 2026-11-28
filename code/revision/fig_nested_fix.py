import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from config import DATA_ROOT, DARUS_5816, DARUS_5127, REF, RESULTS, REVISION  # noqa: F401
# Regenerates Fig. A1 (fig_nested.pdf) from table_nested.json; same style as make_figs.py, group labels moved above the axes.
import json, numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
TAB=json.load(open(sys.argv[1])); OUT=sys.argv[2]
plt.rcParams.update({'font.size':8,'font.family':'serif','axes.grid':True,'grid.alpha':.3,'figure.dpi':150,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.02})
COL={'M0':'#777777','M1a':'#0072B2','M1H':'#009E73','M2':'#D55E00'}
HATCH={'M0':'','M1a':'///','M1H':'\\\\\\','M2':'xx'}
NAME={'M0':'Static nonlinear','M1a':'Static + linear dyn.','M1H':'Hammerstein','M2':'Nonlinear memory'}
TIERS=['M0','M1a','M1H','M2']
fig,ax=plt.subplots(figsize=(7.2,2.9))
labs=list(TAB); x=np.arange(len(labs)); w=.2
for i,t in enumerate(TIERS):
    ax.bar(x+(i-1.5)*w,[TAB[l][t] for l in labs],w,label=NAME[t],color=COL[t],hatch=HATCH[t],edgecolor='black',linewidth=.25)
ax.set_xticks(x); ax.set_xticklabels(['A\n134 GHz\n7 GBd','B\n134 GHz\n1 GBd','C\n280 GHz\n1 GBd','D\n309 GHz\n1.6 GBd','Brno\n100SC','Brno\n200SC','Brno\n320SC','OpenDPD\nAPA','OpenDPD\nAPA-b'],fontsize=8)
ax.set_ylabel('held-out NMSE (dB)'); ax.set_ylim(-40,0)
ax.axvline(3.5,color='k',lw=.6,ls=':')
# group labels above the plotting area (axes-fraction y), so they cannot overlap the bars that hang from 0 dB
ax.text(1.5,1.04,'sub-THz (this work)',ha='center',va='bottom',fontsize=8,transform=ax.get_xaxis_transform())
ax.text(6.0,1.04,'cross-class context',ha='center',va='bottom',fontsize=8,transform=ax.get_xaxis_transform())
h,l=ax.get_legend_handles_labels()
fig.tight_layout(rect=(0,.27,1,.94)); fig.subplots_adjust(bottom=.27)
fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False,fontsize=8,columnspacing=1.1,handlelength=1.6,borderaxespad=0)
fig.savefig(OUT); plt.close(fig)
