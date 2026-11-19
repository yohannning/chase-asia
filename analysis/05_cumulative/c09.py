import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('cumulative')
from _style import *
import pandas as pd, numpy as np
from matplotlib.patches import Patch
U=RES+'/'
DA=pd.read_csv(U+'delay/delay_asia_annual.csv')
SS3=['Pledge','Pledge+','Maximum Feasible']
V=[('on time',None),('envelope +10 yr','#8c5a3c'),('AC +10 yr','#e08a1e'),('both +10 yr','#c0392b')]
cp=DA[DA.scen=='Current Policies']
rows=[]
for end in [2050,2100]:
    m=lambda q:q[(q.year>=2022)&(q.year<=end)]
    c=m(cp)
    for sc in SS3:
        for v,_ in V:
            d=m(DA[(DA.scen==sc)&(DA.variant==v)])
            rows.append(dict(end=end,scen=sc,variant=v,PWh=d.TWh.sum()/1e3,Gt_NDC=d.tot_NDC.sum()/1e3,Gt_CP=d.tot_CP.sum()/1e3,
              cp_PWh=c.TWh.sum()/1e3,cp_Gt_NDC=c.tot_NDC.sum()/1e3,cp_Gt_CP=c.tot_CP.sum()/1e3))
R=pd.DataFrame(rows)
for k in ['PWh','Gt_NDC','Gt_CP']: R[f'pct_{k}']=100*(R[k]/R['cp_'+k]-1)
R.round(3).to_csv('C-09_delay_vs_CP_cumulative.csv',index=False)
fig,axs=plt.subplots(2,3,figsize=(14,8),sharey='col')
for r,end in enumerate([2050,2100]):
    for a,(k,yl) in zip(axs[r],[('PWh','Cooling electricity'),('Gt_NDC','Emissions, NDC grid'),('Gt_CP','Emissions, current-policies grid')]):
        w=0.2; xs=np.arange(3)
        for i,(v,c) in enumerate(V):
            y_=R[(R.end==end)&(R.variant==v)].set_index('scen').loc[SS3,f'pct_{k}']
            cols=[SCC[s] for s in SS3] if c is None else c
            a.bar(xs+(i-1.5)*w,y_,w,color=cols,edgecolor='white')
            for xx,yy in zip(xs+(i-1.5)*w,y_): a.text(xx,yy-1,f'{yy:.0f}',ha='center',va='top',fontsize=6.5)
        cpv=R[(R.end==end)]['cp_'+k].iloc[0]
        a.set_title(f'{yl}, 2022–{end}\n(Current Policies = {cpv:.1f} {"PWh" if k=="PWh" else "Gt"})',fontsize=9.5,fontweight='bold')
        a.axhline(0,color=INK2,lw=0.8); a.set_xticks(xs); a.set_xticklabels(SS3,fontsize=8.5); a.grid(axis='x',visible=False)
    axs[r][0].set_ylabel('Cumulative change vs Current Policies (%)')
for a in axs.flat: a.set_ylim(top=3)
fig.legend(handles=[Patch(color=SCC['Pledge'],label='Scenario as defined (Pledge / Pledge+ / Maximum Feasible colours)')]+[Patch(color=c,label=v) for v,c in V[1:]],ncol=4,fontsize=8.5,loc='lower center',bbox_to_anchor=(0.5,-0.04))
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig('C-09_delay_vs_CP_cumulative.png',dpi=170,bbox_inches='tight')
print(R[['end','scen','variant','PWh','Gt_NDC','pct_PWh','pct_Gt_NDC','pct_Gt_CP']].round(1).to_string())
