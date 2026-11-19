from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Fig. S2: ten-year delay of envelope or AC measures (R2-delay, redrawn from <results_root>/delay/dl_original.py).
# Input: delay_asia_annual.csv (<results_root>/delay; envelope delay approximated in delay.py).
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
exec(open(HERE+'/fig34.py').read().split('def fig3')[0])
S_=DELAY
A=pd.read_csv(S_+'delay_asia_annual.csv')
A.loc[A.scen=='Current Policies','tot_NDC']=A.loc[A.scen=='Current Policies','tot_CP']   # CP evaluated with G-CP
SCC={'Pledge':'#2f6db5','Pledge+':'#2a9d8f','Maximum Feasible':'#7a4fa0'}
V=[('envelope +10 yr','#8c5a3c','--','Envelope +10 yr'),('AC +10 yr','#e08a1e','--','AC +10 yr'),('both +10 yr','#c0392b',':','Both +10 yr')]
S=list(SCC); cp=A[A.scen=='Current Policies']
rows=[]
for s in S:
    o=A[(A.scen==s)&(A.variant=='on time')&(A.year>=2022)]
    for v,_,_,lab in V:
        d=A[(A.scen==s)&(A.variant==v)&(A.year>=2022)]
        f=lambda col,Y: (d[d.year<=Y][col].sum()-o[o.year<=Y][col].sum())/1e3
        rows.append(dict(scenario=s,variant=lab,extra_PWh_2100=f('TWh',2100),extra_Gt_2050=f('tot_NDC',2050),extra_Gt_2100=f('tot_NDC',2100)))
R=pd.DataFrame(rows); R.to_csv('FigS_delay_data.csv',index=False)
fig=plt.figure(figsize=(W,6.6)); gs=fig.add_gridspec(2,3,hspace=0.32,wspace=0.12,left=0.13,right=0.98,top=0.92,bottom=0.4)
gb=fig.add_gridspec(1,3,wspace=0.55,left=0.13,right=0.98,top=0.31,bottom=0.07)
L=iter('abcdefghi')
for r,(col,yl,ym) in enumerate([('TWh','Cooling electricity\n(TWh yr$^{-1}$)',1600),('tot_NDC','Emissions\n(Mt CO$_2$-eq yr$^{-1}$)',660)]):
    for j,s in enumerate(S):
        a=fig.add_subplot(gs[r,j])
        a.plot(cp.year,cp[col],color='#9a9993',lw=1)
        for v,c,ls,_ in V:
            d=A[(A.scen==s)&(A.variant==v)]; a.plot(d.year,d[col],color=c,ls=ls,lw=1.1)
        d=A[(A.scen==s)&(A.variant=='on time')]; a.plot(d.year,d[col],color=SCC[s],lw=1.8)
        a.set_xlim(2022,2100); a.set_ylim(0,ym); a.set_xticks([2030,2060,2090])
        if r==0: a.set_title(s,fontsize=8,color=SCC[s],fontweight='bold',pad=6)
        if j==0: a.set_ylabel(yl,fontsize=7.5)
        else: a.set_yticklabels([])
        a.text(-0.04,1.03,next(L),transform=a.transAxes,fontweight='bold',fontsize=9,va='bottom',ha='right')
for k,(col,yl) in enumerate([('extra_PWh_2100','Extra electricity,\n2022–2100 (PWh)'),('extra_Gt_2050','Extra emissions,\n2022–2050 (Gt CO$_2$-eq)'),('extra_Gt_2100','Extra emissions,\n2022–2100 (Gt CO$_2$-eq)')]):
    a=fig.add_subplot(gb[0,k]); w=0.26
    for i,(v,c,_,lab) in enumerate(V):
        y=R[R.variant==lab].set_index('scenario').loc[S,col]; x=np.arange(3)+(i-1)*w
        a.bar(x,y,width=w,color=c,lw=0)
        for xx,yy in zip(x,y): a.text(xx,yy+0.02*R[col].max(),f'{yy:.1f}',ha='center',fontsize=5.2)
    a.set_xticks(range(3)); a.set_xticklabels(['Pledge','Pledge+','Max.\nFeasible'],fontsize=6); a.grid(axis='x',visible=False)
    a.set_ylim(0,R[col].max()*1.18); a.set_ylabel(yl,fontsize=7)
    a.text(-0.04,1.03,next(L),transform=a.transAxes,fontweight='bold',fontsize=9,va='bottom',ha='right')
h=[Line2D([],[],color='#9a9993',lw=1,label='Current Policies'),Line2D([],[],color='#444',lw=1.8,label='On time')]+[Line2D([],[],color=c,ls=ls,lw=1.2,label=lab) for _,c,ls,lab in V]
fig.legend(handles=h,ncol=5,loc='upper center',bbox_to_anchor=(0.54,1.0),fontsize=6.5,handlelength=2.2,columnspacing=1)
fig.savefig('FigS_delay.png',dpi=300); plt.close(fig)
print(R.round(2))
