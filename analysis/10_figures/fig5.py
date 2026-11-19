from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
import sys, os; sys.path.insert(0,CUMCODE); _cwd=os.getcwd()
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import wfmod as W; import matplotlib.pyplot as plt
os.chdir(_cwd)  # wfmod switches to results_root/cumulative on import
from matplotlib.patches import Patch
D=None
plt.rcParams.update({'font.size':8,'xtick.labelsize':7,'ytick.labelsize':7.5,'axes.labelsize':8,'axes.linewidth':0.6})
SA=pd.read_csv(ACC+'steps_all.csv'); GA=pd.read_csv(HUM+'growth_cf2020_ID_all.csv')
y=2050; W.S=SA[SA.year==y].drop(columns='year'); W.GG=GA[GA.year==y].drop(columns=['iso3','year']).sum(); W.Y='2050'
SHORT={'2022':'2022','Socioeconomic\ngrowth':'Socio-\neconomic','Climate:\nsensible load':'Climate:\nsensible','Climate: latent\nload (humidity)':'Climate:\nlatent',
 '2050\nwithout measures':'No Action','AC efficiency\n(1%/yr)':'AC efficiency','Envelope\n(codes in force)':'Envelope','Refrigerant\n(Kigali)':'Refrigerant',
 '2050\nCurrent Policies':'Current\nPolicies','Envelope':'Envelope','AC\nefficiency':'AC efficiency','Refrigerant':'Refrigerant','Set-point':'Set-point',
 '2050\nPledge':'Pledge','2050\nPledge\n+ access':'Pledge\n(Access)','Wider access\n(100% of\nexposed)':'Access',
 'Grid:\ncurrent policies':'G-CP','Grid:\nNDC':'G-NDC','2050 Pledge\nNDC grid':'Pledge\n(NDC)','Grid:\nnet zero':'G-NZ','2050 Pledge\nnet-zero grid':'Pledge\n(NZ)'}
def draw(a,items,fs=6.2):
    cur=0; ymax=max(i[2]+i[3] for i in items if i[0]=='tot')
    for j,it in enumerate(items):
        if it[0]=='tot':
            a.bar(j,it[2],color=W.GI,width=0.72,lw=0); a.bar(j,it[3],bottom=it[2],color=W.GD,width=0.72,lw=0); cur=it[2]+it[3]
            a.text(j,cur+ymax*0.015,f'{cur:.0f}',ha='center',fontsize=fs,fontweight='bold')
        else:
            vi,vd,col=it[2],it[3],it[4]; v=vi+vd
            a.bar(j,vi,bottom=cur,color=col,width=0.72,lw=0); a.bar(j,vd,bottom=cur+vi,color=W.light(col),width=0.72,lw=0)
            a.text(j,max(cur,cur+v)+ymax*0.015,f'{v:+.0f}',ha='center',fontsize=fs-0.4,color=col); cur+=v
    a.axhline(0.32*W.T22,color=W.INK2,lw=0.8,ls='--'); a.text(9.45,0.32*W.T22-ymax*0.05,'Pledge target',ha='left',fontsize=fs,color=W.INK2)
    labs=[SHORT.get(i[1],i[1]) for i in items]
    a.set_xticks(range(len(items))); a.set_xticklabels(labs,fontsize=6.3,rotation=90)
    for t,i in zip(a.get_xticklabels(),items):
        if i[0]=='tot': t.set_fontweight('bold')
    a.grid(axis='x',visible=False); a.set_xlim(-0.6,len(items)-0.4); a.set_ylim(0,ymax*1.12)
    return [SHORT.get(i[1],i[1]) for i in items]
fig,axs=plt.subplots(2,1,figsize=(5.4,6.6),gridspec_kw=dict(hspace=0.5))
for a,acc,l in zip(axs,[False,True],'ab'):
    it=W.chain(acc,'Pledge',True); print([ (i[1].replace(chr(10),' '),round(i[2]+i[3])) for i in it])
    draw(a,it); a.set_ylabel('Emissions (Mt CO$_2$-eq yr$^{-1}$)'); a.set_title(l,loc='left',fontweight='bold',fontsize=9)
h=[Patch(color=W.GI,label='Indirect'),Patch(color=W.GD,label='Direct (lighter shade in steps)'),Patch(color=W.RED,label='Socioeconomic'),Patch(color=W.CLM,label='Climate: sensible'),Patch(color='#c77dab',label='Climate: latent'),Patch(color=W.BLUE,label='Current Policies'),Patch(color=W.GREEN,label='Pledge'),Patch(color=W.ACC,label='Access'),Patch(color=W.ORG,label='Grid')]
fig.legend(handles=h,ncol=3,loc='lower center',bbox_to_anchor=(0.5,0.0),fontsize=6.8,handlelength=1,columnspacing=1)
fig.subplots_adjust(left=0.12,right=0.98,top=0.97,bottom=0.2)
fig.savefig('Fig5_waterfall.png',dpi=300)
