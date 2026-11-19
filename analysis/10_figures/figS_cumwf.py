from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Figs. S11-S12: cumulative-emission waterfalls with and without expanded access (C-05, C-05b, C-10b).
# Input: <results_root>/cumulative/C-05_C-10_cumulative_waterfall.csv (analysis/05_cumulative/cumwf.py).
import pandas as pd, numpy as np, matplotlib, re
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.patches import Patch
exec(open(HERE+'/fig34.py').read().split('def fig3')[0])
D_=CUM
C=pd.read_csv(D_+'C-05_C-10_cumulative_waterfall.csv')
GI,GD='#5f5e5a','#bdbcb7'
def color(l):
    if l.startswith('Socio'): return '#c0392b'
    if l.startswith('Climate: sensible'): return '#8e2a5a'
    if l.startswith('Climate: latent'): return '#c77dab'
    if 'Kigali' in l or 'codes in force' in l or '1%/yr' in l: return '#2e86c1'
    if l.startswith('Grid'): return '#e08a1e'
    if 'access' in l.lower(): return '#8c5a3c'
    return '#3a9e4f'
def light(c,f=0.5):
    r=np.array(mc.to_rgb(c)); return tuple(r+(1-r)*f)
REN=[(r'^2022 level held$','2022 level held'),(r'2022–\d+ cumulative without measures','No Action'),(r'2022–\d+ cumulative Current Policies','Current Policies'),
     (r'2022–\d+ cumulative Pledge \+ access','Pledge + access'),(r'2022–\d+ cumulative Pledge NDC grid','Pledge, G-NDC'),(r'2022–\d+ cumulative Pledge net-zero grid','Pledge, G-NZ'),(r'2022–\d+ cumulative (.+) \+ access',r'\1 + access'),
     (r'2022–\d+ cumulative (Pledge\+?|Maximum Feasible)$',r'\1'),(r'2022–\d+ cumulative PA NDC','Pledge + access, G-NDC'),(r'2022–\d+ cumulative PA NZ','Pledge + access, G-NZ'),(r'^NDC grid$','With G-NDC'),(r'^Net-zero grid$','With G-NZ'),
     (r'^Grid: current policies$','G-CP'),(r'^Grid: NDC$','G-NDC'),(r'^Grid: net zero$','G-NZ'),(r'Wider access.*','Expanded access'),
     (r'AC efficiency \(1%/yr\)','AC efficiency (CP)'),(r'Envelope \(codes in force\)','Envelope (CP)'),(r'Refrigerant \(Kigali\)','Refrigerant (CP)'),
     (r'Climate: latent load \(humidity\)','Climate: latent load')]
def lab(l):
    for a,b in REN: l=re.sub(a,b,l)
    return l
def draw(ax,z,ylabels=True):
    cur=0; n=len(z); xmax=(z[z.kind=='tot'].ind+z[z.kind=='tot'].dir).max()
    for j,(_,r) in enumerate(z.iterrows()):
        y=n-1-j
        if r.kind=='tot':
            ax.barh(y,r.ind,color=GI,height=0.7,lw=0); ax.barh(y,r.dir,left=r.ind,color=GD,height=0.7,lw=0); cur=r.ind+r.dir
            ax.text(cur+xmax*0.015,y,f'{cur:.1f}',va='center',fontsize=5.6,fontweight='bold')
        else:
            c=color(r.label); v=r.ind+r.dir
            ax.barh(y,r.ind,left=cur,color=c,height=0.7,lw=0); ax.barh(y,r.dir,left=cur+r.ind,color=light(c),height=0.7,lw=0)
            ax.text(max(cur,cur+v)+xmax*0.015,y,f'{v:+.1f}',va='center',fontsize=5.4,color=c); cur+=v
    ax.set_yticks(range(n)); ax.set_yticklabels([lab(l) for l in z.label][::-1] if ylabels else [],fontsize=6)
    if ylabels:
        for t,k in zip(ax.get_yticklabels(),list(z.kind)[::-1]):
            if k=='tot': t.set_fontweight('bold')
    ax.grid(axis='y',visible=False); ax.set_ylim(-0.6,n-0.4); ax.set_xlim(0,xmax*1.22); ax.tick_params(axis='x',labelsize=6.5)
leg=[Patch(color=GI,label='Indirect'),Patch(color=GD,label='Direct'),Patch(color='#c0392b',label='Socioeconomic growth'),Patch(color='#8e2a5a',label='Climate'),
     Patch(color='#2e86c1',label='Current Policies measures'),Patch(color='#3a9e4f',label='Scenario measures'),Patch(color='#8c5a3c',label='Expanded access'),Patch(color='#e08a1e',label='Electricity supply')]
# S11: Pledge chain without (C-05) and with (C-05b) expanded access
fig,axs=plt.subplots(2,2,figsize=(W,6.2),gridspec_kw=dict(height_ratios=[18,19])); fig.subplots_adjust(left=0.27,right=0.98,top=0.9,bottom=0.07,hspace=0.25,wspace=0.08)
out=[]
for i,(f,t) in enumerate([('C-05','Without access'),('C-05b','With access')]):
    for j,end in enumerate([2050,2100]):
        z=C[(C.fig==f)&(C.end==end)].reset_index(drop=True); out.append(z)
        if f=='C-05b': z=z.assign(label=z.label.str.replace('cumulative Pledge NDC grid','cumulative PA NDC').str.replace('cumulative Pledge net-zero grid','cumulative PA NZ'))
        draw(axs[i,j],z,ylabels=(j==0))
        axs[i,j].set_title(f'{"abcd"[i*2+j]}  {t}, 2022–{end}',loc='left',fontsize=7,fontweight='bold',pad=3)
    ax_=axs[i,1]; ax_.set_xlim(0,max(axs[i,1].get_xlim()[1],axs[i,1].get_xlim()[1]))
for a in axs[1]: a.set_xlabel('Cumulative emissions (Gt CO$_2$-eq)',fontsize=6.8)
fig.legend(handles=leg,ncol=4,loc='upper center',bbox_to_anchor=(0.6,1.0),fontsize=6,handlelength=1)
fig.savefig('FigS_cumwf_pledge.png',dpi=300); plt.close(fig)
pd.concat(out).to_csv('FigS_cumwf_pledge_data.csv',index=False)
# S12: by scenario with expanded access (C-10b)
SC=['Pledge','Pledge+','Maximum Feasible']
fig,axs=plt.subplots(3,2,figsize=(W,6.6)); fig.subplots_adjust(left=0.24,right=0.98,top=0.91,bottom=0.07,hspace=0.32,wspace=0.06)
out=[]
for i,s in enumerate(SC):
    for j,end in enumerate([2050,2100]):
        z=C[(C.fig=='C-10b')&(C.end==end)&(C.scen==s)].reset_index(drop=True); out.append(z)
        z=z.assign(label=z.label.str.replace(r'cumulative (Pledge\+?|Maximum Feasible) \+ access','cumulative X + access',regex=True))
        z=z.assign(label=z.label.str.replace('X + access','Scenario + access'))
        draw(axs[i,j],z,ylabels=(j==0))
        axs[i,j].set_title(f'{"abcdef"[i*2+j]}  {s}, 2022–{end}',loc='left',fontsize=7,fontweight='bold',pad=3)
for a in axs[2]: a.set_xlabel('Cumulative emissions (Gt CO$_2$-eq)',fontsize=6.8)
fig.legend(handles=[leg[0],leg[1],leg[5],leg[6],leg[7]],ncol=5,loc='upper center',bbox_to_anchor=(0.58,1.0),fontsize=6,handlelength=1)
fig.savefig('FigS_cumwf_scen_access.png',dpi=300); plt.close(fig)
pd.concat(out).to_csv('FigS_cumwf_scen_access_data.csv',index=False)
