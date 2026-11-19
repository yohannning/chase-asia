import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('cumulative')
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
INK='#0b0b0b'; INK2='#52514e'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':INK2,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e5e1','grid.linewidth':0.6,'axes.axisbelow':True,'legend.frameon':False})
CLM='#8e2a5a'; GI='#5f5e5a'; GD='#bdbcb7'; RED='#c0392b'; BLUE='#2e86c1'; GREEN='#3a9e4f'; ORG='#e08a1e'; ACC='#8c5a3c'

I22,D22=440.2,150.9; T22=I22+D22
G={'pop':53.4,'fpc':176.3,'Av':924.8,'CM':11.5,'q':69.7,'res':-0.7}
def chain(acc,scen,full=True):
    s=S[S.acc==False]; g=lambda st,sc=None:(s[(s.step==st)&((s.scen==sc) if sc else s.scen.isna())])
    sa=S[S.acc==True]; ga=lambda st,sc=None:(sa[(sa.step==st)&((sa.scen==sc) if sc else sa.scen.isna())])
    ra=lambda st,sc=None:float(ga(st,sc).I.iloc[0]+ga(st,sc).D.iloc[0])
    r=lambda st,sc=None:float(g(st,sc).I.iloc[0]+g(st,sc).D.iloc[0])
    rid=lambda st,sc=None:(float(g(st,sc).I.iloc[0]),float(g(st,sc).D.iloc[0]))
    raid=lambda st,sc=None:(float(ga(st,sc).I.iloc[0]),float(ga(st,sc).D.iloc[0]))
    fz=g('frozen2050').iloc[0]; cp=g('cp2050').iloc[0]; x=g('x2050',scen).iloc[0]
    items=[]
    if full:
        fzb=S[(S.acc==False)&(S.step=='frozen2050')].iloc[0]
        gg=GG
        socT=gg.soc50-T22; socD=gg.D_soc-D22
        ownD=0.5*((gg.D_cmc-gg.D_soc)+(gg.D_full-gg.D_qcl)); ownT=gg.clim_own
        fs_=gg.clim_load_temp/gg.clim_load; senT=gg.clim_load_temp+ownT*fs_; latT=gg.clim_load_hum+ownT*(1-fs_); senD=ownD*(senT-gg.clim_load_temp)/ownT; latD=ownD*(latT-gg.clim_load_hum)/ownT
        items+=[('tot','2022',I22,D22),('d','Socioeconomic\ngrowth',socT-socD,socD,RED),('d','Climate:\nsensible load',senT-senD,senD,CLM),('d','Climate: latent\nload (humidity)',latT-latD,latD,'#c77dab')]
        items+=[('tot',f'{Y}\nwithout measures',fz.I,fz.D),('d','AC efficiency\n(1%/yr)',*rid('cp_eff'),BLUE),('d','Envelope\n(codes in force)',*rid('cp_env'),BLUE),('d','Refrigerant\n(Kigali)',*rid('cp_ref'),BLUE)]
    items+=[('tot',f'{Y}\nCurrent Policies',cp.I,cp.D)]
    for st,l in [('env','Envelope'),('eff','AC\nefficiency'),('ref','Refrigerant'),('set','Set-point')]:
        vi,vd=rid(st,scen)
        if abs(vi+vd)>0.05: items.append(('d',l,vi,vd,GREEN))
    if acc:
        xa=ga('x2050',scen).iloc[0]
        items+=[('d','Wider access\n(100% of\nexposed)' if full else 'Wider\naccess',xa.I-x.I,xa.D-x.D,ACC)]
        x=xa; rr=ra; rrid=raid; tag='\n+ access'
    else: rr=r; rrid=rid; tag=''
    items+=[('tot',f'{Y}\n{scen}{tag}',x.I,x.D),('d','Grid:\ncurrent policies',*rrid('grid_CurrentPolicies',scen),ORG),('d','Grid:\nNDC',*rrid('grid_NDC',scen),ORG)]
    ndcI=x.I+rr('grid_CurrentPolicies',scen)+rr('grid_NDC',scen)
    items+=[('tot',f'{Y} {scen}\nNDC grid' if full else 'NDC grid',ndcI,x.D),('d','Grid:\nnet zero',*rrid('grid_NetZero',scen),ORG),('tot',f'{Y} {scen}\nnet-zero grid' if full else 'Net-zero\ngrid',ndcI+rr('grid_NetZero',scen),x.D)]
    return items
import matplotlib.colors as mc
def light(c,f=0.5):
    r=np.array(mc.to_rgb(c)); return tuple(r+(1-r)*f)
def draw(a,items,fs=7.5,lab=True):
    cur=0; ymax=max(i[2]+i[3] for i in items if i[0]=='tot')
    for j,it in enumerate(items):
        if it[0]=='tot':
            a.bar(j,it[2],color=GI,width=0.7); a.bar(j,it[3],bottom=it[2],color=GD,width=0.7); cur=it[2]+it[3]
            a.text(j,cur+ymax*0.015,f'{cur:.0f}',ha='center',fontsize=fs+0.5,fontweight='bold')
        else:
            vi,vd,col=it[2],it[3],it[4]; v=vi+vd
            a.bar(j,vi,bottom=cur,color=col,width=0.7); a.bar(j,vd,bottom=cur+vi,color=light(col),width=0.7)
            lo=min(cur,cur+vi,cur+v); hi=max(cur,cur+vi,cur+v)
            a.text(j,hi+ymax*0.015,f'{v:+.0f}',ha='center',fontsize=fs,color=col)
            cur+=v
    a.axhline(0.32*T22,color=INK2,lw=0.9,ls='--'); a.text(0.62,0.32*T22-ymax*0.045,'Pledge 2050 target (32% of 2022)',ha='left',fontsize=fs,color=INK2)
    a.set_xticks(range(len(items))); a.set_xticklabels([i[1] for i in items],fontsize=fs,rotation=90 if lab else 0)
    for t,i in zip(a.get_xticklabels(),items):
        if i[0]=='tot': t.set_fontweight('bold')
    a.grid(axis='x',visible=False); a.set_xlim(-0.6,len(items)-0.4); a.set_ylim(0,ymax*1.16)

leg=[Patch(color=GI,label='Indirect (electricity)'),Patch(color=GD,label='Direct (refrigerant); lighter shade in steps'),Patch(color=RED,label='Socioeconomic growth'),Patch(color=CLM,label='Climate: sensible'),Patch(color='#c77dab',label='Climate: latent (humidity)'),Patch(color=BLUE,label='Current Policies measures'),Patch(color=GREEN,label='Pledge levers'),Patch(color=ORG,label='Grid decarbonization')]
legA=leg+[Patch(color=ACC,label='Wider access (with Pledge technology)')]
