import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('cumulative')
import wfmod as W, pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
SA=pd.read_csv(RES+'/access_wbgt/steps_all.csv'); GA=pd.read_csv(RES+'/humidity/growth_cf2020_ID_all.csv')
YRS=list(range(2025,2101,5)); W.Y='Y'
def collect(acc,scen,full):
    vals={}
    for y in YRS:
        W.S=SA[SA.year==y].drop(columns='year'); W.GG=GA[GA.year==y].drop(columns=['iso3','year']).sum()
        vals[y]={(i[0],i[1]):i for i in W.chain(acc,scen,full)}
    order=max((list(v.keys()) for v in vals.values()),key=len)
    out=[]
    for key in order:
        b=next(vals[y][key] for y in YRS if key in vals[y]); ys=[2022]+YRS
        g=lambda y,k: vals[y][key][k] if key in vals[y] else 0.0
        if b[0]=='tot': I=[W.I22]+[g(y,2) for y in YRS]; D=[W.D22]+[g(y,3) for y in YRS]
        else: I=[0]+[g(y,2) for y in YRS]; D=[0]+[g(y,3) for y in YRS]
        out.append((b,ys,I,D))
    return out
def cum(out,end):
    yy=np.arange(2022,end+1); res=[]
    for b,ys,I,D in out:
        ci=np.interp(yy,ys,I).sum()/1e3; cd=np.interp(yy,ys,D).sum()/1e3
        lab=(b[1].replace('Y',f'2022–{end}\ncumulative') if b[1]!='2022' else '2022 level\nheld') if b[0]=='tot' else b[1]
        res.append((b[0],lab,ci,cd)+((b[4],) if b[0]=='d' else ()))
    return res
def target_budget(end):
    yy=np.arange(2022,end+1); T=W.T22; f=np.where(yy<=2050,1+(0.32-1)*(yy-2022)/28,0.32); return (T*f).sum()/1e3
def draw(a,items,end,fs=7.5,lab=True):
    cur=0; ymax=max(i[2]+i[3] for i in items if i[0]=='tot')
    for j,it in enumerate(items):
        if it[0]=='tot':
            a.bar(j,it[2],color=W.GI,width=0.7); a.bar(j,it[3],bottom=it[2],color=W.GD,width=0.7); cur=it[2]+it[3]
            a.text(j,cur+ymax*0.015,f'{cur:.1f}',ha='center',fontsize=fs+0.5,fontweight='bold')
        else:
            vi,vd,col=it[2],it[3],it[4]; v=vi+vd
            a.bar(j,vi,bottom=cur,color=col,width=0.7); a.bar(j,vd,bottom=cur+vi,color=W.light(col),width=0.7)
            a.text(j,max(cur,cur+v)+ymax*0.015,f'{v:+.1f}',ha='center',fontsize=fs,color=col); cur+=v
    tb=target_budget(end); a.axhline(tb,color=W.INK2,lw=0.9,ls='--'); a.text(0.62,tb+ymax*0.012,'Pledge-consistent path (linear to 32% of 2022 in 2050, held after)',fontsize=fs,color=W.INK2)
    a.set_xticks(range(len(items))); a.set_xticklabels([i[1] for i in items],fontsize=fs,rotation=90 if lab else 0)
    for t,i in zip(a.get_xticklabels(),items):
        if i[0]=='tot': t.set_fontweight('bold')
    a.grid(axis='x',visible=False); a.set_xlim(-0.6,len(items)-0.4); a.set_ylim(0,ymax*1.16)
rows=[]
for acc,tag in [(False,''),(True,'b')]:
    out=collect(acc,'Pledge',True)
    fig,axs=plt.subplots(1,2,figsize=(18,5.6))
    for a,end in zip(axs,[2050,2100]):
        it=cum(out,end); draw(a,it,end,fs=7); a.set_title(f'2022–{end}',fontsize=10,fontweight='bold')
        for i in it: rows.append(dict(fig=f'C-05{tag}',end=end,kind=i[0],label=i[1].replace('\n',' '),ind=i[2],dir=i[3]))
    axs[0].set_ylabel('Cumulative emissions, SSP2 (Gt CO$_2$-eq)')
    fig.legend(handles=(W.legA if acc else W.leg),fontsize=8,ncol=5,loc='lower center',bbox_to_anchor=(0.5,-0.2))
    fig.tight_layout(); fig.savefig(f'C-05{tag}_waterfall_cumulative_Pledge{"_access" if acc else ""}.png',dpi=170,bbox_inches='tight'); plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13,9.4),sharey='row')
    for r,end in enumerate([2050,2100]):
        for a,sc in zip(axs[r],['Pledge','Pledge+','Maximum Feasible']):
            it=cum(collect(acc,sc,False),end); draw(a,it,end,fs=6.5)
            a.set_title(f'{sc}, 2022–{end}',fontsize=9.5,fontweight='bold')
            for i in it: rows.append(dict(fig=f'C-10{tag}',scen=sc,end=end,kind=i[0],label=i[1].replace('\n',' '),ind=i[2],dir=i[3]))
        ym=max(a.get_ylim()[1] for a in axs[r]); [a.set_ylim(0,ym) for a in axs[r]]
        axs[r][0].set_ylabel('Cumulative emissions, SSP2 (Gt CO$_2$-eq)')
    lg=[Patch(color=W.GI,label='Indirect (electricity)'),Patch(color=W.GD,label='Direct (refrigerant); lighter shade in steps'),Patch(color=W.GREEN,label='Scenario levers'),Patch(color=W.ORG,label='Grid decarbonization')]+([Patch(color=W.ACC,label='Wider access')] if acc else [])
    fig.legend(handles=lg,fontsize=8,ncol=5,loc='lower center',bbox_to_anchor=(0.5,-0.02)); fig.tight_layout(rect=(0,0.03,1,1))
    fig.savefig(f'C-10{tag}_waterfall_cumulative_by_scenario{"_access" if acc else ""}.png',dpi=170,bbox_inches='tight'); plt.close(fig)
R=pd.DataFrame(rows); R['tot']=R.ind+R.dir; R.round(3).to_csv('C-05_C-10_cumulative_waterfall.csv',index=False)
print(R[(R.fig=='C-05')].round(2).to_string()); print('budget',target_budget(2050),target_budget(2100))
