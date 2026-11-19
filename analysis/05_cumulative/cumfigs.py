import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('cumulative')
from _style import *
import pandas as pd, numpy as np, mpltern
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import matplotlib.colors as mc
light=lambda c,f=0.5:tuple(np.array(mc.to_rgb(c))+(1-np.array(mc.to_rgb(c)))*f)
U=RES+'/'
OUT='./'
def sv(fig,n): fig.savefig(OUT+n+'.png',dpi=170,bbox_inches='tight'); plt.close(fig)
def cumser(ser,end):  # ser: Series index year
    yy=np.arange(2022,end+1); return np.interp(yy,ser.index.values.astype(float),ser.values.astype(float)).sum()
T22=591.1
def budget(e22,end):
    yy=np.arange(2022,end+1); f=np.where(yy<=2050,1+(0.32-1)*(yy-2022)/28,0.32); return (e22*f).sum()
SC=['Frozen','Current Policies','Pledge','Pledge+','Maximum Feasible']; S4=SC[1:]
A=pd.read_csv(U+'emissions/emissions_asia.csv'); A=A[A.access=='no']
X=pd.read_csv(U+'emissions/emissions_country.csv'); X=X[(X.access=='no')&(X.ef_case=='NDC')]
log={}
# ---------- C-01 scenario cumulative
a2=A[A.SSP=='SSP2']
rows=[]
for end in [2050,2100]:
    for sc in SC:
        for cs in ['CurrentPolicies','NDC','NetZero']:
            d=a2[(a2.scen==sc)&(a2.ef_case==cs)].set_index('year').sort_index()
            rows.append(dict(end=end,scen=sc,ef=cs,ind=cumser(d.ind_Mt,end)/1e3,dir=cumser(d.dir_Mt,end)/1e3))
C1=pd.DataFrame(rows); C1['tot']=C1.ind+C1.dir; C1.round(3).to_csv(OUT+'C-01_scenario_cumulative.csv',index=False); log['C-01']=C1
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
for a,end in zip(axs,[2050,2100]):
    for i,sc in enumerate(SC):
        r=C1[(C1.end==end)&(C1.scen==sc)].set_index('ef')
        a.bar(i,r.loc['NDC','ind'],color=SCC[sc],width=0.62); a.bar(i,r.loc['NDC','dir'],bottom=r.loc['NDC','ind'],color=light(SCC[sc],0.55),width=0.62)
        a.text(i,r.loc['NDC','tot']*1.02,f"{r.loc['NDC','tot']:.1f}",ha='center',va='bottom',fontsize=8,fontweight='bold')
        a.scatter(i+0.22,r.loc['CurrentPolicies','tot'],marker='^',color=INK2,s=26,zorder=4); a.scatter(i+0.22,r.loc['NetZero','tot'],marker='v',color=INK2,s=26,zorder=4)
    b=budget(T22,end)/1e3; a.axhline(b,color=INK2,ls='--',lw=0.9); a.text(4.45,b,f' Pledge-consistent\n path {b:.1f}',fontsize=7.5,va='center',color=INK2)
    a.set_xticks(range(5)); a.set_xticklabels([s.replace(' ','\n') for s in SC],fontsize=8); a.grid(axis='x',visible=False)
    a.set_title(f'2022–{end}',fontsize=10,fontweight='bold'); a.set_xlim(-0.6,5.2)
axs[0].set_ylabel('Cumulative emissions, SSP2 (Gt CO$_2$-eq)')
fig.legend(handles=[Patch(color=INK2,label='Indirect, NDC factor'),Patch(color=light(INK2,0.55),label='Direct (lighter shade)'),Line2D([],[],marker='^',ls='',color=INK2,label='Total, current-policies factor'),Line2D([],[],marker='v',ls='',color=INK2,label='Total, net-zero factor')],ncol=4,fontsize=8,loc='lower center',bbox_to_anchor=(0.5,-0.06))
fig.tight_layout(rect=(0,0.05,1,1)); sv(fig,'C-01_scenario_cumulative')
# ---------- C-04 by SSP: cumulative relative to the Pledge-consistent path (own 2022)
rows=[]
for ssp in ['SSP1','SSP2','SSP3','SSP5']:
    for sc in SC:
        d=A[(A.SSP==ssp)&(A.scen==sc)&(A.ef_case=='NDC')].set_index('year').sort_index()
        e22=A[(A.SSP==ssp)&(A.scen=='Current Policies')&(A.ef_case=='NDC')&(A.year==2022)].tot_Mt.iloc[0]
        for end in [2050,2100]: rows.append(dict(SSP=ssp,scen=sc,end=end,cum=cumser(d.tot_Mt,end)/1e3,ratio=cumser(d.tot_Mt,end)/budget(e22,end)))
C4=pd.DataFrame(rows); C4.round(3).to_csv(OUT+'C-04_cumulative_by_SSP.csv',index=False); log['C-04']=C4
mk={'SSP1':'^','SSP2':'o','SSP3':'s','SSP5':'v'}
fig,axs=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
for a,end in zip(axs,[2050,2100]):
    for i,sc in enumerate(SC):
        v=C4[(C4.scen==sc)&(C4.end==end)]; a.plot([v.ratio.min(),v.ratio.max()],[i,i],color=SCC[sc],lw=3,alpha=0.35)
        for _,r in v.iterrows(): a.scatter(r.ratio,i,marker=mk[r.SSP],color=SCC[sc],s=30,zorder=3)
    a.axvline(1,color=INK2,lw=1,ls='--'); a.set_xscale('log'); a.set_title(f'2022–{end}',fontsize=10,fontweight='bold')
    t=[0.2,0.5,1,2,5,10]; a.xaxis.set_major_locator(FixedLocator(t)); a.xaxis.set_major_formatter(FixedFormatter([f'{x:g}' for x in t])); a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel('Cumulative emissions / Pledge-consistent path (NDC factor)'); a.grid(axis='y',visible=False)
axs[0].set_yticks(range(5)); axs[0].set_yticklabels(SC); axs[0].invert_yaxis()
axs[1].legend(handles=[Line2D([],[],marker=m,ls='',color=INK2,label=s) for s,m in mk.items()],fontsize=8,loc='lower right')
fig.tight_layout(); sv(fig,'C-04_cumulative_by_SSP')
# ---------- C-07 country, cumulative relative to own Pledge-consistent path (E-07e style)
x2=X[(X.SSP=='SSP2')&(X.iso3!='MNG')]
rows=[]
for (iso,sc),d in x2.groupby(['iso3','scen']):
    d=d.set_index('year').sort_index(); e22=x2[(x2.iso3==iso)&(x2.scen=='Current Policies')&(x2.year==2022)].tot_Mt.iloc[0]
    for end in [2050,2100]: rows.append(dict(iso3=iso,scen=sc,end=end,cum=cumser(d.tot_Mt,end),ratio=cumser(d.tot_Mt,end)/budget(e22,end)))
C7=pd.DataFrame(rows); C7.round(4).to_csv(OUT+'C-07_country_cumulative.csv',index=False); log['C-07']=C7
REG=[('East Asia',['CHN','JPN','KOR','TWN'],'#edf0f7'),('Southeast Asia',['IDN','MYS','PHL','THA','VNM','KHM','LAO','TLS'],'#eef3ef'),('South Asia',['IND','BGD','PAK','LKA','NPL','BTN'],'#f6f1ec')]
p50=C7[C7.end==2050].pivot_table(index='iso3',columns='scen',values='ratio')
GAP=1.2; ypos={}; spans=[]; cur=0
for r,l,col in REG:
    s=p50.loc[l,'Pledge'].sort_values().index.tolist()
    for k,iso in enumerate(s): ypos[iso]=cur+k
    spans.append((r,cur,cur+len(s)-1,col)); cur+=len(s)+GAP
fig,axs=plt.subplots(1,2,figsize=(13,9),sharey=True)
for a,end in zip(axs,[2050,2100]):
    p=C7[C7.end==end].pivot_table(index='iso3',columns='scen',values='ratio')
    for r,lo,hi,col in spans:
        a.axhspan(lo-0.6,hi+0.6,color=col,zorder=0,lw=0)
        if end==2100: a.text(1.008,(lo+hi)/2,r,transform=a.get_yaxis_transform(),rotation=90,va='center',ha='left',fontsize=10,color=INK2)
    for iso,yy in ypos.items():
        v=p.loc[iso,S4]; a.plot([v.min(),v.max()],[yy,yy],color='#c8c9ce',lw=2.8,solid_capstyle='round',zorder=2)
    for sc in S4: a.scatter([p.loc[i,sc] for i in ypos],list(ypos.values()),color=SCC[sc],s=55,edgecolor='white',linewidth=1.1,zorder=3,label=sc)
    a.axvline(1,color=INK,lw=1.1,ls='--',zorder=1); a.set_xscale('log')
    t=[0.1,0.2,0.5,1,2,5]; a.xaxis.set_major_locator(FixedLocator(t)); a.xaxis.set_major_formatter(FixedFormatter([f'{v:g}' for v in t])); a.xaxis.set_minor_formatter(NullFormatter())
    a.set_title(f'2022–{end}',fontsize=10.5,fontweight='bold'); a.grid(axis='y',visible=False); a.tick_params(axis='y',length=0); a.spines['left'].set_visible(False)
    a.set_xlabel('Cumulative emissions / own Pledge-consistent path\n(NDC factor, log), SSP2',fontsize=9.5)
axs[0].set_yticks(list(ypos.values())); axs[0].set_yticklabels([NAME[i] for i in ypos],fontsize=10); axs[0].set_ylim(-1.2,spans[-1][2]+1.2)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=4,fontsize=9.5,loc='lower center',bbox_to_anchor=(0.5,0.985))
fig.tight_layout(); sv(fig,'C-07_country_cumulative')
# ---------- C-08 single levers, cumulative reduction vs Current Policies (current-policies grid)
L=pd.read_csv(U+'tables/lever_emis_asia.csv',index_col=0)
lev=[('env_S2','Envelope S2','#9ecae1'),('env_S3','Envelope S3','#4292c6'),('env_S4','Envelope S4','#2171b5'),('env_TC','Envelope TC','#08306b'),('eff_A2','AC efficiency A2','#74c476'),('eff_A3','AC efficiency A3','#238b45'),('ref_A2','Refrigerant A2','#e3a0c0'),('ref_A3','Refrigerant A3','#b5517f'),('sp_P1','Set-point P1','#fdae6b'),('sp_P2','Set-point P2','#e6550d'),('grid_NDC','Grid: NDC','#9a9893'),('grid_NetZero','Grid: net zero','#3d3c39')]
rows=[]
for k,lab,c in lev:
    for end in [2050,2100]: rows.append(dict(lever=lab,end=end,dGt=(cumser(L[k],end)-cumser(L['Current Policies'],end))/1e3,base=cumser(L['Current Policies'],end)/1e3))
C8=pd.DataFrame(rows); C8['pct']=100*C8.dGt/C8.base; C8.round(3).to_csv(OUT+'C-08_lever_cumulative.csv',index=False); log['C-08']=C8
fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
y=np.arange(len(lev))[::-1]
for a,end in zip(axs,[2050,2100]):
    v=C8[C8.end==end].set_index('lever')
    for yy,(k,lab,c) in zip(y,lev):
        a.barh(yy,v.loc[lab,'dGt'],color=c,height=0.7); a.text(v.loc[lab,'dGt']-0.3,yy,f"{v.loc[lab,'dGt']:.1f} ({v.loc[lab,'pct']:.0f}%)",ha='right',va='center',fontsize=7.5)
    a.axvline(0,color=INK2,lw=0.8); a.set_title(f'2022–{end} (Current Policies: {v.base.iloc[0]:.1f} Gt)',fontsize=10,fontweight='bold'); a.grid(axis='y',visible=False)
    a.set_xlabel('Change in cumulative emissions vs Current Policies (Gt CO$_2$-eq)'); a.set_xlim(v.dGt.min()*1.45,0.5)
axs[0].set_yticks(y); axs[0].set_yticklabels([l[1] for l in lev])
fig.text(0.5,-0.02,'Single levers on Current Policies (S1, A1, P0, current-policies grid factor), SSP2, indirect + direct; A2/A3 split into efficiency (electricity) and refrigerant (direct).',ha='center',fontsize=7.5,color=INK2)
fig.tight_layout(); sv(fig,'C-08_lever_cumulative')
# ---------- C-02 ternary, cumulative shares (emissions: env/eff/ref; electricity: env/eff/set-point)
RG={'East Asia':['CHN','JPN','KOR','TWN','MNG'],'Southeast Asia':['IDN','THA','VNM','PHL','MYS','KHM','LAO','TLS'],'South Asia':['IND','PAK','BGD','LKA','NPL','BTN']}
RC={'Asia':INK,'East Asia':'#c0504d','Southeast Asia':'#2f6db5','South Asia':'#d9822b'}
EL=pd.read_csv(U+'tables/emis_lever_country.csv'); SH=pd.read_csv(U+'tables/shapley_country_ts.csv')
def regsum(df,cols):
    out=[df[df.iso3.isin(l)].groupby(['scen','year'])[cols].sum().reset_index().assign(region=r) for r,l in RG.items()]
    out.append(df[df.iso3.isin(ISO)].groupby(['scen','year'])[cols].sum().reset_index().assign(region='Asia')); return pd.concat(out)
E2=regsum(EL,['env_Mt','eq_Mt','ref_Mt']); S2=regsum(SH,['env','eq','sp'])
def cumsh(df,cols,end):
    rows=[]
    for (r,sc),d in df.groupby(['region','scen']):
        d=d.set_index('year').sort_index(); v=np.array([max(-cumser(d[c],end),0) for c in cols]); rows.append(dict(region=r,scen=sc,end=end,**{c:x for c,x in zip(cols,100*v/v.sum())},total=v.sum()))
    return pd.DataFrame(rows)
CE=pd.concat([cumsh(E2,['env_Mt','eq_Mt','ref_Mt'],e) for e in [2050,2100]]); CS=pd.concat([cumsh(S2,['env','eq','sp'],e) for e in [2050,2100]])
CE.round(2).to_csv(OUT+'C-02_ternary_emissions.csv',index=False); CS.round(2).to_csv(OUT+'C-02_ternary_electricity.csv',index=False); log['CE']=CE; log['CS']=CS
fig=plt.figure(figsize=(14,11.5))
for row,(D_,cols,labs,ttl) in enumerate([(CE,['env_Mt','eq_Mt','ref_Mt'],('Envelope (%)','AC efficiency (%)','Refrigerant (%)'),'Emissions'),(CS,['env','eq','sp'],('Envelope (%)','AC efficiency (%)','Set-point (%)'),'Electricity')]):
    for j,sc in enumerate(['Pledge','Pledge+','Maximum Feasible']):
        ax=fig.add_subplot(2,3,row*3+j+1,projection='ternary',ternary_sum=100.0)
        for rg,c in RC.items():
            d=D_[(D_.region==rg)&(D_.scen==sc)].set_index('end')
            P=d.loc[[2050,2100],cols].values
            ax.plot(P[:,0],P[:,1],P[:,2],color=c,lw=2.4 if rg=='Asia' else 1.6,ls='--' if rg=='Asia' else '-')
            ax.scatter(P[0,0],P[0,1],P[0,2],marker='o',color=c,s=40,edgecolor='white',zorder=4); ax.scatter(P[1,0],P[1,1],P[1,2],marker='s',color=c,s=40,edgecolor='white',zorder=4)
        ax.set_tlabel(labs[0]); ax.set_llabel(labs[1]); ax.set_rlabel(labs[2])
        for t_ in (ax.taxis,ax.laxis,ax.raxis): t_.set_label_position('tick1'); t_.label.set_fontsize(8)
        ax.tick_params(labelsize=6.5); ax.grid(color='#e6e5e1',lw=0.6); ax.set_title(f'({"abcdef"[row*3+j]}) {ttl}: {sc}',fontsize=10,fontweight='bold',pad=26)
fig.legend(handles=[Line2D([],[],color=RC[r],lw=2,ls='--' if r=='Asia' else '-',label=r) for r in RC]+[Line2D([],[],marker='o',ls='',color=INK2,label='2022–2050 cumulative'),Line2D([],[],marker='s',ls='',color=INK2,label='2022–2100 cumulative')],fontsize=8.5,ncol=6,loc='lower center',bbox_to_anchor=(0.5,0.0))
fig.text(0.5,0.035,'Shares of the cumulative reduction vs Current Policies. Top: total emissions (NDC factor), envelope and efficiency by Shapley on electricity, refrigerant from direct emissions, set-point excluded. Bottom: cooling electricity, Shapley over envelope, equipment and set-point. SSP2.',ha='center',fontsize=7.5,color=INK2,wrap=True)
sv(fig,'C-02_ternary_cumulative')
# ---------- C-09 delay, cumulative 2050 and 2100
DA=pd.read_csv(U+'delay/delay_asia_annual.csv')
V=[('envelope +10 yr','#8c5a3c'),('AC +10 yr','#2e86c1'),('both +10 yr','#c0392b')]; SS3=['Pledge','Pledge+','Maximum Feasible']
rows=[]
for sc in SS3:
    o=DA[(DA.scen==sc)&(DA.variant=='on time')]
    for v,_ in V:
        d=DA[(DA.scen==sc)&(DA.variant==v)]
        for end in [2050,2100]:
            m=lambda q:q[(q.year>=2022)&(q.year<=end)]
            rows.append(dict(scen=sc,variant=v,end=end,dPWh=(m(d).TWh.sum()-m(o).TWh.sum())/1e3,dGt=(m(d).tot_NDC.sum()-m(o).tot_NDC.sum())/1e3))
C9=pd.DataFrame(rows); C9.round(3).to_csv(OUT+'C-09_delay_cumulative.csv',index=False); log['C-09']=C9
fig,axs=plt.subplots(1,2,figsize=(12,4.4))
for a,(col,yl) in zip(axs,[('dPWh','Extra cumulative electricity (PWh)'),('dGt','Extra cumulative emissions, NDC grid (Gt CO$_2$-eq)')]):
    w=0.13; xs=np.arange(3)
    for i,(v,c) in enumerate(V):
        for j,end in enumerate([2050,2100]):
            y_=C9[(C9.variant==v)&(C9.end==end)].set_index('scen').loc[SS3,col]; xx=xs+(i-1)*2*w+(j-0.5)*w
            a.bar(xx,y_,w,color=c,alpha=1 if end==2100 else 0.45,edgecolor='white')
    a.set_xticks(xs); a.set_xticklabels(SS3); a.set_ylabel(yl); a.grid(axis='x',visible=False)
fig.legend(handles=[Patch(color=c,label=v) for v,c in V]+[Patch(color=INK2,alpha=0.45,label='2022–2050'),Patch(color=INK2,label='2022–2100')],ncol=5,fontsize=8.5,loc='lower center',bbox_to_anchor=(0.5,-0.06))
fig.tight_layout(rect=(0,0.04,1,1)); sv(fig,'C-09_delay_cumulative')
import pickle; pickle.dump(log,open(OUT+'log.pkl','wb'))
print(C1[C1.ef=='NDC'].round(2).to_string()); print(C8.round(2).to_string()); print(C9.round(2).to_string())
