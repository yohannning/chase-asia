from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Supplementary Figs S7-S9: wedges vs Current Policies, phi by SSP, No Action growth by region + ownership vs exposure
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
exec(open(HERE+'/fig34.py').read().split('def fig3')[0])          # shared style, D, REG, W
S=None
SC={'Pledge':'#2f6db5','Pledge+':'#2a9d8f','Maximum Feasible':'#7a4fa0'}
CL={'env':('#9ecae1','Envelope'),'eq':('#2f6db5','AC efficiency'),'sp':('#7fbf7b','Set-point')}

# ---------- S7: electricity wedges from Current Policies ----------
def s7():
    d=pd.read_csv(D+'shapley_ts.csv'); d.to_csv('FigS_wedges_data.csv',index=False)
    fig=plt.figure(figsize=(W,3.9))
    gs=fig.add_gridspec(2,3,height_ratios=[3.2,1],hspace=0.42,wspace=0.2,left=0.14,right=0.98,top=0.94,bottom=0.17)
    for j,(s,c) in enumerate(SC.items()):
        x=d[d.scen==s].sort_values('year'); y=x.year.values
        ax=fig.add_subplot(gs[0,j]); lo=x.tot.values.copy()
        for k in ['sp','eq','env']:                      # stack from scenario line up to Current Policies
            hi=lo-x[k].values; ax.fill_between(y,lo/1e3,hi/1e3,color=CL[k][0],lw=0); lo=hi
        ax.plot(y,x.cp/1e3,color='#c44e4e',lw=1.3); ax.plot(y,x.tot/1e3,color=c,lw=1.6)
        ax.set_xlim(2020,2100); ax.set_ylim(0,2.5); ax.set_xticks([2030,2060,2090])
        ax.set_title(s,fontsize=8,color=c,fontweight='bold',pad=3)
        if j==0: ax.set_ylabel('Cooling electricity (PWh yr$^{-1}$)')
        else: ax.set_yticklabels([])
        ax.text(-0.02,1.03,'abc'[j],transform=ax.transAxes,fontweight='bold',fontsize=9)
        # lower row: share of the reduction by measure in 2050 and 2100
        bx=fig.add_subplot(gs[1,j]); bx.grid(False); labs=[]
        for i,yr in enumerate([2050,2100]):
            r=x[x.year==yr].iloc[0]; red=-(r['env']+r['eq']+r['sp']); left=0
            for k in ['env','eq','sp']:
                v=-r[k]/red*100; bx.barh(i,v,left=left,color=CL[k][0],height=0.7,lw=0)
                if v>=12: bx.text(left+v/2,i,f'{v:.0f}',ha='center',va='center',fontsize=6,color='white' if k=='eq' else '#222')
                left+=v
            labs.append((f"{yr}  " if j==0 else '')+f"−{red/r['cp']*100:.0f}%")
        bx.set_xlim(0,100); bx.set_ylim(1.6,-0.6); bx.set_yticks([0,1]); bx.set_xticks([0,50,100])
        bx.set_yticklabels(labs,fontsize=6); bx.tick_params(axis='y',length=0,pad=1); bx.tick_params(axis='x',labelsize=6.5)
        if j==1: bx.set_xlabel('Share of the reduction from Current Policies (%)',fontsize=7)
    h=[Line2D([],[],color='#c44e4e',lw=1.3,label='Current Policies'),Line2D([],[],color='#555',lw=1.6,label='Scenario')]+[Patch(color=CL[k][0],label=CL[k][1]) for k in ['env','eq','sp']]
    fig.legend(handles=h,ncol=5,loc='upper center',bbox_to_anchor=(0.55,0.045),fontsize=6.8,handlelength=1.2,columnspacing=0.9)
    fig.savefig('FigS_wedges.png',dpi=300); plt.close(fig)

# ---------- S8: phi by SSP ----------
def s8():
    e=pd.read_csv(EMIS+'emissions_asia.csv')
    SSPC={'SSP1':'#2a9d8f','SSP2':'#2f6db5','SSP3':'#c44e4e','SSP5':'#e07b2a'}
    order=['Frozen','Current Policies','Pledge','Pledge+','Maximum Feasible']; lab=['No Action','Current\nPolicies','Pledge','Pledge+','Maximum\nFeasible']
    rows=[]
    for acc in ['no','yes']:
        q=e[(e.access==acc)&(e.ef_case=='NDC')]
        base=e[(e.access=='no')&(e.ef_case=='NDC')&(e.scen=='Current Policies')&(e.year==2022)].set_index('SSP').tot_Mt
        for s in order:
            for p in SSPC:
                v=q[(q.scen==s)&(q.SSP==p)&(q.year==2050)].tot_Mt.iloc[0]; rows.append((acc,s,p,v,base[p],v/base[p]))
    R=pd.DataFrame(rows,columns=['access','scen','SSP','E2050_Mt','E_CP2022_Mt','phi']); R.to_csv('FigS_phi_ssp_data.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(W,2.7),sharey=True); fig.subplots_adjust(left=0.1,right=0.98,top=0.88,bottom=0.2,wspace=0.06)
    for ax,acc,t in zip(axs,['no','yes'],['a  Without expanded access','b  With expanded access']):
        r=R[R.access==acc]
        for i,s in enumerate(order):
            v=r[r.scen==s].set_index('SSP').phi; ax.plot([i,i],[v.min(),v.max()],color='#c9c8c4',lw=2.4,zorder=1)
            for k,(p,c) in enumerate(SSPC.items()): ax.scatter(i+(k-1.5)*0.09,v[p],s=16,color=c,zorder=3,lw=0)
        ax.axhline(0.32,color='#333',ls='--',lw=0.8); ax.set_yscale('log'); ax.set_ylim(0.07,10)
        ax.set_yticks([0.1,0.32,1,3,10]); ax.set_yticklabels(['0.1','0.32','1','3','10'])
        ax.set_xticks(range(5)); ax.set_xticklabels(lab,fontsize=6.8); ax.set_xlim(-0.5,4.5); ax.grid(axis='x',visible=False)
        ax.set_title(t,loc='left',fontsize=8,fontweight='bold',pad=3)
    axs[0].set_ylabel(r'$\phi^{\mathrm{GCP}}$ in 2050 (G-NDC)')
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=p,ms=4) for p,c in SSPC.items()]+[Line2D([],[],color='#333',ls='--',lw=0.8,label='Cooling benchmark')],
               ncol=5,loc='upper center',bbox_to_anchor=(0.55,1.0),fontsize=6.8)
    fig.savefig('FigS_phi_ssp.png',dpi=300); plt.close(fig)

# ---------- S9: No Action growth by region + ownership vs exposure ----------
def s9():
    g=pd.read_csv(HUM+'growth_cf2020_ID_all.csv')
    ec=pd.read_csv(EMIS+'emissions_country.csv')
    b=ec[(ec.SSP=='SSP2')&(ec.access=='no')&(ec.ef_case=='NDC')&(ec.scen=='Current Policies')&(ec.year==2022)].set_index('iso3').tot_Mt
    a=pd.read_csv(ACC+'cap_input_access.csv'); a=a[a.ssp=='SSP2']
    R2=dict(REG); R2={'Asia':sum(REG.values(),[]),**R2}
    rows=[];own=[]
    for r,cs in R2.items():
        for yr in [2050,2070,2100]:
            x=g[(g.year==yr)&g.iso3.isin(cs)].sum(numeric_only=True)
            cl=x.clim_load; sens=x.clim_load_temp+x.clim_own*x.clim_load_temp/cl; lat=x.clim_load_hum+x.clim_own*x.clim_load_hum/cl
            base=b[[c for c in cs if c in b.index]].sum(); soc=x.full50-base-sens-lat
            rows.append((r,yr,base,soc,sens,lat,x.full50))
        for yr in [2020,2050,2100]:
            y=a[(a.year==yr)&a.iso3.isin(cs)]; w=y['pop']
            own.append((r,yr,(y.ac_penetration*w).sum()/w.sum()*100,(y.need*w).sum()/w.sum()*100))
    G=pd.DataFrame(rows,columns=['region','year','E2022_CP_Mt','socioeconomic_Mt','climate_sensible_Mt','climate_latent_Mt','E_noaction_Mt'])
    O=pd.DataFrame(own,columns=['region','year','ownership_pct','exposed_pct'])
    G.to_csv('FigS_growth_region_data.csv',index=False); O.to_csv('FigS_ownership_exposure_data.csv',index=False)
    fig=plt.figure(figsize=(W,4.6)); gs=fig.add_gridspec(2,4,height_ratios=[1.15,1],hspace=0.6,wspace=0.35,left=0.1,right=0.98,top=0.9,bottom=0.1)
    cols=[('E2022_CP_Mt','#b9b7b0','2022'),('socioeconomic_Mt','#e08a1e','Socioeconomic growth'),('climate_sensible_Mt','#c0392b','Climate: sensible'),('climate_latent_Mt','#2e86c1','Climate: latent')]
    for j,r in enumerate(R2):
        ax=fig.add_subplot(gs[0,j]); x=G[G.region==r]
        for i,yr in enumerate([2050,2070,2100]):
            v=x[x.year==yr].iloc[0]; bot=0
            for k,c,_ in cols: ax.bar(i,v[k]/1e3,bottom=bot/1e3,color=c,width=0.65,lw=0); bot+=v[k]
            ax.text(i,bot/1e3,f'×{v.E_noaction_Mt/v.E2022_CP_Mt:.1f}',ha='center',va='bottom',fontsize=6)
        ax.set_xticks(range(3)); ax.set_xticklabels(['2050','2070','2100'],fontsize=6.5); ax.grid(axis='x',visible=False)
        ax.set_title(r,fontsize=7.5,pad=8); ax.margins(y=0.12)
        if j==0: ax.set_ylabel('No Action emissions\n(Gt CO$_2$-eq yr$^{-1}$)',fontsize=7); ax.text(-0.45,1.2,'a',transform=ax.transAxes,fontweight='bold',fontsize=9)
    fig.legend(handles=[Patch(color=c,label=l) for _,c,l in cols],ncol=4,loc='upper center',bbox_to_anchor=(0.55,1.0),fontsize=6.8)
    for j,r in enumerate(R2):
        ax=fig.add_subplot(gs[1,j]); x=O[O.region==r].set_index('year')
        xs=np.arange(3); ax.bar(xs-0.17,x.ownership_pct,width=0.32,color='#6a4c93',lw=0); ax.bar(xs+0.17,x.exposed_pct,width=0.32,color='#e8b4a0',lw=0)
        ax.set_xticks(xs); ax.set_xticklabels(['2020','2050','2100'],fontsize=6.5); ax.set_ylim(0,100); ax.grid(axis='x',visible=False)
        if j==0: ax.set_ylabel('Share of population (%)',fontsize=7); ax.text(-0.45,1.08,'b',transform=ax.transAxes,fontweight='bold',fontsize=9)
        else: ax.set_yticklabels([])
    fig.legend(handles=[Patch(color='#6a4c93',label='AC ownership'),Patch(color='#e8b4a0',label='Exposed to extreme humid heat')],ncol=2,loc='upper center',bbox_to_anchor=(0.55,0.47),fontsize=6.8)
    fig.savefig('FigS_growth_exposure.png',dpi=300); plt.close(fig)
    print(G.round(0)); print(O.round(1))

s7(); s8(); s9()
