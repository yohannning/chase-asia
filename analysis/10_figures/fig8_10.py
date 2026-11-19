from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
import mpltern
from matplotlib.lines import Line2D
R=pd.read_csv(D+'reduction_ts_country.csv')
ALL=sum(REG.values(),[])
def shares(df):
    env=(-df.env_Mt).clip(lower=0); ac=(-(df.eff_Mt+df.sp_Mt+df.ref_Mt)).clip(lower=0); gr=(-df.grid_Mt).clip(lower=0)
    s=env+ac+gr; return pd.DataFrame({'year':df.year,'env':100*env/s,'ac':100*ac/s,'grid':100*gr/s})
def agg(cs,sc):
    d=R[(R.iso3.isin(cs))&(R.scen==sc)&(R.year>=2030)].groupby('year')[['env_Mt','eff_Mt','sp_Mt','ref_Mt','grid_Mt']].sum().reset_index(); return shares(d)
SCN=['Pledge','Pledge+','Maximum Feasible']
def tern_axes(fig):
    axs=[]
    pos=[(0.03,0.52),(0.52,0.52),(0.03,0.04)]
    for (x,y) in pos:
        ax=fig.add_axes([x+0.06,y+0.07,0.34,0.33],projection='ternary',ternary_sum=100)
        ax.set_ternary_lim(40,100,0,60,0,60)  # ac(t) 40-100, grid(l) 0-60, env(r) 0-60
        ax.set_tlabel('AC use (%)',fontsize=7); ax.set_llabel('Grid (%)',fontsize=7); ax.set_rlabel('Envelope (%)',fontsize=7)
        for a_ in [ax.taxis,ax.laxis,ax.raxis]: a_.set_tick_params(labelsize=5.8); a_.set_label_position('tick1'); a_.set_label_rotation_mode('horizontal')
        ax.grid(color='#e6e5e1',lw=0.4)
        axs.append(ax)
    return axs
def tline(ax,d,c,lw=1.3,ls='-',mk=True,ms=14):
    ax.plot(d.ac,d.grid,d.env,color=c,lw=lw,ls=ls)
    if mk:
        for y,m in [(2030,'o'),(2050,'s'),(2100,'>')]:
            r=d[d.year==y]
            if len(r): ax.scatter(r.ac,r.grid,r.env,marker=m,color=c,s=ms,edgecolor='white',lw=0.4,zorder=4)
# Fig 8 regional
RC={'Asia':'#0b0b0b','East Asia':'#c0504d','Southeast Asia':'#2f6db5','South Asia':'#d9822b'}
fig=plt.figure(figsize=(W,5.4)); axs=tern_axes(fig)
for ax,sc,l in zip(axs,SCN,'abc'):
    for rg,c in RC.items():
        cs=ALL if rg=='Asia' else REG[rg]; tline(ax,agg(cs,sc),c,lw=1.8 if rg=='Asia' else 1.3,ls='--' if rg=='Asia' else '-')
    ax.set_title(f'{l}  {sc}',loc='left',fontsize=8,fontweight='bold',pad=22)
h=[Line2D([],[],color=c,lw=1.5,ls='--' if r=='Asia' else '-',label=r) for r,c in RC.items()]+[Line2D([],[],marker=m,color=INK2,ls='',label=str(y)) for y,m in [(2030,'o'),(2050,'s'),(2100,'>')]]
fig.legend(handles=h,loc='center',bbox_to_anchor=(0.76,0.26),fontsize=7)
fig.savefig('Fig8_ternary.png',dpi=300); plt.close(fig)
# Fig 10b countries
CC={'IND':'#d9822b','CHN':'#c0504d','IDN':'#2a9d8f','MYS':'#7a4fa0','KOR':'#4c8c2b','JPN':'#c4648c','THA':'#e1b43c','VNM':'#8b5a2b'}
fig=plt.figure(figsize=(W,5.4)); axs=tern_axes(fig)
for ax,sc,l in zip(axs,SCN,'bcd'):
    for iso in ALL:
        if iso in CC or iso=='MNG': continue
        tline(ax,agg([iso],sc),'#bdbcb7',lw=0.6,mk=False)
    for iso,c in CC.items(): tline(ax,agg([iso],sc),c,lw=1.2,ms=10)
    ax.set_title(f'{l}  {sc}',loc='left',fontsize=8,fontweight='bold',pad=22)
h=[Line2D([],[],color=c,lw=1.4,label=NAME[i]) for i,c in CC.items()]+[Line2D([],[],color='#bdbcb7',lw=0.8,label='Other countries')]+[Line2D([],[],marker=m,color=INK2,ls='',label=str(y)) for y,m in [(2030,'o'),(2050,'s'),(2100,'>')]]
fig.legend(handles=h,loc='center',bbox_to_anchor=(0.76,0.26),fontsize=6.8,ncol=2,columnspacing=0.8)
fig.savefig('Fig10b_country_ternary.png',dpi=300); plt.close(fig)
# Fig 10a country phi
E=pd.read_csv(EMIS+'emissions_country.csv'); E=E[(E.SSP=='SSP2')&(E.access=='no')]
SC4={'Current Policies':('#c44e4e','CurrentPolicies'),'Pledge':('#2f6db5','NDC'),'Pledge+':('#2a9d8f','NDC'),'Maximum Feasible':('#7a4fa0','NDC')}
phi={}
for sc,(c,ef) in SC4.items():
    x=E[(E.scen==sc)&(E.ef_case==ef)]; p=x[x.year==2050].set_index('iso3').tot_Mt/x[x.year==2022].set_index('iso3').tot_Mt; phi[sc]=p
P=pd.DataFrame(phi)
fig,ax=plt.subplots(figsize=(W,5.6)); y=0; yt=[]; yl=[]; bands=[]
for rg in ['South Asia','Southeast Asia','East Asia']:
    cs=[c for c in REG[rg] if c!='MNG']; cs=sorted(cs,key=lambda c:-P.loc[c,'Pledge']); y0=y
    for c in cs:
        v=P.loc[c]; ax.plot([v.min(),v.max()],[y,y],color='#c9c8c4',lw=2.2,zorder=1)
        for sc,(col,_) in SC4.items(): ax.scatter(v[sc],y,color=col,s=26,edgecolor='white',lw=0.6,zorder=3)
        yt.append(y); yl.append(NAME[c]); y+=1
    bands.append((y0-0.5,y-0.5,rg)); y+=0.8
for (a,b,rg),fc in zip(bands,['#f4efe9','#edf2ee','#eceef5']):
    ax.axhspan(a,b,color=fc,zorder=0); ax.text(1.005,(a+b)/2,rg,transform=ax.get_yaxis_transform(),rotation=90,va='center',fontsize=7,color=INK2)
ax.axvline(0.32,color='k',lw=0.8,ls='--'); ax.text(0.33,-1.0,'Pledge target 0.32',fontsize=6.5,color=INK2)
ax.set_xscale('log'); ax.set_xticks([0.05,0.1,0.2,0.5,1,2,5]); ax.set_xticklabels(['0.05','0.1','0.2','0.5','1','2','5']); ax.minorticks_off()
ax.set_yticks(yt); ax.set_yticklabels(yl,fontsize=7); ax.set_ylim(y-0.3,-1.6); ax.grid(axis='y',visible=False); ax.tick_params(axis='y',length=0)
ax.set_xlabel(r'$\phi^{\mathrm{GCP}}$ in 2050 (log scale)')
ax.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=s) for s,(c,_) in SC4.items()],ncol=4,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=6.8,columnspacing=0.8,handletextpad=0.2)
ax.set_title('a',loc='left',fontweight='bold',fontsize=9,pad=14)
fig.subplots_adjust(left=0.19,right=0.95,top=0.93,bottom=0.08)
fig.savefig('Fig10a_country_phi.png',dpi=300); plt.close(fig)
print(P.round(2).loc[['KOR','JPN','CHN','TWN','IND','IDN','PHL']])
