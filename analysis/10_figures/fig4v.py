from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
COL={'SSP1':'#2a9d8f','SSP2':'#2f6db5','SSP3':'#c44e4e','SSP5':'#e07b2a'}
E=pd.read_csv(EMIS+'emissions_country.csv'); E=E[(E.scen=='Frozen')&(E.access=='no')&(E.ef_case=='NDC')&(E.year!=2022)]
CB=pd.read_csv(D+'redo/country_baseline.csv')
# V1: Asia top, 3 regions bottom
fig=plt.figure(figsize=(W,4.8)); gs=fig.add_gridspec(2,3,height_ratios=[1.15,1],hspace=0.38,wspace=0.32)
a0=fig.add_subplot(gs[0,:]); a0.set_title('a  Asia',loc='left',fontweight='bold',fontsize=8.5)
r=pd.read_csv(D+'r101_frozen_by_ssp.csv'); EA=E.groupby(['SSP','year'])[['ind_Mt','dir_Mt','tot_Mt']].sum().reset_index(); yy=np.arange(2022,2101)
for s_,c in COL.items():
    x=EA[EA.SSP==s_].sort_values('year'); rr=r[r.SSP==s_].set_index('year').reindex(x.year)
    lo=x.ind_Mt.values*(rr['min']/rr['mean']).values+x.dir_Mt.values; hi=x.ind_Mt.values*(rr['max']/rr['mean']).values+x.dir_Mt.values
    f=lambda v: np.cumsum(np.interp(yy,x.year,v))/1e3
    a0.fill_between(yy,f(lo),f(hi),color=c,alpha=0.18,lw=0); a0.plot(yy,f(x.tot_Mt.values),color=c,lw=1.4,label=s_)
a0.set_xlim(2020,2101); a0.set_ylim(0)
a0.legend(loc='upper left',fontsize=6.8,title='Line: GCM mean; band: range',title_fontsize=6.3)
for k,((rn,cs),l) in enumerate(zip(REG.items(),'bcd')):
    a=fig.add_subplot(gs[1,k])
    x=E[E.iso3.isin(cs)].groupby(['SSP','year']).TWh.sum().reset_index()
    cb=CB[CB.iso3.isin(cs)].groupby(['SSP','year'])[['mean','min','max']].sum()
    for s_,c in COL.items():
        xx=x[x.SSP==s_].set_index('year'); q=cb.loc[s_].reindex(xx.index)
        a.fill_between(xx.index,xx.TWh*q['min']/q['mean']/1e3,xx.TWh*q['max']/q['mean']/1e3,color=c,alpha=0.18,lw=0)
        a.plot(xx.index,xx.TWh/1e3,color=c,lw=1.2)
    a.set_ylim(0); a.set_xlim(2020,2101); a.set_xticks([2020,2060,2100]); a.set_title(f'{l}  {rn}',loc='left',fontweight='bold',fontsize=7.5)
    if k==0: a.set_ylabel('Cooling electricity\n(PWh yr$^{-1}$)',fontsize=7.5)
a0.set_ylabel('Cumulative emissions\nfrom 2022 (Gt CO$_2$-eq)',fontsize=7.5)
fig.subplots_adjust(left=0.12,right=0.98,top=0.95,bottom=0.07)
fig.savefig('Fig4_v1_regions.png',dpi=300); plt.close(fig)
# V2: a electricity, b cumulative emissions
fig,(a,b)=plt.subplots(2,1,figsize=(W,5.0),sharex=True,gridspec_kw=dict(hspace=0.12))
fig4a(a); a.set_title('a',loc='left',fontweight='bold',fontsize=9); a.set_xlabel('')
r=pd.read_csv(D+'r101_frozen_by_ssp.csv')
EA=E.groupby(['SSP','year'])[['ind_Mt','dir_Mt','tot_Mt']].sum().reset_index()
yy=np.arange(2022,2101)
for s,c in COL.items():
    x=EA[EA.SSP==s].sort_values('year'); rr=r[r.SSP==s].set_index('year').reindex(x.year)
    lo=x.ind_Mt.values*(rr['min']/rr['mean']).values+x.dir_Mt.values; hi=x.ind_Mt.values*(rr['max']/rr['mean']).values+x.dir_Mt.values
    f=lambda v: np.cumsum(np.interp(yy,x.year,v))/1e3
    b.fill_between(yy,f(lo),f(hi),color=c,alpha=0.18,lw=0); b.plot(yy,f(x.tot_Mt.values),color=c,lw=1.4,label=s)
b.set_ylim(0); b.set_ylabel('Cumulative emissions from 2022\n(Gt CO$_2$-eq)'); b.set_title('b',loc='left',fontweight='bold',fontsize=9)
fig.subplots_adjust(left=0.13,right=0.97,top=0.96,bottom=0.07)
fig.savefig('Fig4_v2_cumulative.png',dpi=300); plt.close(fig)
for s in COL:
    x=EA[EA.SSP==s]; print(s, round(np.interp(yy,x.year,x.tot_Mt).sum()/1e3,1), round(np.interp(np.arange(2022,2051),x.year,x.tot_Mt).sum()/1e3,1))
