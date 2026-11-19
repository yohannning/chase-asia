from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Supplementary figure: humidity share of the cooling load over time (No Action / base-year envelope, SSP2-4.5)
# Inputs: <results_root>/tables/load_composition.csv (Shapley components T,H,S,I by country-year-SSP)
#         <results_root>/emissions/emissions_country.csv (No Action = 'Frozen' electricity for weights)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
L=pd.read_csv(D+'load_composition.csv'); L=L[L.ssp=='ssp245']
L['share']=L.H/L.total*100
E=pd.read_csv(EMIS+'emissions_country.csv'); E=E[(E.SSP=='SSP2')&(E.access=='no')&(E.scen=='Frozen')&(E.ef_case=='NDC')][['iso3','year','TWh']]
ISO=['CHN','JPN','KOR','TWN','MNG','IND','PAK','BGD','NPL','LKA','BTN','IDN','THA','VNM','PHL','MYS','KHM','LAO','TLS']
L=L[L.iso3.isin(ISO)].merge(E,on=['iso3','year'],how='left')
asia=L.groupby('year').apply(lambda g:(g.H.sum()/g.total.sum()*0+ (g.share*g.TWh).sum()/g.TWh.sum())).rename('share')
HL={'CHN':('#c0504d','China'),'IDN':('#2a9d8f','Indonesia'),'IND':('#d9822b','India'),'JPN':('#7a4fa0','Japan'),'KOR':('#c4648c','Korea'),'MYS':('#4c8c2b','Malaysia'),'PAK':('#8b5a2b','Pakistan'),'VNM':('#2f6db5','Viet Nam')}
fig,ax=plt.subplots(figsize=(W,3.2)); fig.subplots_adjust(left=0.1,right=0.98,top=0.97,bottom=0.13)
for iso,g in L.groupby('iso3'):
    if iso in HL or iso=='MNG': continue
    ax.plot(g.year,g.share,color='#c9c8c4',lw=0.7)
for iso,(c,n) in HL.items():
    g=L[L.iso3==iso]; ax.plot(g.year,g.share,color=c,lw=1.4,label=n)
ax.plot(asia.index,asia.values,color='k',lw=1.8,ls='--',label='Asia (electricity-weighted)')
ax.set_xlim(2020,2100); ax.set_ylim(0,27); ax.set_ylabel('Humidity share of cooling load (%)'); ax.grid(axis='x',visible=False)
ax.legend(ncol=3,fontsize=6.3,loc='lower left',frameon=False)
fig.savefig('FigS_humidity_share.png',dpi=300)
out=L[['iso3','year','share','TWh']].copy(); out.to_csv('FigS_humidity_share_data.csv',index=False)
pd.DataFrame({'year':asia.index,'asia_share':asia.values}).to_csv('FigS_humidity_share_asia.csv',index=False)
print(asia.round(1).loc[[2020,2050,2100]].to_dict())
