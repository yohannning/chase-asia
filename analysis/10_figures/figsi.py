from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
S=pd.read_csv(HUM+'cop_sensitivity.csv')
SC={'Current Policies':'#c44e4e','Pledge':'#2f6db5','Pledge+':'#2a9d8f','Maximum Feasible':'#7a4fa0'}
# S1 efficiency sensitivity
cases=['Base','A2-lite','Field d=0.13','Field d=0.41','A2-lite + d=0.41']; lab=['Base','A2-lite','In-use loss\n13%','In-use loss\n41%','A2-lite +\nloss 41%']
fig,ax=plt.subplots(figsize=(W,2.8)); x=np.arange(len(cases)); w=0.2
for k,(sc,c) in enumerate(SC.items()):
    v=S[(S.year==2050)&(S.scen==sc)&(S.ef==('CurrentPolicies' if sc=='Current Policies' else 'NDC'))].set_index('case').phi.reindex(cases)
    ax.bar(x+(k-1.5)*w,v,width=w,color=c,label=sc)
ax.axhline(0.32,color=INK2,lw=0.8,ls='--'); ax.text(4.45,0.335,'Target',ha='right',fontsize=6.5,color=INK2)
ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=7); ax.set_ylabel(r'$\phi^{\mathrm{GCP}}$ in 2050'); ax.grid(axis='x',visible=False)
ax.legend(ncol=4,fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,1.15),columnspacing=0.8)
fig.tight_layout(); fig.savefig('FigS_efficiency_sensitivity.png',dpi=300); plt.close(fig)
# (Fig. S2 is drawn by figS_delay2.py)
# S3 country airtightness: change in cooling electricity from airtightening (E4 - E4i), 2050, % of E4i
CE=pd.read_csv(D+'country_env.csv'); CE=CE[CE.year==2050].set_index(['iso3','scenario'])
ALL=[c for c in sum(REG.values(),[]) if c!='MNG']
rows=[]
for c in ALL:
    f=CE.loc[(c,'S4')]; u=CE.loc[(c,'S4U')]; b=u.E_Qcooling
    rows.append(dict(iso3=c,sen=100*(f.E_Qsensible-u.E_Qsensible)/b,lat=100*(f.E_Qlatent-u.E_Qlatent)/b))
inc=pd.DataFrame(rows).set_index('iso3'); inc['net']=inc.sen+inc.lat; inc=inc.sort_values('net',ascending=False)
fig,ax=plt.subplots(figsize=(W,3.6)); y=np.arange(len(inc))
ax.barh(y,inc.lat,color='#c77dab',height=0.7,label='Latent'); ax.barh(y,inc.sen,left=np.where(inc.sen<0,inc.lat,0),color='#2f6db5',height=0.7,label='Sensible')
ax.scatter(inc.net,y,marker='|',color='k',s=60,zorder=4,label='Net')
for i,(c,v) in enumerate(inc.net.items()): ax.text(min(inc.loc[c,'lat']+min(inc.loc[c,'sen'],0),0)-0.8,i,f'{v:.0f}',va='center',ha='right',fontsize=6.3)
ax.axvline(0,color=INK2,lw=0.6)
ax.set_yticks(y); ax.set_yticklabels([NAME[c] for c in inc.index],fontsize=7); ax.grid(axis='y',visible=False); ax.set_xlim(-24,6.5)
ax.set_xlabel('Change in cooling electricity from airtightening, E4 relative to E4i, 2050 (%)',fontsize=7.5)
ax.legend(fontsize=6.5,loc='lower left')
fig.tight_layout(); fig.savefig('FigS_airtight_country.png',dpi=300); plt.close(fig)
print(inc.round(1).to_string())