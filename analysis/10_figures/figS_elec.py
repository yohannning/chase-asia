from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Supplementary Fig. S5: cooling electricity of the combined scenarios (SSP2, no expanded access)
# Input: <results_root>/emissions/emissions_asia.csv (TWh does not depend on the grid case; NDC rows used)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
e=pd.read_csv(EMIS+'emissions_asia.csv'); e=e[(e.SSP=='SSP2')&(e.access=='no')&(e.ef_case=='NDC')]
t=e.pivot_table(index='year',columns='scen',values='TWh')/1000
SC=[('Frozen','No Action','#9a9893'),('Current Policies','Current Policies','#c44e4e'),('Pledge','Pledge','#2f6db5'),('Pledge+','Pledge+','#2a9d8f'),('Maximum Feasible','Maximum Feasible','#7a4fa0')]
fig,(a,b)=plt.subplots(1,2,figsize=(W,2.6),gridspec_kw={'width_ratios':[1,1.15]}); fig.subplots_adjust(left=0.09,right=0.99,top=0.9,bottom=0.2,wspace=0.28)
for k,n,c in SC: a.plot(t.index,t[k],color=c,lw=1.5,label=n)
a.set_xlim(2020,2100); a.set_ylim(0,None); a.set_ylabel('Cooling electricity (PWh yr$^{-1}$)'); a.legend(fontsize=6.2,frameon=False); a.set_title('(a)',loc='left',fontsize=8); a.grid(axis='x',visible=False)
x=np.arange(len(SC))
for i,(k,n,c) in enumerate(SC):
    for j,(y,h,al) in enumerate([(2050,None,1),(2100,'////',0.5)]):
        v=t.loc[y,k]/t.loc[2022,k]; b.bar(i+(j-0.5)*0.38,v,0.36,color=c,alpha=al,hatch=h,edgecolor='white',lw=0)
        b.text(i+(j-0.5)*0.38,v+0.1,f'{v:.2f}',ha='center',fontsize=5.5)
b.axhline(1,color=INK2,lw=0.7); b.set_xticks(x); b.set_xticklabels(['No\nAction','Current\nPolicies','Pledge','Pledge+','Max.\nFeasible'],fontsize=6.3)
b.set_ylabel('Relative to 2022'); b.set_title('(b) 2050 (solid) and 2100 (hatched)',loc='left',fontsize=8); b.grid(axis='x',visible=False)
fig.savefig('FigS_electricity_combined.png',dpi=300)
t.to_csv('FigS_electricity_combined_data.csv')
