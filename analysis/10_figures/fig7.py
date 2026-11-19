from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
L=pd.read_csv(D+'lever_emis_asia.csv',index_col=0)
def cs(s,end): yy=np.arange(2022,end+1); return np.interp(yy,s.index.values.astype(float),s.values.astype(float)).sum()
lev=[('env_S2','Envelope E2','#9ecae1','-'),('env_S3','Envelope E3','#4292c6','-'),('env_S4','Envelope E4','#2171b5','-'),('env_TC','Envelope EX','#08306b','-'),
 ('eff_A2','AC efficiency A2','#74c476','--'),('eff_A3','AC efficiency A3','#238b45','--'),('ref_A2','Refrigerant A2','#e3a0c0','-.'),('ref_A3','Refrigerant A3','#b5517f','-.'),
 ('sp_P1','Set-point T26','#fdae6b',':'),('sp_P2','Set-point T28','#e6550d',':'),('grid_NDC','Grid G-NDC','#9a9893','-')]
fig=plt.figure(figsize=(W,6.3)); gs=fig.add_gridspec(1,2,wspace=0.06,left=0.25,right=0.97,top=0.955,bottom=0.56); gs2=fig.add_gridspec(1,1,left=0.13,right=0.97,top=0.43,bottom=0.07)
y=np.arange(len(lev))[::-1]
for k,end in enumerate([2050,2100]):
    a=fig.add_subplot(gs[0,k]); base=cs(L['Current Policies'],end)/1e3
    for yy,(c,lab,col,ls) in zip(y,lev):
        v=(cs(L[c],end)-cs(L['Current Policies'],end))/1e3
        a.barh(yy,v,color=col,height=0.72,lw=0); a.text(v-abs(v)*0.03-0.05*(1 if end==2050 else 3),yy,f'{v:.1f}',ha='right',va='center',fontsize=6.5)
    a.axvline(0,color=INK2,lw=0.6); a.grid(axis='y',visible=False)
    a.set_title((('a  ' if k==0 else '')+f'2022–{end}'),loc='left',fontweight='bold',fontsize=8.5); a.text(1.0,1.012,f'CP: {base:.1f} Gt',transform=a.transAxes,ha='right',va='bottom',fontsize=6.5,color=INK2)
    a.set_xlim(-5.6 if end==2050 else -18,0.3); a.set_yticks(y)
    a.set_yticklabels([l[1] for l in lev] if k==0 else []); a.tick_params(axis='y',length=0)
fig.text(0.61,0.505-0.0,'Change in cumulative emissions relative to Current Policies (Gt CO$_2$-eq)',ha='center',fontsize=7.5)
b=fig.add_subplot(gs2[0,0]); yy=np.arange(2022,2101)
for c,lab,col,ls in lev:
    d=np.interp(yy,L.index.values.astype(float),(L[c]-L['Current Policies']).values.astype(float)); b.plot(yy,np.cumsum(d)/1e3,color=col,ls=ls,lw=1.3 if c!='grid_NDC' else 1.8,label=lab)
b.axhline(0,color=INK2,lw=0.6); b.axvline(2050,color=INK2,lw=0.6,ls='--'); b.set_xlim(2022,2100)
b.set_ylabel('Cumulative change since 2022\n(Gt CO$_2$-eq)'); b.set_title('b',loc='left',fontweight='bold',fontsize=9)
b.legend(ncol=2,loc='lower left',fontsize=6.4,handlelength=2.2,columnspacing=1)
fig.savefig('Fig7_measures.png',dpi=300)
