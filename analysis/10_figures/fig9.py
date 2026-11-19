from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig34.py').read().split("if __name__=='__main__':")[0])
A=pd.read_csv(D+'asia_combos.csv'); A=A[(A.SSP=='SSP2')&(A.level=='A1')&(A.P=='P0')].set_index(['scenario','year'])
T=pd.read_csv(D+'airtight_ssp_ts.csv'); T=T[T.SSP=='SSP2']
SC={'Current Policies':'#c44e4e','Pledge':'#2f6db5','Pledge+':'#2a9d8f','Maximum Feasible':'#7a4fa0'}
CS,CL='#9fb9da','#e2bfd6'; DS,DL='#2f6db5','#c77dab'
fig=plt.figure(figsize=(W,5.6))
g1=fig.add_gridspec(1,2,left=0.12,right=0.98,top=0.955,bottom=0.6,wspace=0.12)
g2=fig.add_gridspec(1,3,left=0.1,right=0.965,top=0.41,bottom=0.19,wspace=0.55)
labs=['Current\nPolicies','Insul.\nsensible','Insul.\nlatent','Airtight\nsensible','Airtight\nlatent','E4']
for k,y in enumerate([2050,2100]):
    a=fig.add_subplot(g1[0,k]); c=A.loc[('S1',y)]; u=A.loc[('S4U',y)]; f=A.loc[('S4',y)]
    steps=[('d',u.E_Qsensible-c.E_Qsensible,DS,False),('d',u.E_Qlatent-c.E_Qlatent,DL,False),('d',f.E_Qsensible-u.E_Qsensible,DS,True),('d',f.E_Qlatent-u.E_Qlatent,DL,True)]
    a.bar(0,c.E_Qsensible,color=CS,width=0.7); a.bar(0,c.E_Qlatent,bottom=c.E_Qsensible,color=CL,width=0.7); cur=c.E_Qcooling
    a.text(0,cur+30,f'{cur:.0f}',ha='center',fontsize=6.5,fontweight='bold')
    for j,(_,v,col,h) in enumerate(steps,1):
        a.bar(j,v,bottom=cur,color=col,width=0.7,hatch='////' if h else None,edgecolor='white' if h else col,lw=0)
        a.text(j,max(cur,cur+v)+30,f'{v:+.0f}',ha='center',fontsize=6.3,color=col); cur+=v
    a.bar(5,f.E_Qsensible,color=CS,width=0.7); a.bar(5,f.E_Qlatent,bottom=f.E_Qsensible,color=CL,width=0.7)
    a.text(5,f.E_Qcooling+30,f'{f.E_Qcooling:.0f}',ha='center',fontsize=6.5,fontweight='bold')
    a.set_xticks(range(6)); a.set_xticklabels(labs,fontsize=5.8); a.grid(axis='x',visible=False); a.set_ylim(0,2500)
    a.set_title(('a  ' if k==0 else '')+str(y),loc='left',fontweight='bold',fontsize=8.5)
    if k==0: a.set_ylabel('Cooling electricity (TWh yr$^{-1}$)')
    else: a.set_yticklabels([])
h=[Patch(color=CS,label='Sensible load'),Patch(color=CL,label='Latent load'),Patch(color=DS,label='Change in sensible'),Patch(color=DL,label='Change in latent'),Patch(facecolor='white',edgecolor=INK2,hatch='////',label='Airtightness step')]
fig.legend(handles=h,ncol=5,loc='upper center',bbox_to_anchor=(0.55,0.53),fontsize=6.3,handlelength=1,columnspacing=0.7,handletextpad=0.3)
from matplotlib.lines import Line2D
b=fig.add_subplot(g2[0,0]); c2=fig.add_subplot(g2[0,1]); d=fig.add_subplot(g2[0,2])
for s,col in SC.items():
    for env,ls in [('with','-'),('without','--')]:
        x=T[(T.scen==s)&(T.env==env)].sort_values('year')
        if s=='Current Policies' and env=='without': continue
        b.plot(x.year,x.E,color=col,ls=ls,lw=1.2)
        yy=np.arange(2022,2101); cum=np.cumsum(np.interp(yy,x.year.values,x.tot.values))/1e3; c2.plot(yy,cum,color=col,ls=ls,lw=1.2)
    if s!='Current Policies':
        w=T[(T.scen==s)&(T.env=='with')].set_index('year').sort_index(); o=T[(T.scen==s)&(T.env=='without')].set_index('year').sort_index()
        d.plot(w.index,(o.E/w.E-1)*100,color=col,lw=1.2); d.plot(w.index,(o.tot/w.tot-1)*100,color=col,lw=1.0,ls=':')
b.set_ylabel('Electricity (TWh yr$^{-1}$)',fontsize=7); c2.set_ylabel('Cumulative emissions\nfrom 2022, G-NDC (Gt)',fontsize=7); d.set_ylabel('Increase without latent\ncontrol (%)',fontsize=7)
for ax,l in [(b,'b'),(c2,'c'),(d,'d')]: ax.set_xlim(2020,2101); ax.set_xticks([2020,2060,2100]); ax.set_ylim(bottom=0); ax.set_title(l,loc='left',fontweight='bold',fontsize=8.5)
hl=[Line2D([],[],color=c,lw=1.4,label=s) for s,c in SC.items()]+[Line2D([],[],color=INK2,ls='-',label='Full envelope'),Line2D([],[],color=INK2,ls='--',label='Without latent control (E2i–EXi)'),Line2D([],[],color=INK2,ls=':',label='Emissions in (d)')]
fig.legend(handles=hl,loc='lower center',bbox_to_anchor=(0.54,0.0),fontsize=6.3,handlelength=2,ncol=4,columnspacing=0.8)
fig.savefig('Fig9_latent.png',dpi=300)
