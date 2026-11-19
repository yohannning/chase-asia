from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig8_10.py').read().split("# Fig 8 regional")[0])
plt.rcParams['hatch.linewidth']=0.35
RC={'Asia':'#0b0b0b','East Asia':'#c0504d','Southeast Asia':'#2f6db5','South Asia':'#d9822b'}
fig=plt.figure(figsize=(W,5.6))
axs=[]
for i in range(3):
    ax=fig.add_axes([0.07+i*0.32+0.02,0.585,0.25,0.28],projection='ternary',ternary_sum=100)
    ax.set_ternary_lim(40,100,0,60,0,60)
    ax.set_tlabel('AC use (%)',fontsize=6.3); ax.set_llabel('Grid (%)',fontsize=6.3); ax.set_rlabel('Envelope (%)',fontsize=6.3)
    for a_ in [ax.taxis,ax.laxis,ax.raxis]: a_.set_tick_params(labelsize=5.2); a_.set_label_position('tick1'); a_.set_label_rotation_mode('axis')
    ax.grid(color='#e6e5e1',lw=0.4); axs.append(ax)
    if i>0: ax.set_tlabel(''); ax.set_llabel(''); ax.set_rlabel('')
for ax,sc,l in zip(axs,SCN,'abc'):
    for rg,cs in REG.items():
        for iso in cs:
            if iso=='MNG': continue
            tline(ax,agg([iso],sc),RC[rg],lw=0.85,mk=False)
    for line in ax.lines: line.set_alpha(0.3)
    for rg,c in RC.items():
        cs=ALL if rg=='Asia' else REG[rg]; d=agg(cs,sc)
        ax.plot(d.ac,d.grid,d.env,color=c,lw=1.8 if rg=='Asia' else 1.5,ls='--' if rg=='Asia' else '-',zorder=3)
        for y,m,fc in [(2030,'o','white'),(2050,'s',c),(2100,'^',c)]:
            r=d[d.year==y]; ax.scatter(r.ac,r.grid,r.env,marker=m,s=13,facecolor=fc,edgecolor=c if fc=='white' else 'k',lw=0.7 if fc=='white' else 0.4,zorder=5)
    ax.set_title(f'({l}) {sc}',loc='left',fontsize=7.5,pad=24,x=-0.1)
h=[Line2D([],[],color=c,lw=1.5,ls='--' if r=='Asia' else '-',label=r) for r,c in RC.items()]+[Line2D([],[],color=INK2,lw=0.85,alpha=0.5,label='Countries')]+[Line2D([],[],marker='o',color=INK2,mfc='white',ls='',label='2030'),Line2D([],[],marker='s',color=INK2,mec='k',ls='',label='2050'),Line2D([],[],marker='^',color=INK2,mec='k',ls='',label='2100')]
fig.legend(handles=h,loc='upper center',bbox_to_anchor=(0.53,0.535),fontsize=6.2,ncol=8,columnspacing=0.8,handlelength=1.5,handletextpad=0.3)
# bottom: time series Pledge+ vs CP
R={'East Asia':['CHN','JPN','KOR','TWN','MNG'],'Southeast Asia':['IDN','THA','VNM','PHL','MYS','KHM','LAO','TLS'],'South Asia':['IND','PAK','BGD','NPL','LKA','BTN']}
reg={i:r for r,l in R.items() for i in l}
d0=pd.read_csv(D+'emis_lever_country.csv'); d0=d0[d0.scen=='Pledge+']; d0['reg']=d0.iso3.map(reg)
gg=-d0.groupby(['reg','year'])[['env_Mt','eq_Mt','sp_Mt','ref_Mt']].sum()
e=pd.read_csv(EMIS+'emissions_country.csv'); e=e[(e.SSP=='SSP2')&(e.access=='no')&(e.scen=='Current Policies')&(e.ef_case=='CurrentPolicies')]; e['reg']=e.iso3.map(reg)
gg['grid_Mt']=e.groupby(['reg','year']).tot_Mt.sum()-d0.groupby(['reg','year']).cp_Mt.sum()
cols=['#9ecae1','#2f6db5','#7fbf7b','#e08a1e','white']; labs=['Envelope','AC efficiency','Set-point','Refrigerant','Electricity decarbonization (G-NDC)']
bx=[fig.add_axes([0.10+i*0.305,0.13,0.24,0.27]) for i in range(3)]
for ax,rg,lt in zip(bx,R,'def'):
    t=gg.loc[rg].clip(lower=0).rolling(3,center=True,min_periods=1).mean(); t=t[t.index>=2025]
    st=ax.stackplot(t.index,[t.iloc[:,k] for k in range(5)],colors=cols,labels=labs,lw=0)
    st[4].set_hatch('//////'); st[4].set_edgecolor('#9a9a9a'); st[4].set_linewidth(0)
    ax.axvline(2050,color=INK2,lw=0.6,ls='--'); ax.set_xlim(2025,2100); ax.set_xticks([2025,2050,2075,2100]); ax.set_ylim(0,None)
    ax.tick_params(labelsize=6.3); ax.grid(axis='x',visible=False); ax.set_title(f'({lt}) {rg}',loc='left',fontsize=7.5)
bx[0].set_ylabel('Reduction (Mt CO$_2$-eq yr$^{-1}$)',fontsize=6.8)
hh,ll=bx[0].get_legend_handles_labels()
fig.legend(hh,ll,loc='lower center',ncol=5,fontsize=6,frameon=False,bbox_to_anchor=(0.54,0.0),handlelength=1.4,columnspacing=0.9)
fig.text(0.01,0.955,'Relative to No Action',fontsize=7.5,fontweight='bold',color=INK2)
fig.text(0.01,0.44,'Pledge+ relative to Current Policies',fontsize=7.5,fontweight='bold',color=INK2)
fig.savefig('Fig_mix.png',dpi=300)
