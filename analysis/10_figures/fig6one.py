from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
exec(open(HERE+'/fig5.py').read().split("fig,axs=plt.subplots")[0])
plt.rcParams['hatch.linewidth']=0.6
it=W.chain(False,'Pledge',True); ia=W.chain(True,'Pledge',True)
tot_a={i[1]:i[2]+i[3] for i in ia if i[0]=='tot'}
fig,a=plt.subplots(figsize=(5.4,3.9))
labs=draw(a,it)
pos={i[1]:j for j,i in enumerate(it)}
acc_map={'2050\nPledge':'2050\nPledge\n+ access','2050 Pledge\nNDC grid':'2050 Pledge\nNDC grid','2050 Pledge\nnet-zero grid':'2050 Pledge\nnet-zero grid'}
ymax=max(tot_a.values())
for k,ka in acc_map.items():
    j=pos[k]; base=it[j][2]+it[j][3]; top=tot_a[ka]
    a.bar(j,top-base,bottom=base,facecolor='white',edgecolor=W.ACC,hatch='////',width=0.72,lw=0.6)
    for tx in a.texts:
        if abs(tx.get_position()[0]-j)<1e-6 and tx.get_text()==f'{base:.0f}': tx.remove()
    if top-base>60:
        a.text(j,top+ymax*0.015,f'{top:.0f}',ha='center',fontsize=6.2,color=W.ACC,fontweight='bold')
        a.text(j,base-ymax*0.045,f'{base:.0f}',ha='center',fontsize=6.2,color='white',fontweight='bold')
    else:
        a.text(j,top+ymax*0.015,f'{base:.0f}',ha='center',fontsize=6.2,fontweight='bold')
        a.text(j,top+ymax*0.06,f'{top:.0f}',ha='center',fontsize=6.2,color=W.ACC,fontweight='bold')
a.set_ylim(0,max(a.get_ylim()[1],ymax*1.1))
a.set_ylabel('Emissions (Mt CO$_2$-eq yr$^{-1}$)')
h=[Patch(color=W.GI,label='Indirect'),Patch(color=W.GD,label='Direct (lighter shade in steps)'),Patch(color=W.RED,label='Socioeconomic'),Patch(color=W.CLM,label='Climate: sensible'),Patch(color='#c77dab',label='Climate: latent'),Patch(color=W.BLUE,label='Current Policies'),Patch(color=W.GREEN,label='Pledge'),Patch(color=W.ORG,label='Grid'),Patch(facecolor='white',edgecolor=W.ACC,hatch='////',label='Added with expanded access')]
fig.legend(handles=h,ncol=3,loc='lower center',bbox_to_anchor=(0.5,0.0),fontsize=6.6,handlelength=1.2,columnspacing=0.9)
fig.subplots_adjust(left=0.12,right=0.98,top=0.97,bottom=0.37)
fig.savefig('Fig6_waterfall_one.png',dpi=300)
print(tot_a)
