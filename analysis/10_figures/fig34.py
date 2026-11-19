from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.colors as mc
D=FIG
INK2='#52514e'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.edgecolor':INK2,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':'#e6e5e1','grid.linewidth':0.5,'axes.axisbelow':True,'legend.frameon':False,'axes.linewidth':0.6,
 'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.labelsize':8,'legend.fontsize':7.5})
W=5.4
REG={'East Asia':['CHN','JPN','TWN','KOR','MNG'],'Southeast Asia':['IDN','THA','VNM','MYS','PHL','KHM','LAO','TLS'],'South Asia':['IND','PAK','BGD','NPL','LKA','BTN']}
NAME={'CHN':'China','JPN':'Japan','TWN':'Taiwan','KOR':'Korea','MNG':'Mongolia','IDN':'Indonesia','THA':'Thailand','VNM':'Viet Nam','MYS':'Malaysia','PHL':'Philippines','KHM':'Cambodia','LAO':'Lao PDR','TLS':'Timor-Leste','IND':'India','PAK':'Pakistan','BGD':'Bangladesh','NPL':'Nepal','LKA':'Sri Lanka','BTN':'Bhutan'}
C_T,C_S,C_I,C_H='#c0392b','#e08a1e','#7f8c8d','#2e86c1'
C_E='#6a4c93'; C_IND='#1b7a6e'; C_DIR='#9fd3c7'

def fig3(emis=None):
    L=pd.read_csv(D+'load_composition.csv'); L=L[(L.ssp=='ssp245')&(L.year==2020)].set_index('iso3')
    b=pd.read_csv(D+'redo/country_baseline.csv'); E=b[(b.SSP=='SSP2')&(b.year==2020)].set_index('iso3')['mean']
    rows=[('Asia (19)',sum(REG.values(),[]),True)]
    for r,cs in REG.items():
        rows.append((r,cs,True)); cs2=sorted(cs,key=lambda c:-E[c]); rows+= [(NAME[c],[c],False) for c in cs2]
    def agg(cs):
        e=E[cs]; sh={k:(L.loc[cs,k]/L.loc[cs,'total']*e).sum()/e.sum()*100 for k in 'TSIH'}; return sh,e.sum()
    fig=plt.figure(figsize=(W,4.6))
    gs=fig.add_gridspec(1,3,width_ratios=[1.35,1,1],wspace=0.08,left=0.17,right=0.98,top=0.965,bottom=0.17)
    a1,a2,a3=[fig.add_subplot(gs[0,i]) for i in range(3)]
    n=len(rows); y=np.arange(n)
    for i,(lab,cs,bold) in enumerate(rows):
        sh,e=agg(cs); left=0
        for k,c in zip('TSIH',[C_T,C_S,C_I,C_H]):
            a1.barh(i,sh[k],left=left,color=c,height=0.75,lw=0)
            if sh[k]>=9: a1.text(left+sh[k]/2,i,f'{sh[k]:.0f}',ha='center',va='center',fontsize=6,color='white')
            left+=sh[k]
        a2.barh(i,e,color=C_E,height=0.75,lw=0)
        a2.text(max(e,0.1)*1.15,i,(f'{e:.0f}' if e>=10 else f'{e:.1f}') if e>=0.1 else '<0.1',va='center',fontsize=6)
        if emis is not None:
            ind=emis.loc[cs,'ind'].sum(); dr=emis.loc[cs,'dir'].sum(); t=ind+dr
            a3.barh(i,ind,color=C_IND,height=0.75,lw=0); a3.barh(i,dr,left=ind,color=C_DIR,height=0.75,lw=0)
            a3.text(max(t,0.1)*1.15,i,(f'{t:.0f}' if t>=10 else f'{t:.1f}') if t>=0.1 else '<0.1',va='center',fontsize=6)
    for a in (a1,a2,a3):
        a.set_ylim(n-0.4,-0.6); a.grid(axis='y',visible=False)
        for i,(lab,cs,bold) in enumerate(rows):
            if bold and i>0: a.axhline(i-0.5,color=INK2,lw=0.5)
    a1.set_yticks(y); a1.set_yticklabels([r[0] for r in rows],fontsize=7)
    for t,r in zip(a1.get_yticklabels(),rows):
        if r[2]: t.set_fontweight('bold')
    for a in (a2,a3): a.set_yticks(y); a.set_yticklabels([]); a.tick_params(axis='y',length=0); a.set_xscale('log'); a.set_xlim(0.1,5000); a.set_xticks([0.1,10,1000]); a.set_xticklabels(['0.1','10','1000']); a.minorticks_off(); a.spines['left'].set_visible(False)
    a1.set_xlim(0,100); a1.set_xticks([0,25,50,75]); a1.set_xlabel('Share of cooling load (%)')
    a2.set_xlabel('Electricity (TWh)'); a3.set_xlabel('Emissions (Mt CO$_2$-eq)')
    for a,l in zip((a1,a2,a3),'abc'): a.set_title(l,loc='left',fontweight='bold',fontsize=9,pad=3)
    h1=[Patch(color=C_T,label='Temperature'),Patch(color=C_S,label='Solar'),Patch(color=C_I,label='Internal gains'),Patch(color=C_H,label='Humidity')]
    h2=[Patch(color=C_IND,label='Indirect'),Patch(color=C_DIR,label='Direct')]
    fig.legend(handles=h1+[Patch(color=C_E,label='Electricity')]+h2,ncol=7,loc='upper center',bbox_to_anchor=(0.55,0.065),fontsize=6.8,handlelength=0.9,columnspacing=0.7,handletextpad=0.4)
    fig.savefig('Fig3_status2020.png',dpi=300); plt.close(fig)


def figmap():
    fig=plt.figure(figsize=(W,3.7)); a4=fig.add_axes([0.1,0.1,0.72,0.86]); a4.grid(False)
    m=np.load(D+'r104_map.npz'); Q,Qw,lat,lon,mask=m['Q'][0],m['Qw'][0],m['lat'],m['lon'],m['mask']
    study=Q>0
    val=np.where(study&(Qw>=20),(Q-Qw)/np.where(Qw>0,Qw,1)*100,np.nan)
    low=np.where(study&(Qw<20),1.0,np.nan)
    ext=[lon[0]-0.25,lon[-1]+0.25,lat[-1]-0.25,lat[0]+0.25]
    a4.imshow(low,extent=ext,cmap=mc.ListedColormap(['#dcdbd7']),origin='upper',interpolation='nearest')
    im=a4.imshow(val,extent=ext,cmap='Blues',vmin=0,vmax=40,origin='upper',interpolation='nearest')
    LON,LAT=np.meshgrid(lon,lat)
    for v in np.unique(mask):
        if v==0: continue
        a4.contour(LON,LAT,(mask==v).astype(float),levels=[0.5],colors='#3a3a38',linewidths=0.35)
    a4.set_xlim(60,150); a4.set_ylim(-11,54); a4.set_aspect('equal')
    a4.set_xlabel('Longitude (°E)'); a4.set_ylabel('Latitude (°N)')
    cb=fig.colorbar(im,cax=fig.add_axes([0.86,0.18,0.025,0.7]),extend='max'); cb.set_label('Increase in cooling load\nfrom humidity (%)',fontsize=7.5); cb.ax.tick_params(labelsize=7)
    

    fig.savefig('Fig4_humidity_map.png',dpi=300,bbox_inches='tight'); plt.close(fig)

def fig4a(ax):
    r=pd.read_csv(D+'r101_frozen_by_ssp.csv')
    col={'SSP1':'#2a9d8f','SSP2':'#2f6db5','SSP3':'#c44e4e','SSP5':'#e07b2a'}
    for s,c in col.items():
        x=r[r.SSP==s]; ax.fill_between(x.year,x['min']/1e3,x['max']/1e3,color=c,alpha=0.18,lw=0); ax.plot(x.year,x['mean']/1e3,color=c,lw=1.4,label=s)
    ax.set_xlim(2020,2101); ax.set_ylim(0); ax.set_ylabel('Cooling electricity (PWh yr$^{-1}$)')
    ax.legend(loc='upper left',title='Line: GCM mean; band: range',title_fontsize=7)

def emis2020():
    e=pd.read_csv(EMIS+'emissions_country.csv')
    x=e[(e.SSP=='SSP2')&(e.year==2020)&(e.access=='no')&(e.scen=='Current Policies')&(e.ef_case=='CurrentPolicies')].set_index('iso3')
    return pd.DataFrame({'ind':x.ind_Mt,'dir':x.dir_Mt})
if __name__=='__main__':
    em=emis2020(); fig3(em); figmap()
    fig,ax=plt.subplots(figsize=(W,2.6)); fig4a(ax); fig.tight_layout(); fig.savefig('Fig4a_test.png',dpi=200)

def decomp(years=(2050,2070,2100)):
    g=pd.read_csv(HUM+'growth_cf2020_ID_all.csv')
    e=pd.read_csv(EMIS+'emissions_country.csv')
    b=e[(e.SSP=='SSP2')&(e.year==2022)&(e.access=='no')&(e.scen=='Current Policies')&(e.ef_case=='CurrentPolicies')].set_index('iso3')
    out=[]
    for rname,cs in [('Asia (19)',sum(REG.values(),[]))]+list(REG.items()):
        for y in years:
            gg=g[(g.year==y)&(g.iso3.isin(cs))].drop(columns=['iso3','year']).sum()
            I22,D22=b.loc[cs,'ind_Mt'].sum(),b.loc[cs,'dir_Mt'].sum()
            socT=gg.soc50-(I22+D22); socD=gg.D_soc-D22
            ownD=0.5*((gg.D_cmc-gg.D_soc)+(gg.D_full-gg.D_qcl)); ownT=gg.clim_own
            fs=gg.clim_load_temp/gg.clim_load
            senT=gg.clim_load_temp+ownT*fs; latT=gg.clim_load_hum+ownT*(1-fs)
            senD=ownD*(senT-gg.clim_load_temp)/ownT if ownT else 0; latD=ownD*(latT-gg.clim_load_hum)/ownT if ownT else 0
            out.append(dict(reg=rname,year=y,baseI=I22,baseD=D22,socI=socT-socD,socD=socD,senI=senT-senD,senD=senD,latI=latT-latD,latD=latD,full=gg.full50))
    return pd.DataFrame(out)

def light(c,f=0.5):
    r=np.array(mc.to_rgb(c)); return tuple(r+(1-r)*f)

COL={'SSP1':'#2a9d8f','SSP2':'#2f6db5','SSP3':'#c44e4e','SSP5':'#e07b2a'}
def fig4():
    fig,(a,b)=plt.subplots(2,1,figsize=(W,5.0),sharex=True,gridspec_kw=dict(hspace=0.12))
    fig4a(a); a.set_title('a',loc='left',fontweight='bold',fontsize=9); a.set_xlabel('')
    r=pd.read_csv(D+'r101_frozen_by_ssp.csv')
    e=pd.read_csv(EMIS+'emissions_asia.csv'); e=e[(e.scen=='Frozen')&(e.access=='no')&(e.ef_case=='NDC')]
    for s,c in COL.items():
        x=e[e.SSP==s].sort_values('year'); rr=r[r.SSP==s].set_index('year').reindex(x.year)
        lo=x.ind_Mt.values*(rr['min']/rr['mean']).values+x.dir_Mt.values; hi=x.ind_Mt.values*(rr['max']/rr['mean']).values+x.dir_Mt.values
        b.fill_between(x.year,lo/1e3,hi/1e3,color=c,alpha=0.18,lw=0); b.plot(x.year,x.tot_Mt/1e3,color=c,lw=1.4,label=s)
    b.set_ylim(0); b.set_ylabel('Emissions (Gt CO$_2$-eq yr$^{-1}$)'); b.set_title('b',loc='left',fontweight='bold',fontsize=9)
    a.legend().remove()
    b.legend(loc='upper left',title='Line: GCM mean; band: range',title_fontsize=7)
    fig.subplots_adjust(left=0.11,right=0.97,top=0.96,bottom=0.07)
    fig.savefig('Fig4_noaction.png',dpi=300); plt.close(fig)
fig4()
