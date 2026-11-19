from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Fig. S10: emission factors of electricity supply (input), AR6 medians by case.
# Input: <results_root>/emissions/ef_country.csv (built by analysis/03_emissions/build_ef.py from the AR6 Scenarios Database).
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
exec(open(HERE+'/fig34.py').read().split('def fig3')[0])
S_=EMIS+''
d=pd.read_csv(S_+'ef_country.csv')
paths=d.groupby(['case','region','year']).agg(ef=('ef_g_per_kwh','first'),n=('n','first'),countries=('iso3',lambda s:','.join(sorted(set(s))))).reset_index()
paths.to_csv('FigS_ef_data.csv',index=False)
LAB={'CHN':'China','IND':'India','IDN':'Indonesia','JPN':'Japan','KOR':'Korea','TWN':'Taiwan',
     'R10CHINA+':'R10 China+ (Mongolia)','R10INDIA+':'R10 India+ (other South Asia)','R10REST_ASIA':'R10 Rest of Asia (other Southeast Asia)'}
COL={'CHN':'#c0392b','IND':'#e08a1e','IDN':'#2a9d8f','JPN':'#6a4c93','KOR':'#2f6db5','TWN':'#b5517f',
     'R10CHINA+':'#c0392b','R10INDIA+':'#e08a1e','R10REST_ASIA':'#2a9d8f'}
CASE=[('CurrentPolicies','G-CP (current policies)'),('NDC','G-NDC'),('NetZero','G-NZ (net zero)')]
fig,axs=plt.subplots(1,3,figsize=(W,2.6),sharey=True); fig.subplots_adjust(left=0.1,right=0.99,top=0.9,bottom=0.33,wspace=0.08)
for ax,(c,t),l in zip(axs,CASE,'abc'):
    for r in LAB:
        z=paths[(paths.case==c)&(paths.region==r)].sort_values('year')
        ax.plot(z.year,z.ef,color=COL[r],lw=1.2,ls='--' if r.startswith('R10') else '-')
    ax.set_title(f'{l}  {t}',loc='left',fontsize=7.5,fontweight='bold',pad=3); ax.set_xlim(2020,2100); ax.set_xticks([2030,2060,2090]); ax.set_ylim(0,900)
axs[0].set_ylabel('Emission factor (g CO$_2$ kWh$^{-1}$)',fontsize=7)
h=[Line2D([],[],color=COL[r],lw=1.2,ls='--' if r.startswith('R10') else '-',label=LAB[r]) for r in LAB]
fig.legend(handles=h,ncol=3,loc='lower center',bbox_to_anchor=(0.54,0.0),fontsize=6.2,handlelength=2)
fig.savefig('FigS_ef.png',dpi=300); plt.close(fig)
print(paths[paths.year.isin([2022,2050])].pivot_table(index='region',columns=['case','year'],values='ef').round(0))
