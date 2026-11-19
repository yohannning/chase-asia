from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Fig. S4: exposure map (from FigS_access_wbgt_map_orig.png, no source script) + regional exposed population and ownership gap
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageDraw
exec(open(HERE+'/fig34.py').read().split('def fig3')[0])
S=None
a=pd.read_csv(ACC+'cap_input_access.csv'); a=a[a.ssp=='SSP2']
R={'East Asia':REG['East Asia'],'Southeast Asia':REG['Southeast Asia'],'South Asia':REG['South Asia']}
rows=[]
for yr in [2020,2050]:
    y=a[a.year==yr]
    for r,cs in R.items():
        z=y[y.iso3.isin(cs)]; P=z['pop'].sum()
        exp=(z['pop']*z.need).sum(); own=(z['pop']*z.ac_penetration).sum()
        gapp=(z['pop']*(z.need-z.ac_penetration).clip(lower=0)).sum()
        rows.append((r,yr,P/1e9,exp/1e9,exp/P*100,own/P*100,gapp/1e9))
D_=pd.DataFrame(rows,columns=['region','year','pop_bn','exposed_bn','exposed_pct','ownership_pct','exposed_without_AC_bn'])
D_.to_csv('FigS_access_regions_data.csv',index=False); print(D_.round(2))
fig,axs=plt.subplots(1,2,figsize=(W*1.6,2.6)); fig.subplots_adjust(left=0.07,right=0.99,top=0.86,bottom=0.12,wspace=0.18)
C={2020:'#f2b77a',2050:'#c4502a'}; x=np.arange(3)
for i,yr in enumerate([2020,2050]):
    d=D_[D_.year==yr]
    b=axs[0].bar(x+(i-0.5)*0.36,d.exposed_bn,width=0.34,color=C[yr],lw=0,label=str(yr))
    for xi,v in zip(x,d.exposed_bn): axs[0].text(xi+(i-0.5)*0.36,v+0.03,f'{v:.2f}',ha='center',fontsize=7)
    g=d.exposed_pct-d.ownership_pct
    axs[1].bar(x+(i-0.5)*0.36,g.clip(lower=0),width=0.34,color=C[yr],lw=0)
    for xi,gv,pb in zip(x,g,d.exposed_without_AC_bn):
        axs[1].text(xi+(i-0.5)*0.36,max(gv,0)+1.5,f'{max(gv,0):.0f}',ha='center',fontsize=7)
        if pb>=0.05: axs[1].text(xi+(i-0.5)*0.36,max(gv,0)/2,f'{pb:.2f}\nbn',ha='center',va='center',fontsize=6.5,color='white')
for ax,t,yl in zip(axs,['b  Exposed population','c  Exposed share minus AC ownership'],['Population (bn)','Percentage points']):
    ax.set_xticks(x); ax.set_xticklabels(list(R),fontsize=8); ax.grid(axis='x',visible=False)
    ax.set_title(t,loc='left',fontsize=9,fontweight='bold',pad=4); ax.set_ylabel(yl,fontsize=8); ax.margins(y=0.25)
axs[0].legend(frameon=False,fontsize=8,loc='upper left')
fig.savefig('_access_bars.png',dpi=300); plt.close(fig)
# compose: mask the population boxes of the original map (values on a different population basis) and stack
m=Image.open(HERE+'/FigS_access_wbgt_map_orig.png').convert('RGB'); dr=ImageDraw.Draw(m)
for x0 in (20,1456): dr.rectangle([x0,1060,x0+835,1132],fill='white')
dr.text((10,10),' ',fill='black')
b=Image.open('_access_bars.png').convert('RGB')
m=m.resize((b.width,int(m.height*b.width/m.width)),Image.LANCZOS)
m=m.crop((0,0,m.width,int(m.height*0.93)))
out=Image.new('RGB',(b.width,m.height+b.height),'white'); out.paste(m,(0,0)); out.paste(b,(0,m.height))
d2=ImageDraw.Draw(out)
from PIL import ImageFont
try: f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',44)
except: f=None
d2.text((6,0),'a',fill='black',font=f)
out.save('FigS_access_wbgt_map.png',dpi=(300,300))
