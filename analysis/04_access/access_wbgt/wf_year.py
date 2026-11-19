import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('access_wbgt')
import pandas as pd, numpy as np, os
YR=int(os.environ.get('WF_YEAR','2050'))
S='SSP2'
E=pd.read_pickle(f'{RES}/electricity/E.pkl'); E=E[E.SSP==S]
K=['iso3','year','scenario','level','P']
Em=E.groupby(K)[['E_Qcooling','Qcooling','floor_m2','ac_penetration','c','pop','cop_stock']].mean().reset_index()
cap=pd.read_csv(f'{RES}/access_wbgt/cap_input_access.csv'); cap=cap[cap.ssp==S]
eqb=pd.read_csv(f'{RES}/equipment/equipment.csv'); eqb=eqb[(~eqb.spin_up)&(eqb.ssp==S)]
eqa=pd.read_csv(f'{RES}/access_wbgt/equipment_access.csv'); eqa=eqa[(~eqa.spin_up)&(eqa.ssp==S)]
ef=pd.read_csv(f'{RES}/emissions/ef_country.csv')
EF22=ef[(ef.case=='NDC')&(ef.year==2022)].set_index('iso3').ef_g_per_kwh
EF50={c:ef[(ef.case==c)&(ef.year==YR)].set_index('iso3').ef_g_per_kwh for c in ['CurrentPolicies','NDC','NetZero']}
def lin22(df,cols,keys):
    a=df[df.year==2020].set_index(keys)[cols]; b=df[df.year==2025].set_index(keys)[cols]; return a+0.4*(b-a)
# ---------- growth decomposition (Frozen: Baseline, A1 cop fixed 2020, P0) ----------
c20=eqb[(eqb.year==2020)&(eqb.level=='A1')].set_index('iso3')
k20=c20.ghg_ref_tco2e/c20.capacity_kw; cop20=c20.cop_stock
fz=Em[(Em.scenario=='Baseline')&(Em.level=='A1')&(Em.P=='P0')].merge(cap[['iso3','year','CM','Av','pi_acc']],on=['iso3','year'])
fz=fz[fz.year.isin([2020,2025,YR])]
cols=['Qcooling','floor_m2','pop','CM','Av','c','pi_acc','ac_penetration']
f22=lin22(fz,cols,['iso3']); f50=fz[fz.year==YR].set_index('iso3')[cols]
capb=eqb[eqb.level=='A1'].set_index(['iso3','year']).capacity_kw.sort_index(); capa=eqa[eqa.level=='A1'].set_index(['iso3','year']).capacity_kw.sort_index()
def L(a,b): return np.where(np.isclose(a,b),a,(b-a)/(np.log(b)-np.log(a)))
rows=[]
for r in f50.index:
    x0=f22.loc[r]; x1=f50.loc[r]; e=EF22[r]/1000
    pi0=x0.CM*x0.Av; pi1=x1.CM*x1.Av
    I0=x0.Qcooling*x0.floor_m2*pi0*x0.c/cop20[r]/1e9*e; I1=x1.Qcooling*x1.floor_m2*pi1*x1.c/cop20[r]/1e9*e
    # direct: k20*capacity; capacity ~ floor*pi*c -> scale 2022 capacity
    cap22=capb.loc[(r,2022)]; cap50=capb.loc[(r,YR)]
    D0=k20[r]*cap22/1e6; D1=k20[r]*cap50/1e6
    out={}
    for tot0,tot1,facs in [(I0,I1,{'pop':(x0['pop'],x1['pop']),'fpc':(x0.floor_m2/x0['pop'],x1.floor_m2/x1['pop']),'CM':(x0.CM,x1.CM),'Av':(x0.Av,x1.Av),'q':(x0.Qcooling,x1.Qcooling)}),
                           (D0,D1,{'pop':(x0['pop'],x1['pop']),'fpc':(x0.floor_m2/x0['pop'],x1.floor_m2/x1['pop']),'CM':(x0.CM,x1.CM),'Av':(x0.Av,x1.Av),'resid':(1,1)})]:
        w=L(tot0,tot1); 
        for f,(a,b) in facs.items(): out[f]=out.get(f,0)+float(w*np.log(b/a)) if a>0 and b>0 else out.get(f,0)
        # residual (direct capacity not exactly prop.) 
        out['res']=out.get('res',0)+(tot1-tot0)-sum(float(w*np.log(b/a)) for f,(a,b) in facs.items() if a>0 and b>0)
    out.update(iso3=r,I0=I0,I1=I1,D0=D0,D1=D1); rows.append(out)
G=pd.DataFrame(rows); G.to_csv(f'growth_country_{YR}.csv',index=False)
# ---------- YR combos at EF22 ----------
def ind(s,a,p,acc,efs=None):
    d=Em[(Em.scenario==s)&(Em.level==a)&(Em.P==p)&(Em.year==YR)].set_index('iso3')
    Eb=d.E_Qcooling.copy()
    if acc:
        ca=cap[cap.year==YR].set_index('iso3'); ratio=(ca.pi_acc/d.ac_penetration).where(d.ac_penetration>0,1)
        cacc=eqa[(eqa.year==YR)&(eqa.level==a)].set_index('iso3').cop_stock
        Eb=Eb*ratio*d.cop_stock/cacc
    return Eb
def frozenE(acc):
    d=Em[(Em.scenario=='Baseline')&(Em.level=='A1')&(Em.P=='P0')&(Em.year==YR)].set_index('iso3')
    Eb=d.E_Qcooling*d.cop_stock/cop20
    if acc:
        ca=cap[cap.year==YR].set_index('iso3'); Eb=Eb*(ca.pi_acc/d.ac_penetration).where(d.ac_penetration>0,1)
    return Eb
def dirA(a,acc): q=(eqa if acc else eqb); return q[(q.year==YR)&(q.level==a)].set_index('iso3').ghg_ref_tco2e/1e6
def dirF(acc): return k20*(capa if acc else capb).xs(YR,level='year')/1e6
mt=lambda Eb,efs=EF22:(Eb*efs.reindex(Eb.index)/1000).sum()
SC={'Pledge':('S2','A2','P0'),'Pledge+':('S3','A3','P1'),'Maximum Feasible':('TC','A3','P2')}
res=[]
for acc in [False,True]:
    fzI=mt(frozenE(acc)); fzD=dirF(acc).sum()
    bA1I=mt(ind('Baseline','A1','P0',acc)); cpI=mt(ind('S1','A1','P0',acc)); cpD=dirA('A1',acc).sum()
    res.append(dict(acc=acc,step='frozen2050',I=fzI,D=fzD))
    res.append(dict(acc=acc,step='cp_eff',I=bA1I-fzI,D=0)); res.append(dict(acc=acc,step='cp_env',I=cpI-bA1I,D=0)); res.append(dict(acc=acc,step='cp_ref',I=0,D=cpD-fzD))
    res.append(dict(acc=acc,step='cp2050',I=cpI,D=cpD))
    for n,(s,a,p) in SC.items():
        f=lambda e,q,r: mt(ind(s if e else 'S1', a if q else 'A1', p if r else 'P0',acc))
        import itertools
        sh={0:0,1:0,2:0}
        for i in range(3):
            others=[j for j in range(3) if j!=i]
            for m in itertools.product([0,1],repeat=2):
                st=[0,0,0]; st[others[0]],st[others[1]]=m
                w=1/3 if sum(m)==0 or sum(m)==2 else 1/6
                hi=st.copy(); hi[i]=1; sh[i]+=w*(f(*hi)-f(*st))
        Ix=f(1,1,1); Dx=dirA(a,acc).sum()
        res+= [dict(acc=acc,scen=n,step='env',I=sh[0],D=0),dict(acc=acc,scen=n,step='eff',I=sh[1],D=0),dict(acc=acc,scen=n,step='ref',I=0,D=Dx-cpD),dict(acc=acc,scen=n,step='set',I=sh[2],D=0),dict(acc=acc,scen=n,step='x2050',I=Ix,D=Dx)]
        Eb=ind(s,a,p,acc); prev=EF22
        for c in ['CurrentPolicies','NDC','NetZero']:
            res.append(dict(acc=acc,scen=n,step='grid_'+c,I=mt(Eb,EF50[c])-mt(Eb,prev),D=0)); prev=EF50[c]
        # Same chain valued at G-CP (Current Policies includes the current-policies grid)
        ECP=EF50['CurrentPolicies']; fg=lambda e,q,r: mt(ind(s if e else 'S1', a if q else 'A1', p if r else 'P0',acc),ECP)
        shg={0:0,1:0,2:0}
        for i in range(3):
            others=[j for j in range(3) if j!=i]
            for m in itertools.product([0,1],repeat=2):
                st=[0,0,0]; st[others[0]],st[others[1]]=m
                w=1/3 if sum(m)==0 or sum(m)==2 else 1/6
                hi=st.copy(); hi[i]=1; shg[i]+=w*(fg(*hi)-fg(*st))
        res+= [dict(acc=acc,scen=n,step='env_g',I=shg[0],D=0),dict(acc=acc,scen=n,step='eff_g',I=shg[1],D=0),dict(acc=acc,scen=n,step='set_g',I=shg[2],D=0),dict(acc=acc,scen=n,step='x2050_g',I=fg(1,1,1),D=Dx)]
        res+= [dict(acc=acc,scen=n,step='gridg_NDC',I=mt(Eb,EF50['NDC'])-mt(Eb,ECP),D=0),dict(acc=acc,scen=n,step='gridg_NetZero',I=mt(Eb,EF50['NetZero'])-mt(Eb,EF50['NDC']),D=0)]
    cpE=ind('S1','A1','P0',acc)
    res.append(dict(acc=acc,step='cp_grid',I=mt(cpE,EF50['CurrentPolicies'])-mt(cpE),D=0)); res.append(dict(acc=acc,step='cp2050_g',I=mt(cpE,EF50['CurrentPolicies']),D=cpD))
    # 2022 totals
R=pd.DataFrame(res); R.to_csv(f'steps_{YR}.csv',index=False)
print(G[['pop','fpc','CM','Av','q','res']].sum().round(1)); print(G[['I0','D0','I1','D1']].sum().round(1))
print(R.round(1).to_string())
