from pathlib import Path
import contextlib,io,itertools,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'generated'; OUT.mkdir(exist_ok=True)
# Re-run original data parser/model without altering the source file; replace only paths.
src=(ROOT/'original_model.py').read_text(encoding='utf-8-sig')
src='\n'.join('DATA_DIR = '+repr(str(ROOT/'data')) if l.startswith('DATA_DIR =') else 'OUT_DIR = '+repr(str(OUT)) if l.startswith('OUT_DIR =') else l for l in src.splitlines())
ns={}
with (OUT/'original_reproduction.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log): exec(compile(src,'original_model.py','exec'),ns)
P=ns['pop_bins']; V=ns['visits_age']; U=ns['u_hist']; stocks=ns['S_hist']; L=ns['L_new']; reg=ns['df_reg'].copy(); Q0=747; Q=[598,672,747,822,896]; yrs=list(range(2024,2051)); targets=[2035,2045,2050]; S0=stocks[2024]; V0=V['2024'].sum()
assert np.allclose(P.sum(),ns['pop_tot'],rtol=0,atol=0); assert np.allclose(V.sum(),pd.Series(ns['hira_tot_visits']),rtol=0,atol=0); assert not V.isna().any().any();assert abs(reg['과부족(S-D*)'].sum())<1e-7
# age decompositions: sequential and order-averaged marginal contributions
p0,p1=P['2014'].sum(),P['2024'].sum(); w0,w1=P['2014']/p0,P['2024']/p1; u0,u1=U['2014'],U['2024']; A=[p0,w0,u0]; B=[p1,w1,u1]
def F(a):return a[0]*np.dot(a[1],a[2])
sh=np.zeros(3)
for order in itertools.permutations(range(3)):
    cur=A.copy()
    for k in order:
        old=F(cur);cur[k]=B[k];sh[k]+=(F(cur)-old)/6
seq=np.array([ns['dV_hist_size'],ns['dV_hist_age'],ns['dV_hist_use']]);assert abs(sh.sum()-seq.sum())<1e-5
# recent calibration conditional on assumed entry; historic yearly average residual
ETA=[.88,.95,1.0]
def rfit(e,years): return np.mean([(e*L[y]-(stocks[y]-stocks[y-1]))/stocks[y-1] for y in years])
r=rfit(.88,range(2021,2026))
def sup(q,t,e=.88,r=r,start=2029,drift=0):
    s=stocks[2025]
    for y in range(2026,t+1):s=s*(1-r-drift*min(1,(y-2025)/20))+e*(L[2026] if y==2026 else q if y>=start+6 else Q0)
    return s
D={t:np.array([S0*ns['V_demo'][t]/V0*(1+g)**(t-2024) for g in [-.01,0,.01]]) for t in yrs}
def age_trend(t,f=.25): return S0*np.dot(P[str(t)],u1*(u1/u0)**(f*(t-2024)/10))/V0
def opt(t,w):
    dl,_,dh=D[t];s=(1+w)*dl*dh/(dh+w*dl);a=sup(0,t);b=sup(1,t)-a;return (s-a)/b if b>1e-8 else float('nan')
def loss(q,t,w):
    g=100*(sup(q,t)-D[t])/D[t];return max(np.maximum(-g,0)*w+np.maximum(g,0))
def multi(q,w):return max(loss(q,t,w) for t in targets)
# holdout using actual exam numbers (conditional, not genuine ex ante)
back=[]
for train,end in [(range(2018,2022),2021),(range(2018,2023),2022),(range(2018,2024),2023)]:
    rr=rfit(.88,train);s=stocks[end];errs=[]
    for y in range(end+1,2026):s=s*(1-rr)+.88*L[y];errs.append((s-stocks[y])/stocks[y]*100)
    back.append((end,rr*100,np.mean(np.abs(errs)),s-stocks[2025]))
# regional forecasts: official 2024-05-28 tables 1,6,7 (thousand people, rounded)
regions=ns['SIDO_ORDER']; PP={2024:[9394,3265,2354,3049,1456,1473,1103,389,13861,1518,1630,2224,1759,1757,2597,3249,675],2035:[8902,2991,2157,3123,1362,1399,1009,467,14476,1521,1641,2272,1648,1669,2467,3043,679],2045:[8439,2694,1961,3083,1267,1327,911,515,14351,1497,1610,2257,1545,1584,2319,2810,667]};OO={2024:[1769,756,469,517,245,253,181,43,2214,369,338,461,423,460,643,677,122],2035:[2493,1019,688,877,374,386,311,83,3812,552,525,711,587,629,926,1041,193],2045:[2878,1097,775,1094,449,461,363,129,4856,657,639,893,676,729,1065,1229,245]};YY={2024:[820,315,249,337,169,159,131,69,1617,148,172,244,176,180,253,360,86],2035:[572,197,158,239,113,112,73,58,1183,109,122,168,109,112,154,200,58],2045:[643,199,159,254,116,119,67,67,1289,113,126,176,111,107,151,190,59]}
groups=[slice(0,3),slice(3,13),slice(13,18)]; rates=np.array([V['2024'].iloc[g].sum()/P['2024'].iloc[g].sum() for g in groups]);alloc={}
for t in PP:
    y,o,p=map(np.array,[YY[t],OO[t],PP[t]]); ww=rates@np.stack([y,p-y-o,o]);alloc[t]=D[t][1]*ww/ww.sum();assert abs(sum(alloc[t])-D[t][1])<1e-7
reg['2035 기준배분(3연령군)']=alloc[2035];reg['2045 기준배분(3연령군)']=alloc[2045];reg['2024 비교기준(3연령군)']=alloc[2024];reg.to_csv(OUT/'region_results.csv',index=False,encoding='utf-8-sig')
pd.DataFrame({'2014':u0,'2024':u1,'변화율':u1/u0-1}).to_csv(OUT/'age_utilization.csv',encoding='utf-8-sig')
pd.DataFrame([[q,t,sup(q,t),*D[t],*(sup(q,t)-D[t])] for t in yrs[1:] for q in Q],columns=['quota','year','supply','low','base','high','gap_low','gap_base','gap_high']).to_csv(OUT/'national_results.csv',index=False)
fmt=lambda x:f'{x:,.0f}'; signed=lambda x:f'{x:+,.0f}'
def table(name,rows): (OUT/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n',encoding='utf8')
table('history',[[t, f'{P[str(t)].sum()/1e4:,.1f}',f'{P[str(t)].iloc[13:].sum()/P[str(t)].sum()*100:.1f}',f'{V[str(t)].sum()/1e6:.2f}',f'{ns["asr"][str(t)]:.3f}',fmt(stocks[t]),fmt(V[str(t)].sum()/stocks[t])] for t in [2014,2019,2020,2024]])
table('national',[[q,*[signed(sup(q,t)-D[t][1]) for t in targets],*[signed(sup(q,2045)-d) for d in D[2045][[0,2]]]] for q in Q])
table('demand',[[t,*[fmt(d) for d in D[t]],fmt(sup(Q0,t)),signed(sup(Q0,t)-D[t][1])] for t in targets])
table('exit',[[f'{e:.2f}',f'{rfit(e,range(2021,2026))*100:.3f}',*[signed(sup(q,2045,e,rfit(e,range(2021,2026)))-D[2045][1]) for q in [672,747,822]]] for e in ETA])
table('opt',[[w,*[fmt(opt(t,w)) for t in [2045,2050]],min(Q,key=lambda q:multi(q,w)),f'{min(multi(q,w) for q in Q):.1f}'] for w in [1,2,3,4]])
table('other',[[f'{s*100:.0f}',*[signed(sup(Q0,2045)-S0*((1-s)*D[2045][1]/S0+s*(1+z)**21)) for z in [-.01,0,.01,.02]]] for s in [.15,.30,.45]])
table('region',[[row['시도'],fmt(row['한의사수']),f'{row["인구10만명당"]:.1f}',f'{row["공급충족비(R_r)"]:.2f}',signed(row['과부족(S-D*)']),fmt(row['2035 기준배분(3연령군)']),fmt(row['2045 기준배분(3연령군)'])] for _,row in reg.iterrows()])
# graphics
font=next((p for p in ['/usr/share/fonts/truetype/nanum/NanumGothic.ttf',r'C:\Windows\Fonts\malgun.ttf'] if Path(p).is_file()),None)
if font: font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name() if font else 'sans-serif','axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42}); blue='#24465e'; teal='#46847e'; red='#a75f50'; gold='#b28b52'
def save(fig,name):fig.tight_layout();fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,2.9)); ts=range(2014,2025)
for series,label,c in [(np.array([stocks[t] for t in ts]),'신고 한의사',blue),(V.sum().values,'건강보험 입내원일수',teal),(np.array([ns['asr'][str(t)] for t in ts]),'연령표준화 이용률',gold),(np.array([V[str(t)].sum()/stocks[t] for t in ts]),'신고인력당 건보 입내원일수',red)]:ax.plot(list(ts),series/series[0]*100,'o-',ms=3,label=label,color=c)
ax.axhline(100,color='#aaa',lw=.7);ax.set_ylabel('2014년 = 100');ax.set_xticks(list(ts)[::2]);ax.grid(axis='y',alpha=.2);ax.legend(ncol=2,fontsize=8,loc='lower left');save(fig,'trends')
fig,ax=plt.subplots(figsize=(7.2,2.65)); x=np.arange(3);ax.bar(x-.18,seq/1e6,.36,label='순차 분해',color=blue);ax.bar(x+.18,sh/1e6,.36,label='Shapley 분해',color=teal);ax.set_xticks(x,['총인구','연령구조','연령별 이용률']);ax.axhline(0,color='#777',lw=.7);ax.set_ylabel('백만 일');ax.legend(fontsize=8);ax.set_ylim(-44,28)
for i,arr in enumerate([seq,sh]):
 for j,z in enumerate(arr/1e6):ax.text(j+(-.18 if i==0 else .18),z+(1 if z>=0 else -2.5),f'{z:+.1f}',ha='center',fontsize=8)
save(fig,'decomp')
fig,ax=plt.subplots(figsize=(7.2,2.9));ax.plot(range(18),u0,'o-',ms=3,label='2014',color='#a2a7ac');ax.plot(range(18),u1,'o-',ms=3,label='2024',color=blue);ax.set_xticks(range(18),u0.index,rotation=45,ha='right',fontsize=8);ax.set_ylabel('1인당 입내원일수');ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'age')
fig,ax=plt.subplots(figsize=(7.2,3.45));xx=yrs[1:]; ax.fill_between(yrs,[D[t][0] for t in yrs],[D[t][2] for t in yrs],color='#dce7e7',label='수요 시나리오 범위');ax.plot(yrs,[D[t][1] for t in yrs],color=teal,ls='--',label='기준 수요');ax.plot(yrs,[age_trend(t) for t in yrs],color=gold,ls=':',label='연령별 추세 25% 지속');
for q,c in [(672,red),(747,blue),(822,'#648cba')]:ax.plot(xx,[sup(q,t) for t in xx],color=c,label=f'정원 {q}명');ax.axvline(2035,color='#aaa',lw=.6)
ax.set_ylabel('인력 (명)');ax.grid(axis='y',alpha=.2);ax.legend(ncol=2,fontsize=8);save(fig,'national')
fig,ax=plt.subplots(figsize=(7.2,3.0));w=np.linspace(.7,4,100);ax.plot(w,[opt(2045,z) for z in w],color=blue,label='2045년');ax.plot(w,[opt(2050,z) for z in w],color=teal,ls='--',label='2050년');ax.axhline(Q0,color=red,ls=':',label='비교 기준 747명');ax.axhspan(Q[0],Q[-1],color='#dce7e7',alpha=.6);ax.set_xlabel('부족 손실 / 초과 손실');ax.set_ylabel('조건부 연속해 (명)');ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,'opt')
fig,ax=plt.subplots(figsize=(7.2,4.0));rr=reg.sort_values('공급충족비(R_r)');ax.barh(rr['시도'],rr['공급충족비(R_r)'],color=[red if x<1 else blue for x in rr['공급충족비(R_r)']]);ax.axvline(1,ls='--',color='#333',lw=.8);ax.set_xlim(0,1.4);ax.set_xlabel('연령보정 상대 공급비');save(fig,'region')
summary={'seq_m':(seq/1e6).tolist(),'shapley_m':(sh/1e6).tolist(),'r_recent':r,'r_all':rfit(.88,range(2018,2026)),'backtest':back,'rates':rates.tolist(),'supply':{str(t):sup(Q0,t) for t in targets},'demand':{str(t):D[t].tolist() for t in targets},'age_trend':{str(t):age_trend(t) for t in targets},'opt2':opt(2045,2),'multi2':min(Q,key=lambda q:multi(q,2)),'break_even_growth':(sup(Q0,2045)/D[2045][1])**(1/21)-1,'aging_gap':sup(Q0,2045,drift=.005)-D[2045][1],'balance_gap_5pct':sup(Q0,2045)-D[2045][1]*1.05,'real_pay_change':1.006**10*93/111.6-1,'real_nhi_revenue_per_stock_change':(ns['hira_tot_cost']['2024']/stocks[2024])/(ns['hira_tot_cost']['2019']/stocks[2019])*99.466/114.18-1,'region_sum':reg['과부족(S-D*)'].sum()}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(summary,ensure_ascii=False,indent=2))
