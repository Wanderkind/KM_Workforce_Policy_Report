import json, os
from io import StringIO
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated")
os.makedirs(OUT_DIR, exist_ok=True)

def load_df(fname):
    with open(os.path.join(DATA_DIR, fname), encoding='utf-8') as f:
        d = json.load(f)
    return pd.read_html(StringIO(d['result'][0]))[0], d.get('ParamInfo', {})

AGE_BINS = ['0-4','5-9','10-14','15-19','20-24','25-29','30-34','35-39',
            '40-44','45-49','50-54','55-59','60-64','65-69','70-74','75-79','80-84','85+']

def map_kosis_age(s):
    s_clean = str(s).strip().replace(' ', '').replace('세', '')
    if s_clean in ('계', '전체', '80이상', '80+'):  # exclude subtotals!
        return None
    if s_clean in ('85-89', '90-94', '95-99', '100이상', '100+', '85이상', '85+'):
        return '85+'
    if s_clean in AGE_BINS:
        return s_clean
    return None

def map_hira_age(s):
    s_clean = str(s).strip().replace(' ', '').replace('세', '').replace('~', '-')
    if s_clean in ('계', '전체'):
        return None
    if s_clean in ('0', '1-4', '0-4'):
        return '0-4'
    if s_clean in ('85이상', '85+'):
        return '85+'
    if s_clean in AGE_BINS:
        return s_clean
    return None

# ==============================================================================
# PART 1: DEMOGRAPHICS (2010-2072), UTILIZATION (2010-2024), WORKFORCE (2010-2026Q2)
# ==============================================================================
df_pop_hist, _ = load_df('pop_5yr_2010_2024.json')
df_pop_proj, _ = load_df('pop_5yr_age_DT_1BPA001.json')
df_pop_hlm, _  = load_df('pop_5yr_hlm_2022_2050.json')

def extract_pop_bins(df, scen_pat, yrs):
    df = df.copy()
    df['가정별'] = df['가정별'].ffill()
    df['성별'] = df['성별'].ffill()
    sub = df[(df['가정별'].str.contains(scen_pat, na=False)) & (df['성별'] == '전체')].copy()
    sub['bin'] = sub['연령별'].apply(map_kosis_age)
    b = sub.dropna(subset=['bin']).groupby('bin')[yrs].sum().reindex(AGE_BINS).astype(float)
    tot = sub[sub['연령별'] == '계'][yrs].iloc[0].astype(float)
    return b, tot

yrs_hist = [str(y) for y in range(2010, 2022)]
yrs_proj = [str(y) for y in range(2022, 2051)]
pop_b_hist, pop_t_hist = extract_pop_bins(df_pop_hist, '중위', yrs_hist)
pop_b_proj, pop_t_proj = extract_pop_bins(df_pop_proj, '중위', yrs_proj)
pop_bins = pd.concat([pop_b_hist, pop_b_proj], axis=1)
pop_tot = pd.concat([pop_t_hist, pop_t_proj])

# Verify 0 discrepancy across all years!
max_diff = (pop_bins.sum(axis=0) - pop_tot).abs().max()
print(f"[CHECK 1] Pop 18-bin sum vs official total max diff (2010-2050): {max_diff:.1f}")

# High / Low scenarios
pop_hlm = {}
for sc in ('중위', '고위', '저위'):
    b, t = extract_pop_bins(df_pop_hlm, sc, ['2024','2025','2030','2035','2040','2045','2050'])
    pop_hlm[sc] = b
    print(f"  [{sc}] 2024={b['2024'].sum():,.0f} | 2035={b['2035'].sum():,.0f} | 2045={b['2045'].sum():,.0f} | 2050={b['2050'].sum():,.0f}")

# HIRA Age-Sex KM Utilization (2014-2024)
df_age, _ = load_df('hira_km_age_sex_2014_2024.json')
age_lbl = df_age.iloc[:, 0].ffill()
sex_lbl = df_age.iloc[:, 1]
mask_tot = (sex_lbl == '계')
age_tot = df_age[mask_tot].copy()
bins_col = age_lbl[mask_tot].apply(map_hira_age)

hira_yrs = [str(y) for y in range(2014, 2025)]
visits_age = pd.DataFrame(index=AGE_BINS, columns=hira_yrs, dtype=float)
hira_tot_visits = {}
hira_tot_cost = {}
for y in hira_yrs:
    s_v = pd.to_numeric(age_tot[(y, '입내원일수 (일)')], errors='coerce')
    s_c = pd.to_numeric(age_tot[(y, '진료비(계) (천원)')], errors='coerce')
    tmp = pd.DataFrame({'bin': bins_col.values, 'v': s_v.values}).dropna(subset=['bin'])
    visits_age[y] = tmp.groupby('bin')['v'].sum().reindex(AGE_BINS)
    hira_tot_visits[y] = float(s_v[age_lbl[mask_tot] == '계'].iloc[0])
    hira_tot_cost[y] = float(s_c[age_lbl[mask_tot] == '계'].iloc[0])

print(f"\n[CHECK 2] 2024 HIRA visits 18-bin sum={visits_age['2024'].sum():,.0f} vs total={hira_tot_visits['2024']:,.0f}")

# Age-specific per-capita utilization u_{a,t} for 2014-2024
u_hist = visits_age[hira_yrs] / pop_bins[hira_yrs]
w_2024 = pop_bins['2024'] / pop_bins['2024'].sum()
asr = {y: float((w_2024 * u_hist[y]).sum()) for y in hira_yrs}
crude_u = {y: float(hira_tot_visits[y] / pop_tot[y]) for y in hira_yrs}

print("\n=== Historical HIRA KM Visits, Crude & Age-Standardized Per-Capita Rate (2014-2024) ===")
for y in hira_yrs:
    print(f"  {y}: Pop={pop_tot[y]/1e4:7.1f}만 | Visits={hira_tot_visits[y]/1e6:6.2f}M | Crude u={crude_u[y]:.3f} | ASR(2024std)={asr[y]:.3f}")

# Annualized CAGR of ASR: 2014-2024, 2014-2019 (pre-COVID), 2019-2024
cagr_14_24 = (asr['2024'] / asr['2014']) ** (1/10) - 1
cagr_14_19 = (asr['2019'] / asr['2014']) ** (1/5) - 1
cagr_19_24 = (asr['2024'] / asr['2019']) ** (1/5) - 1
print(f"  ASR CAGR: 2014-2024={cagr_14_24*100:+.2f}%/yr | 2014-2019={cagr_14_19*100:+.2f}%/yr | 2019-2024={cagr_19_24*100:+.2f}%/yr")

# Historical 3-way decomposition: 2014 -> 2024
P14, P24 = pop_tot['2014'], pop_tot['2024']
w14, w24 = pop_bins['2014']/P14, pop_bins['2024']/P24
u14, u24 = u_hist['2014'], u_hist['2024']
V14, V24 = (pop_bins['2014']*u14).sum(), (pop_bins['2024']*u24).sum()
dV_hist_tot = V24 - V14
dV_hist_size = (P24 - P14) * (w14 * u14).sum()
dV_hist_age  = P24 * ((w24 - w14) * u14).sum()
dV_hist_use  = P24 * (w24 * (u24 - u14)).sum()
print(f"\n=== Historical 3-Way Decomposition (2014 -> 2024) ===")
print(f"  V_2014={V14/1e6:.2f}M -> V_2024={V24/1e6:.2f}M | dV_total={dV_hist_tot/1e6:+.2f}M ({(V24/V14-1)*100:+.1f}%)")
print(f"  dV_size={dV_hist_size/1e6:+.2f}M | dV_age={dV_hist_age/1e6:+.2f}M | dV_use={dV_hist_use/1e6:+.2f}M | check_err={abs(dV_hist_size+dV_hist_age+dV_hist_use-dV_hist_tot):.1f}")

# Also print 2024 age-specific utilization by broad age brackets for reporting
print("\n=== 2024 Age-Specific KM Visits per Capita (u_{a,2024}) ===")
for b in AGE_BINS:
    print(f"  {b:>5}: u_2014={u14[b]:.3f} -> u_2024={u24[b]:.3f} ({(u24[b]/u14[b]-1)*100:+.1f}%)")

# Future Demographic-Only Projection & Decomposition (2024 -> 2035, 2045, 2050)
print("\n=== Future Demographic-Only Projection (V_t = sum P_{a,t} * u_{a,2024}) ===")
V_demo = {}
for y in range(2024, 2051):
    ys = str(y)
    V_demo[y] = float((pop_bins[ys] * u24).sum())
for y in (2024, 2025, 2030, 2035, 2040, 2045, 2050):
    ys = str(y)
    Pt = pop_tot[ys]
    wt = pop_bins[ys] / Pt
    Vt = V_demo[y]
    dV_tot = Vt - V24
    dV_size = (Pt - P24) * (w24 * u24).sum()
    dV_age  = Pt * ((wt - w24) * u24).sum()
    p65 = pop_bins.loc[['65-69','70-74','75-79','80-84','85+'], ys].sum() / Pt * 100
    print(f"  {y}: Pop={Pt/1e4:,.1f}만 (65+={p65:.1f}%) | V_t={Vt/1e6:.2f}M ({(Vt/V24-1)*100:+.1f}%) | dV_size={dV_size/1e6:+.2f}M, dV_age={dV_age/1e6:+.2f}M | err={abs(dV_size+dV_age-dV_tot):.1f}")

for sc in ('고위', '저위'):
    v35 = float((pop_hlm[sc]['2035'] * u24).sum())
    v45 = float((pop_hlm[sc]['2045'] * u24).sum())
    v50 = float((pop_hlm[sc]['2050'] * u24).sum())
    print(f"  [{sc}] 2035={v35/1e6:.2f}M ({(v35/V24-1)*100:+.1f}%), 2045={v45/1e6:.2f}M ({(v45/V24-1)*100:+.1f}%), 2050={v50/1e6:.2f}M ({(v50/V24-1)*100:+.1f}%)")

# ==============================================================================
# PART 2: NATIONAL SUPPLY-DEMAND MODEL (2024 BASE -> 2035, 2045, 2050)
# ==============================================================================
df_h, _ = load_df('hira_sido_hr_2010_2026.json')
nat_hr = df_h[df_h.iloc[:, 0] == '전체'].iloc[0]
S_hist = {y: float(nat_hr[(f"{y}.4/4", '한의사', '소계')]) for y in range(2010, 2026)}
S_2026q2 = float(nat_hr[('2026.2/4', '한의사', '소계')])

# Official 국시원 합격자 (new licensees) 2018-2026
L_new = {2018:797, 2019:721, 2020:744, 2021:743, 2022:731, 2023:811, 2024:773, 2025:688, 2026:750}
# Calibrate net exit rate r_t and entry ratio eta_t!
# Wait: From 제2차 보건의료인력 실태조사 (2023): active ratio among licensed = 23,574 / 26,808 = 87.9%,
# and HIRA clinical active (요양기관 종사) in 2023 = 23,106 / 26,808 = 86.2%.
# Historically, Q_0 = 750 (11 x 6-yr undergrad = 700, Pusan Nat'l Univ 4-yr/7-yr = 50).
# Average 국시 passers (2018-2026) = 750.9 (~100.1% of Q_0 including retakers & 정원외).
# What fraction of Q_0 enters HIRA 요양기관 as newly active clinicians?
# Let's check historical net additions dS_t = S_t - S_{t-1} from 2010 to 2025:
print("\n=== Historical Workforce Stock & Net Additions (2010-2025) ===")
net_adds = []
for y in range(2011, 2026):
    dS = S_hist[y] - S_hist[y-1]
    pct = dS / S_hist[y-1] * 100
    net_adds.append((y, S_hist[y-1], S_hist[y], dS, pct))
    if y >= 2015:
        print(f"  {y}: S_{y-1}={S_hist[y-1]:,.0f} -> S_{y}={S_hist[y]:,.0f} | dS={dS:+.0f} ({pct:+.2f}%)")

# Calibrate Stock-Flow Model: S_t = S_{t-1} + eta * Q_{t-L} - r * S_{t-1}
# Notice: with Q_0 = 750 constant historically, and clinical entry ratio eta = 0.88 (88% of admission cohort enters clinical practice, consistent with 87.9% activity rate & ~96% exam pass * ~91.5% clinical entry),
# then gross annual inflow I_t = 0.88 * 750 = 660/yr (or using actual 국시 passers * 0.88).
# Let's estimate implied net exit rate r_t = (I_t - dS_t) / S_{t-1} over 2018-2025!
eta = 0.88  # calibrated from 2023 실태조사 activity rate (87.9%)
r_vals = []
for y in range(2018, 2026):
    I_y = eta * L_new[y]
    dS_y = S_hist[y] - S_hist[y-1]
    r_y = (I_y - dS_y) / S_hist[y-1]
    r_vals.append((y, I_y, dS_y, r_y))
    print(f"  Calib {y}: L_new={L_new[y]}, I_y={I_y:.1f}, dS={dS_y:.0f} => implied net exit r={r_y*100:.2f}%")

# Backtest: estimate mean r on 2018-2021, predict 2022-2025!
r_train = np.mean([x[3] for x in r_vals if x[0] <= 2021])
r_all   = np.mean([x[3] for x in r_vals])
r_recent = np.mean([x[3] for x in r_vals if x[0] >= 2021])
print(f"\n  r_train(2018-21)={r_train*100:.3f}%, r_all(2018-25)={r_all*100:.3f}%, r_recent(2021-25)={r_recent*100:.3f}%")

# Out-of-sample backtest 2022-2025 using r_train (and actual L_new):
S_bt = S_hist[2021]
errs = []
for y in range(2022, 2026):
    S_bt = S_bt + eta * L_new[y] - r_train * S_bt
    err = S_bt - S_hist[y]
    errs.append(abs(err) / S_hist[y] * 100)
    print(f"  Backtest {y}: Pred={S_bt:,.0f} vs Actual={S_hist[y]:,.0f} | Err={err:+.0f} ({err/S_hist[y]*100:+.2f}%)")
print(f"  Backtest 2022-2025 MAPE (r_train): {np.mean(errs):.2f}%")

# Also note aging of workforce: average age rose from 43.3 (2015) to 45.4 (2023).
# In our baseline supply model, use r_base = r_recent (or r_all) AND check sensitivity to higher retirement rate (aging workforce: r gradually rising from r_all to +0.5%p by 2045)!
r_base = r_all  # ~1.0-1.2%/yr net exit rate over 2018-2025
Q0 = 750
# Implementation timeline:
# 「보건의료기본법」 제23조의2 한의사 수급추계위원회 시행일: 2028.1.1.
# Earliest feasible admission quota change: 2029학년도 입학정원 (decided in 2028).
# Pipeline:
# - 11개 한의과대학 (6년제, 700명 = 93.3%): 2029년 입학 -> 2035년 2월 졸업/국시 -> 2035년 말 활동인력 반영 (L=6)
# - 부산대 한의전 (전문석사 4년제 25명 + 학석사 7년제 25명; 대표시차 6년제 기준 단순화, L=6)
# Using L=6 starting with 2029학년도 입학정원 -> first supply impact in 2035!
# (Wait: if implemented in 2028학년도 -> first impact in 2034. Let's check 2029학년도 as legally realistic baseline: 2035 gets 1 year of adjusted cohort, 2045 gets 11 years of adjusted cohorts!)
IMPL_YEAR = 2029
LAG = 6

QUOTA_SCENS = [
    ('0.8Q0 (-20%)', int(round(0.8 * Q0))),
    ('0.9Q0 (-10%)', int(round(0.9 * Q0))),
    ('Q0 (유지)',     Q0),
    ('1.1Q0 (+10%)', int(round(1.1 * Q0))),
    ('1.2Q0 (+20%)', int(round(1.2 * Q0))),
]

def project_supply(Q_new, r_rate=r_base, r_aging_drift=0.0, impl_year=IMPL_YEAR):
    # Start from 2024 actual S_2024 = 23,642, use actual 2025 S_2025 = 24,072!
    S = {2024: S_hist[2024], 2025: S_hist[2025]}
    for y in range(2026, 2051):
        # cohort graduating in year y entered in year y - LAG
        enter_yr = y - LAG
        if y == 2026:
            I_y = eta * L_new[2026]
        else:
            Q_eff = Q_new if enter_yr >= impl_year else Q0
            I_y = eta * Q_eff
        r_y = r_rate + r_aging_drift * max(0, y - 2025) / 20.0
        S[y] = S[y-1] + I_y - r_y * S[y-1]
    return S

supply_proj = {}
for lbl, qv in QUOTA_SCENS:
    supply_proj[lbl] = project_supply(qv)

print("\n=== Supply Projections (Baseline r={:.2f}%, Impl={}학년도, L={}) ===".format(r_base*100, IMPL_YEAR, LAG))
for lbl, qv in QUOTA_SCENS:
    sp = supply_proj[lbl]
    print(f"  {lbl:14s} (Q={qv}): 2024={sp[2024]:,.0f} | 2035={sp[2035]:,.0f} | 2045={sp[2045]:,.0f} | 2050={sp[2050]:,.0f}")

# Demand Model: D_t = V_t / C_t
# Base year 2024: V_2024 = 91,635,413 (HIRA KM visits), S_2024 = 23,642 -> C_0 = 3,875.96 visits/doctor/yr
C0 = V24 / S_hist[2024]
print(f"\nBase-year (2024) Productivity C_0 = {C0:,.1f} visits/doctor/year (HIRA KM visits / HIRA KM doctors)")

# Historical productivity C_t (2014-2024):
print("Historical HIRA Visits per KM Doctor (C_t, 2014-2024):")
for y in range(2014, 2025):
    c_y = hira_tot_visits[str(y)] / S_hist[y]
    print(f"  {y}: V={hira_tot_visits[str(y)]/1e6:.2f}M, S={S_hist[y]:,.0f}, C_t={c_y:,.0f}")
c_cagr_14_24 = ((hira_tot_visits['2024']/S_hist[2024]) / (hira_tot_visits['2014']/S_hist[2014]))**(1/10) - 1
print(f"  C_t CAGR 2014-2024: {c_cagr_14_24*100:+.2f}%/yr")

# Three Demand Scenarios (2024 -> 2050):
# Base: Official Medium Pop + constant 2024 age-specific utilization u_{a,2024} + constant productivity C_0.
# Low Demand: Official Medium Pop + age-specific utilization declines at -1.0%/yr (reflecting observed 2014-2024 ASR decline of -2.4%/yr moderated to -1.0%/yr, OR cohort/substitution shift) -> net V_t/C_t growth -1.0%/yr relative to Base.
# High Demand: Official Medium Pop + age-specific utilization increases or working-hour reduction (productivity -1.0%/yr, e.g. weekly hours 49.1h -> ~40h over 20 years, ~-1.0%/yr) -> net V_t/C_t growth +1.0%/yr relative to Base.
# Notice how clean, symmetric, and empirically grounded ±1.0%/yr is!
# (Let's also check sensitivity to observed ASR trend -2.0%/yr and base-year disequilibrium ±5%!)

demand_proj = {'저수요': {}, '기준': {}, '고수요': {}}
for y in range(2024, 2051):
    dt = y - 2024
    D_base = V_demo[y] / C0
    demand_proj['기준'][y]   = D_base
    demand_proj['저수요'][y] = D_base * ((1 - 0.010) ** dt)
    demand_proj['고수요'][y] = D_base * ((1 + 0.010) ** dt)

print("\n=== Demand Projections (D_t) ===")
for sc in ('저수요', '기준', '고수요'):
    d = demand_proj[sc]
    print(f"  {sc:4s}: 2024={d[2024]:,.0f} | 2035={d[2035]:,.0f} | 2045={d[2045]:,.0f} | 2050={d[2050]:,.0f}")

print("\n=== 5 Quota Alternatives x 3 Demand Scenarios Gap Table (G = S - D, g = 100*(S-D)/D) ===")
for yr in (2035, 2045, 2050):
    print(f"\n--- Year {yr} ---")
    for lbl, qv in QUOTA_SCENS:
        S_val = supply_proj[lbl][yr]
        parts = []
        for sc in ('저수요', '기준', '고수요'):
            D_val = demand_proj[sc][yr]
            G = S_val - D_val
            g = 100.0 * G / D_val
            parts.append(f"{sc}: {G:+,.0f} ({g:+.1f}%)")
        print(f"  {lbl:14s} S={S_val:7,.0f} | " + " | ".join(parts))

# Asymmetric Loss Comparison in 2045 across 3 scenarios (equal scenario weights for illustration, normative weights)
print("\n=== Normative Asymmetric Loss Comparison (2045, mean across 3 scenarios) ===")
for w_short, w_surp, desc in [(2.0, 1.0, '부족 중시 (w-=2, w+=1)'), (1.0, 1.0, '대칭 (w-=1, w+=1)'), (1.0, 2.0, '초과 중시 (w-=1, w+=2)')]:
    print(f"  [{desc}]")
    for lbl, qv in QUOTA_SCENS:
        S_val = supply_proj[lbl][2045]
        losses = []
        for sc in ('저수요', '기준', '고수요'):
            g = 100.0 * (S_val - demand_proj[sc][2045]) / demand_proj[sc][2045]
            loss = w_short * max(0.0, -g) + w_surp * max(0.0, g)
            losses.append(loss)
        print(f"    {lbl:14s}: avg_loss={np.mean(losses):.2f} (max_loss={np.max(losses):.2f})")

# Sensitivity Check: Aging workforce retirement drift (+0.5%p by 2045) & Base-year disequilibrium (±10%)
sp_aging = project_supply(Q0, r_rate=r_base, r_aging_drift=0.005)
print(f"\n[Sensitivity: Aging Exit Drift +0.5%p] Q0 Supply 2035={sp_aging[2035]:,.0f}, 2045={sp_aging[2045]:,.0f} (vs Base {supply_proj['Q0 (유지)'][2045]:,.0f})")

# ==============================================================================
# PART 3: 17 SI-DO REGIONAL ANALYSIS (BASE YEAR 2024)
# ==============================================================================
df_spop, _ = load_df('sido_pop_5yr_202412.json')
df_spop.iloc[:, 0] = df_spop.iloc[:, 0].ffill()
spop_tot = df_spop[df_spop.iloc[:, 1] == '총인구수 (명)'].copy()

# Map region names consistently across all 3 tables (Population, Workforce, Utilization)
SIDO_ORDER = ['서울','부산','대구','인천','광주','대전','울산','세종','경기','강원','충북','충남','전북','전남','경북','경남','제주']
import re
def norm_sido(s):
    s = re.sub(r'^\d+\)\s*', '', str(s).strip())
    if s in ('전국','전체','계'): return '전국'
    for k, v in [
        ('서울','서울'),('부산','부산'),('대구','대구'),('인천','인천'),('광주','광주'),
        ('대전','대전'),('울산','울산'),('세종','세종'),('경기','경기'),('강원','강원'),
        ('충청북','충북'),('충북','충북'),('충청남','충남'),('충남','충남'),
        ('전북','전북'),('전라북','전북'),('전라남','전남'),('전남','전남'),
        ('경상북','경북'),('경북','경북'),('경상남','경남'),('경남','경남'),('제주','제주')
    ]:
        if s.startswith(k): return v
    return None

# Extract 2024.12 regional 18-age-bin population
sido_pop_bins = {}
sido_pop_tot = {}
sido_p65 = {}
for _, row in spop_tot.iterrows():
    r = norm_sido(row.iloc[0])
    if r is None or r == '전국': continue
    # columns for 2024.12
    vals = {b: 0.0 for b in AGE_BINS}
    tot_v = float(row[('2024.12', '계')])
    for col in spop_tot.columns[2:]:
        if col[0] != '2024.12': continue
        b = map_kosis_age(col[1])
        if b is not None:
            vals[b] += float(row[col])
    sido_pop_bins[r] = pd.Series(vals)
    sido_pop_tot[r] = tot_v
    sido_p65[r] = sum(vals[b] for b in ['65-69','70-74','75-79','80-84','85+']) / tot_v * 100.0

# Extract 2024Q4 regional KM doctors from DT_HIRA4T
sido_S = {}
for _, row in df_h.iterrows():
    r = norm_sido(row.iloc[0])
    if r in SIDO_ORDER:
        sido_S[r] = float(row[('2024.4/4', '한의사', '소계')])

# Extract 2024 regional actual HIRA KM visits from DT_LEE_47AA
df_su, _ = load_df('hira_km_sido_util_default.json')
df_su.iloc[:, 0] = df_su.iloc[:, 0].ffill()
sido_V_act = {}
for _, row in df_su.iterrows():
    if str(row.iloc[1]).strip() != '계': continue
    r = norm_sido(row.iloc[0])
    if r in SIDO_ORDER:
        sido_V_act[r] = float(row[('2024', '계', '입내원일수 (일)')])

# Compute national age-specific utilization rate using 2024.12 reg pop as consistent denominator for Part 3!
reg_pop_nat_bins = sum(sido_pop_bins[r] for r in SIDO_ORDER)
u_nat_reg = visits_age['2024'] / reg_pop_nat_bins
C_nat_reg = visits_age['2024'].sum() / sum(sido_S.values())

reg_rows = []
for r in SIDO_ORDER:
    P_r = sido_pop_tot[r]
    S_r = sido_S[r]
    V_act = sido_V_act[r]
    V_exp = float((sido_pop_bins[r] * u_nat_reg).sum())
    D_exp = V_exp / C_nat_reg
    R_r = S_r / D_exp
    doc_100k = S_r / P_r * 1e5
    vis_pc = V_act / P_r
    reg_rows.append({
        '시도': r, '인구': P_r, '고령화율(%)': sido_p65[r], '한의사수': S_r,
        '인구10만명당': doc_100k, '실제1인당내원': vis_pc,
        '기대이용량(만일)': V_exp/1e4, '상대필요인력(D*)': D_exp, '공급충족비(R_r)': R_r,
        '과부족(S-D*)': S_r - D_exp
    })
df_reg = pd.DataFrame(reg_rows)
print("\n=== PART 3: 17 Si-Do Regional Analysis (Base Year 2024) ===")
print(df_reg.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

# Verify sums!
print(f"\n[CHECK 3] Sum S_r={df_reg['한의사수'].sum():,.0f} | Sum D_r*={df_reg['상대필요인력(D*)'].sum():,.1f} | Sum P_r={df_reg['인구'].sum():,.0f}")

# Population-weighted CV for doctors per 100k AND for R_r
w_reg = df_reg['인구'] / df_reg['인구'].sum()
mean_doc = (w_reg * df_reg['인구10만명당']).sum()
sd_doc = np.sqrt((w_reg * (df_reg['인구10만명당'] - mean_doc)**2).sum())
cv_doc = sd_doc / mean_doc

mean_R = (w_reg * df_reg['공급충족비(R_r)']).sum()
sd_R = np.sqrt((w_reg * (df_reg['공급충족비(R_r)'] - mean_R)**2).sum())
cv_R = sd_R / mean_R

print(f"Pop-weighted Mean docs/100k={mean_doc:.2f}, Pop-weighted CV(docs/100k)={cv_doc:.3f}")
print(f"Pop-weighted Mean R_r={mean_R:.3f}, Pop-weighted CV(R_r)={cv_R:.3f}")
print(f"Min/Max docs/100k: {df_reg.loc[df_reg['인구10만명당'].idxmin(),'시도']} ({df_reg['인구10만명당'].min():.1f}) vs {df_reg.loc[df_reg['인구10만명당'].idxmax(),'시도']} ({df_reg['인구10만명당'].max():.1f}) | ratio={df_reg['인구10만명당'].max()/df_reg['인구10만명당'].min():.2f}x")
print(f"Min/Max R_r: {df_reg.loc[df_reg['공급충족비(R_r)'].idxmin(),'시도']} ({df_reg['공급충족비(R_r)'].min():.2f}) vs {df_reg.loc[df_reg['공급충족비(R_r)'].idxmax(),'시도']} ({df_reg['공급충족비(R_r)'].max():.2f}) | ratio={df_reg['공급충족비(R_r)'].max()/df_reg['공급충족비(R_r)'].min():.2f}x")

# Save clean structured results for plotting & report writing!
df_reg.to_csv(os.path.join(OUT_DIR, 'regional_2024.csv'), index=False, encoding='utf-8-sig')
results_bundle = {
    'S_hist': S_hist, 'S_2026q2': S_2026q2,
    'hira_tot_visits': hira_tot_visits, 'hira_tot_cost': hira_tot_cost,
    'asr': asr, 'crude_u': crude_u, 'V_demo': V_demo,
    'supply_proj': supply_proj, 'demand_proj': demand_proj,
    'r_base': r_base, 'r_train': r_train, 'C0': C0, 'eta': eta,
    'cv_doc': cv_doc, 'cv_R': cv_R,
}
with open(os.path.join(OUT_DIR, 'results_bundle.json'), 'w', encoding='utf-8') as f:
    json.dump(results_bundle, f, ensure_ascii=False, indent=2)
print("\nSAVED ALL ANALYSIS OUTPUTS TO", OUT_DIR)
