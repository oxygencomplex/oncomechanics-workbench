import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, odeint
from scipy.optimize import minimize_scalar
import io
from matplotlib.backends.backend_pdf import PdfPages
import itertools

st.set_page_config(page_title="OncoMechanics Ultimate v4.1", page_icon="🧬", layout="wide")

st.title("🧬 OncoMechanics Ultimate v4.1")
st.markdown("""
### **Complete Oncology Decision Support + Cost Optimization**
Now includes multi‑modality scenarios (vaccine, radiation, surgery, chemo) with cost‑effectiveness frontier.
""")

# -----------------------------------------------------------------------------
# 1. DEFAULT PRESETS (same as v4.0)
# -----------------------------------------------------------------------------
CANCER_PRESETS = {
    "Breast Cancer": {
        "growth_rate_per_year": 2.0,
        "pre_angio_growth_rate": 0.4,
        "baseline_mut_rate": 1e-7,
        "default_diameter_mm": 31.0,
        "drug_diffusion_coeff": 5e-7,
        "drug_clearance_rate": 1.5e-4,
    },
    "Lung Cancer": {
        "growth_rate_per_year": 5.0,
        "pre_angio_growth_rate": 0.8,
        "baseline_mut_rate": 5e-7,
        "default_diameter_mm": 40.0,
        "drug_diffusion_coeff": 7e-7,
        "drug_clearance_rate": 2.0e-4,
    },
    "Pancreatic Cancer": {
        "growth_rate_per_year": 10.0,
        "pre_angio_growth_rate": 1.2,
        "baseline_mut_rate": 1e-6,
        "default_diameter_mm": 25.0,
        "drug_diffusion_coeff": 3e-7,
        "drug_clearance_rate": 2.5e-4,
    }
}

SCENARIO_PRESETS = {
    "No Known Exposure": {"exp_start": 2010, "exp_end": 2010, "mult": 1.0},
    "Pesticides (2010-2018)": {"exp_start": 2010, "exp_end": 2018, "mult": 3.5},
    "Industrial Solvents (2015-2020)": {"exp_start": 2015, "exp_end": 2020, "mult": 5.0},
}

CELL_DENSITY = 1e8
ANGIOGENIC_SWITCH_CELLS = 1e6

# -----------------------------------------------------------------------------
# 2. SIDEBAR (ALL CLINICAL INPUTS)
# -----------------------------------------------------------------------------
st.sidebar.header("👩‍⚕️ Clinical Input")
age = st.sidebar.number_input("Age (years)", 18, 100, 40)
tumor_diameter = st.sidebar.slider("Tumor diameter (mm)", 5.0, 100.0, 31.0, 0.5)
tumor_type = st.sidebar.selectbox("Tumor type", list(CANCER_PRESETS.keys()))
c_params = CANCER_PRESETS[tumor_type].copy()
prior_tx = st.sidebar.selectbox("Prior treatment", ["None", "Single agent", "Combination"])
kill_rate = st.sidebar.slider("Kill rate (1/day)", 0.0, 1.0, 0.15, 0.01)
cross_resist = st.sidebar.slider("Cross-resistance", 0.0, 1.0, 0.15, 0.01)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Model Settings")
mut_rate_base = st.sidebar.number_input("Mutation rate/div", 1e-10, 1e-6, 1e-9, format="%.1e")
cell_density = st.sidebar.number_input("Cell density (/mm³)", 1e7, 1e9, 1e8, format="%.0e")
carrying_cap = st.sidebar.number_input("Carrying capacity", 1e9, 1e12, 1e11, format="%.0e")
if tumor_type == "Breast Cancer":
    growth_rate_breast = st.sidebar.number_input("Growth rate (Breast, /year)", 0.5, 10.0, 2.0, 0.1)
    c_params["growth_rate_per_year"] = growth_rate_breast
drug_diff = st.sidebar.number_input("Drug diffusivity (mm²/h)", 0.01, 1.0, 0.1, 0.01)

st.sidebar.markdown("---")
st.sidebar.subheader("🌾 Historical Exposure")
scenario = st.sidebar.selectbox("Exposure scenario", list(SCENARIO_PRESETS.keys()))
exp = SCENARIO_PRESETS[scenario]
exp_start = st.sidebar.number_input("Start year", 2000, 2025, exp["exp_start"])
exp_end = st.sidebar.number_input("End year", 2000, 2025, exp["exp_end"])
mut_mult = st.sidebar.number_input("Mutation multiplier", 1.0, 10.0, exp["mult"], 0.1)
if exp_start > exp_end: st.sidebar.error("Start > End"); st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("🧬 Evolution & Immune")
fitness_cost = st.sidebar.slider("Fitness penalty (%)", 0, 50, 10, 5) / 100.0
immune_kill = st.sidebar.slider("Immune kill (cells/day)", 0, int(1e7), int(1e6), int(1e5), format="%d")
metastatic_seed = st.sidebar.slider("Metastatic seeding (per 1e9 cells/day)", 0.0, 10.0, 1.0, 0.1) / 1e9

st.sidebar.markdown("---")
st.sidebar.subheader("💊 Base Treatment Protocol")
horizon_days = st.sidebar.slider("Treatment window (days)", 30, 360, 180, 10)
upper_thresh = st.sidebar.slider("Upper threshold (% baseline)", 100, 150, 110, 5) / 100.0
lower_thresh = st.sidebar.slider("Lower threshold (% baseline)", 30, 90, 70, 5) / 100.0

# -----------------------------------------------------------------------------
# 3. COMMON CALCULATIONS (same as v4.0)
# -----------------------------------------------------------------------------
tumor_radius_cm = (tumor_diameter / 10.0) / 2.0
tumor_vol_cm3 = (4/3)*np.pi*tumor_radius_cm**3
diagnosed_cells = tumor_vol_cm3 * cell_density
if carrying_cap < diagnosed_cells:
    carrying_cap = diagnosed_cells * 5.0

def back_2phase(N_diag, r_post, r_pre, K, N_switch, t_diag):
    if N_diag >= K: N_diag = K*0.999
    t2 = -np.log(np.log(N_diag/K)/np.log(N_switch/K))/r_post if r_post>0 else 0
    t1 = np.log(N_switch/1.0)/r_pre if r_pre>0 else 0
    init = t_diag - (t1+t2)
    switch = init + t1
    return init, switch
init_year, angiogenesis_year = back_2phase(diagnosed_cells, c_params["growth_rate_per_year"],
                                           c_params["pre_angio_growth_rate"],
                                           carrying_cap, ANGIOGENIC_SWITCH_CELLS, 2026)

def hist_mutation(init_y, switch_y, diag_y, exp_s, exp_e, base_mu, mult, r_pre, r_post, K, N_switch, cross):
    years = np.linspace(init_y, diag_y, 1000)
    dt = (diag_y - init_y)/1000.0
    Ns, mus, divs = [], [], []
    for y in years:
        if y < switch_y:
            N = np.exp(r_pre*(y-init_y))
            net = r_pre*N
        else:
            N = K*np.exp(np.log(N_switch/K)*np.exp(-r_post*(y-switch_y)))
            net = r_post*np.log(K/N)*N if N<K else 0
        N = max(1, N)
        mu = base_mu*mult if exp_s<=y<=exp_e else base_mu
        Ns.append(N); mus.append(mu); divs.append(max(0, net))
    integral = np.sum(np.array(mus)*np.array(divs)*dt)
    p_single = 1 - np.exp(-integral)
    return years, np.array(Ns), np.array(mus), p_single, p_single, p_single*cross

years_axis, cell_hist, mut_hist, pA, pB, pAB = hist_mutation(
    init_year, angiogenesis_year, 2026, exp_start, exp_end,
    mut_rate_base, mut_mult, c_params["pre_angio_growth_rate"],
    c_params["growth_rate_per_year"], carrying_cap, ANGIOGENIC_SWITCH_CELLS, cross_resist
)

if prior_tx == "Single agent":
    pA = min(1.0, pA*1.5); pB = min(1.0, pB*1.5); pAB = min(1.0, pAB*2.0)
elif prior_tx == "Combination":
    pA = min(1.0, pA*2.0); pB = min(1.0, pB*2.0); pAB = min(1.0, pAB*3.0)

def penetration(diam_mm, D, k):
    R = (diam_mm/10.0)/2.0
    if R<=0: return 1.0, np.array([0]), np.array([1.0])
    alpha = np.sqrt(k/D) if D>0 else 1e6
    r = np.linspace(1e-5, R, 100)
    C = (np.sinh(alpha*r)/r)/(np.sinh(alpha*R)/R)
    return np.mean(C), r*10.0, C
mean_pen, radial_mm, conc_prof = penetration(tumor_diameter, drug_diff, c_params["drug_clearance_rate"])

RAB0 = diagnosed_cells * pAB
RA0 = max(0, diagnosed_cells*pA - RAB0)
RB0 = max(0, diagnosed_cells*pB - RAB0)
S0 = max(0, diagnosed_cells - (RA0+RB0+RAB0))
init_clones = [S0, RA0, RB0, RAB0, 0.0]

# -----------------------------------------------------------------------------
# 4. ODE SYSTEM (4 clones + metastasis + immune)
# -----------------------------------------------------------------------------
def ode_sys(t, y, r_daily, K, Emax, Ceff, dA, dB, penalty, imm_kill, seed_eff):
    S,RA,RB,RAB,M = y
    N = S+RA+RB+RAB
    if N<=0: return [0,0,0,0,0]
    logf = max(0, np.log(K/N)) if N<K else 0
    fitS, fitA, fitB, fitAB = 1.0, 1.0-penalty, 1.0-penalty, 1.0-1.5*penalty
    immune = imm_kill/(N+1e6)
    dS = (r_daily*fitS*logf)*S - (Emax*Ceff*dA)*S - (Emax*Ceff*dB)*S - immune*S
    dRA = (r_daily*fitA*logf)*RA - (Emax*Ceff*dB)*RA - immune*RA
    dRB = (r_daily*fitB*logf)*RB - (Emax*Ceff*dA)*RB - immune*RB
    dRAB = (r_daily*fitAB*logf)*RAB - immune*RAB
    dM = seed_eff * N
    return [dS, dRA, dRB, dRAB, dM]

def run_strategy(strat, days, r_daily, K, Emax, Ceff, init, up, low, penalty, imm_kill, seed):
    t = np.linspace(0, days, days+1)
    hist = [np.array(init)]
    doses = []
    curr = np.array(init)
    baseline = np.sum(init[:4])
    therapy = True
    for day in range(days):
        mass = np.sum(curr[:4])
        if strat == "Adaptive":
            if therapy and mass < baseline*low: therapy = False
            elif not therapy and mass > baseline*up: therapy = True
            dA = dB = 1.0 if therapy else 0.0
        elif strat == "MTD":
            dA = dB = 1.0
        else:
            dA = dB = strat
        doses.append(dA)
        sol = solve_ivp(ode_sys, (day, day+1), curr, args=(r_daily,K,Emax,Ceff,dA,dB,penalty,imm_kill,seed), method='RK45', rtol=1e-5)
        curr = np.maximum(0.0, sol.y[:,-1])
        hist.append(curr)
    return t, np.array(hist).T, np.array(doses)

r_daily = c_params["growth_rate_per_year"] / 365.0

t_axis, hist_mtd, _ = run_strategy("MTD", horizon_days, r_daily, carrying_cap, kill_rate, mean_pen,
                                   init_clones, 0, 0, fitness_cost, immune_kill, metastatic_seed)
_, hist_adapt, doses_adapt = run_strategy("Adaptive", horizon_days, r_daily, carrying_cap, kill_rate, mean_pen,
                                          init_clones, upper_thresh, lower_thresh, fitness_cost, immune_kill, metastatic_seed)

def metro_obj(d):
    _, h, _ = run_strategy(d, horizon_days, r_daily, carrying_cap, kill_rate, mean_pen,
                           init_clones, 0, 0, fitness_cost, immune_kill, metastatic_seed)
    return np.sum(h[:4,-1])
opt = minimize_scalar(metro_obj, bounds=(0.05,0.95), method='bounded')
best_metro = opt.x if opt.success else 0.5
_, hist_metro, _ = run_strategy(best_metro, horizon_days, r_daily, carrying_cap, kill_rate, mean_pen,
                                init_clones, 0, 0, fitness_cost, immune_kill, metastatic_seed)

# -----------------------------------------------------------------------------
# 5. GOLDIE‑COLDMAN, STOCHASTIC, COMPETITION, PENETRATION, OPTIMAL DOSE (same as v4.0)
# -----------------------------------------------------------------------------
def goldie_coldman_prob(diam, mut_rate, density=1e8):
    vol = (4/3)*np.pi*(diam/2)**3
    cells = vol * density
    return 1 - np.exp(-cells * mut_rate)
gc_prob = goldie_coldman_prob(tumor_diameter, mut_rate_base, cell_density)

def stochastic_growth(x0, a, b, sigma, t, nsim=200):
    dt = t[1]-t[0]
    all_traj = []
    for _ in range(nsim):
        x = np.zeros(len(t))
        x[0]=x0
        for i in range(1,len(t)):
            dW = np.sqrt(dt)*np.random.normal()
            det = (a*x[i-1] - b*x[i-1]*np.log(max(x[i-1],1e-6)))*dt
            stoch = sigma*x[i-1]*dW
            x[i]=max(x[i-1]+det+stoch,0)
        all_traj.append(x)
    all_traj = np.array(all_traj)
    return np.median(all_traj,0), np.percentile(all_traj,10,0), np.percentile(all_traj,90,0)
t_stoch = np.linspace(0, 365, 200)
x0_stoch = diagnosed_cells
a_daily = c_params["growth_rate_per_year"]/365.0
b_daily = a_daily/np.log(carrying_cap) if carrying_cap>1 else 0.02/365
median, low, high = stochastic_growth(x0_stoch, a_daily, b_daily, 0.1, t_stoch, 50)

def comp_ode_orig(y, t, r_s, r_r, K, treat_func, kill_s, kill_r):
    S, R = y
    treat = treat_func(t)
    dS = r_s * S * (1 - (S+R)/K) - treat * kill_s * S
    dR = r_r * R * (1 - (S+R)/K) - treat * kill_r * R
    return [dS, dR]
t_comp = np.linspace(0, 300, 300)
S0_comp = 0.99 * diagnosed_cells
R0_comp = 0.01 * diagnosed_cells
treat_func = lambda t: 1.0 if 30 <= t <= 180 else 0.0
kill_r_orig = cross_resist * kill_rate
sol_comp = odeint(comp_ode_orig, [S0_comp, R0_comp], t_comp,
                  args=(a_daily, a_daily*0.9, carrying_cap, treat_func, kill_rate, kill_r_orig))

def find_optimal_constant(x0, a, b, days, target=1e9):
    bestD = None
    bestTot = float('inf')
    for D in np.arange(0,1.01,0.01):
        a_eff = a*(1-D)
        t = np.linspace(0,days,200)
        x = odeint(lambda x,t: (a_eff*x - b*x*np.log(max(x,1e-6)) if x>0 else 0), x0, t)
        if x[-1,0] <= target:
            tot = D*days
            if tot < bestTot:
                bestTot = tot
                bestD = D
    if bestD is None: return None
    a_eff = a*(1-bestD)
    t = np.linspace(0,days,200)
    x = odeint(lambda x,t: (a_eff*x - b*x*np.log(max(x,1e-6)) if x>0 else 0), x0, t)
    return bestD, x[-1,0]
opt_constant = find_optimal_constant(diagnosed_cells, a_daily, b_daily, 180)

# -----------------------------------------------------------------------------
# 6. FINANCIAL ADVICE (same as v4.0)
# -----------------------------------------------------------------------------
def financial_advice(primary_final, met_final, strategy):
    drug_cost_per_day = 500
    monitoring_cost_per_scan = 2000
    hospital_day_cost = 1500
    if strategy == "MTD":
        days_on = horizon_days
        drug_total = drug_cost_per_day * 2 * days_on
    elif strategy == "Adaptive":
        days_on = int(np.sum(doses_adapt))
        drug_total = drug_cost_per_day * 2 * days_on
    else:
        days_on = horizon_days
        drug_total = drug_cost_per_day * 1 * days_on
    scans = max(1, horizon_days // 60)
    scan_total = monitoring_cost_per_scan * scans
    hospital_days = 14 if (primary_final > 1e10 or met_final > 1e3) else (7 if primary_final > 1e9 else 0)
    hospital_total = hospital_days * hospital_day_cost
    total_cost = drug_total + scan_total + hospital_total
    return {"strategy": strategy, "drug_cost": drug_total, "scan_cost": scan_total,
            "hospital_cost": hospital_total, "total_cost": total_cost,
            "hospital_days": hospital_days, "days_on_drug": days_on}

fin_mtd = financial_advice(np.sum(hist_mtd[:4,-1]), hist_mtd[4,-1], "MTD")
fin_adapt = financial_advice(np.sum(hist_adapt[:4,-1]), hist_adapt[4,-1], "Adaptive")
fin_metro = financial_advice(np.sum(hist_metro[:4,-1]), hist_metro[4,-1], "Metronomic")

# -----------------------------------------------------------------------------
# 7. UI TABS (add new tab for cost optimization)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 Goldie‑Coldman", "🎲 Stochastic Growth", "🧬 Competition", "💊 Penetration",
    "🎯 Optimal Dose", "📋 Full Summary", "🔬 Trial & Financial", "💊 Cost Optimization"
])

with tab1:
    st.subheader("Goldie‑Coldman")
    st.metric("Resistance probability", f"{gc_prob:.1%}")
    fig, ax = plt.subplots()
    diam_vals = np.linspace(1,100,200)
    probs = [goldie_coldman_prob(d, mut_rate_base, cell_density) for d in diam_vals]
    ax.plot(diam_vals, probs)
    ax.axvline(tumor_diameter, color='red', ls='--')
    st.pyplot(fig)

with tab2:
    st.subheader("Stochastic Growth (90% CI)")
    fig, ax = plt.subplots()
    ax.plot(t_stoch, median, 'b-', label='Median')
    ax.fill_between(t_stoch, low, high, alpha=0.3)
    ax.set_yscale('log')
    st.pyplot(fig)

with tab3:
    st.subheader("Two‑Clone Competition")
    fig, ax = plt.subplots()
    ax.plot(t_comp, sol_comp[:,0], label='Sensitive')
    ax.plot(t_comp, sol_comp[:,1], label='Resistant')
    ax.axvspan(30, 180, alpha=0.2, color='gray')
    ax.set_yscale('log')
    ax.legend()
    st.pyplot(fig)

with tab4:
    st.subheader("Drug Penetration")
    fig, ax = plt.subplots()
    ax.plot(radial_mm, conc_prof*100)
    ax.axvline(0.7*tumor_diameter/2, color='red', ls='--')
    st.pyplot(fig)
    st.metric("Mean penetration", f"{mean_pen*100:.1f}%")

with tab5:
    st.subheader("Optimal Constant Dose")
    if opt_constant:
        st.success(f"Optimal dose = {opt_constant[0]*100:.0f}% MTD")
        st.metric("Predicted final cells", f"{opt_constant[1]:.2e}")
    else:
        st.error("No safe dose found")

with tab6:
    st.subheader("📋 Full Summary Report")
    st.markdown(f"**Patient:** Age {age}, {tumor_type}, diameter {tumor_diameter} mm, prior {prior_tx}")
    st.markdown(f"**Resistance fractions:** S={S0/diagnosed_cells:.1%}, RA={RA0/diagnosed_cells:.1%}, RB={RB0/diagnosed_cells:.1%}, RAB={RAB0/diagnosed_cells:.1%}")
    df_out = pd.DataFrame({
        "Strategy": ["MTD", "Adaptive", "Metronomic"],
        "Final Primary": [f"{np.sum(hist_mtd[:4,-1]):.2e}", f"{np.sum(hist_adapt[:4,-1]):.2e}", f"{np.sum(hist_metro[:4,-1]):.2e}"],
        "Metastatic Index": [f"{hist_mtd[4,-1]:.2f}", f"{hist_adapt[4,-1]:.2f}", f"{hist_metro[4,-1]:.2f}"],
        "Multi-Res %": [f"{hist_mtd[3,-1]/np.sum(hist_mtd[:4,-1])*100:.1f}%" for _ in range(3)]
    })
    st.table(df_out)
    if np.sum(hist_adapt[:4,-1]) < np.sum(hist_mtd[:4,-1]):
        st.success("✅ Adaptive therapy yields lowest primary burden – recommend adaptive protocol.")
    else:
        st.info("ℹ️ MTD or metronomic may be preferred based on other factors.")

with tab7:
    st.subheader("🔬 Trial & Financial")
    st.markdown("### Financial Comparison")
    fin_df = pd.DataFrame([
        {"Strategy": fin_mtd["strategy"], "Drug Cost": f"${fin_mtd['drug_cost']:,.0f}", "Scan Cost": f"${fin_mtd['scan_cost']:,.0f}",
         "Hospital Cost": f"${fin_mtd['hospital_cost']:,.0f}", "Total": f"${fin_mtd['total_cost']:,.0f}"},
        {"Strategy": fin_adapt["strategy"], "Drug Cost": f"${fin_adapt['drug_cost']:,.0f}", "Scan Cost": f"${fin_adapt['scan_cost']:,.0f}",
         "Hospital Cost": f"${fin_adapt['hospital_cost']:,.0f}", "Total": f"${fin_adapt['total_cost']:,.0f}"},
        {"Strategy": fin_metro["strategy"], "Drug Cost": f"${fin_metro['drug_cost']:,.0f}", "Scan Cost": f"${fin_metro['scan_cost']:,.0f}",
         "Hospital Cost": f"${fin_metro['hospital_cost']:,.0f}", "Total": f"${fin_metro['total_cost']:,.0f}"}
    ])
    st.table(fin_df)
    if fin_adapt["total_cost"] < fin_mtd["total_cost"]:
        st.success("Adaptive therapy is cost‑saving compared to continuous MTD.")

with tab8:
    st.subheader("💊 Cost Optimization Scenarios (Vaccine, Radiation, Surgery, Duration)")
    st.markdown("Explore combinations to reduce total cost while keeping final tumor burden below a threshold.")

    max_acceptable = st.number_input("Maximum acceptable final primary burden (cells)", value=5e9, step=1e9, format="%.0e")
    run_opt = st.button("Run Multi‑modality Optimization", type="primary")

    if run_opt:
        # Define options
        durations = [180, 360]  # 6 or 12 months
        vaccine_opts = [False, True]
        radiation_opts = [False, True]
        surgery_opts = [False, True]

        # Costs (USD)
        vaccine_cost = 10000
        radiation_cost_per_session = 3000
        radiation_sessions = 20
        radiation_total_cost = radiation_cost_per_session * radiation_sessions
        surgery_cost = 50000

        results = []
        progress_bar = st.progress(0)
        total_combos = len(durations) * len(vaccine_opts) * len(radiation_opts) * len(surgery_opts)
        idx = 0

        for dur, vacc, rad, surg in itertools.product(durations, vaccine_opts, radiation_opts, surgery_opts):
            # Modify initial clones for surgery (90% reduction)
            mod_init = init_clones.copy()
            if surg:
                for i in range(4):
                    mod_init[i] *= 0.1

            # Radiation: extra kill 0.05 for first 30 days
            # We'll run a two‑phase simulation
            if rad:
                # Phase 1: 30 days with enhanced kill
                _, hist1, _ = run_strategy("Adaptive", 30, r_daily, carrying_cap, kill_rate+0.05, mean_pen,
                                           mod_init, upper_thresh, lower_thresh, fitness_cost, immune_kill, metastatic_seed)
                final_state = hist1[:,-1]
                # Phase 2: remaining days with normal kill
                _, hist2, _ = run_strategy("Adaptive", dur-30, r_daily, carrying_cap, kill_rate, mean_pen,
                                           final_state, upper_thresh, lower_thresh, fitness_cost, immune_kill, metastatic_seed)
                final_primary = np.sum(hist2[:4,-1])
                final_met = hist2[4,-1]
            else:
                # No radiation, single run
                _, hist, _ = run_strategy("Adaptive", dur, r_daily, carrying_cap, kill_rate, mean_pen,
                                          mod_init, upper_thresh, lower_thresh, fitness_cost, immune_kill, metastatic_seed)
                final_primary = np.sum(hist[:4,-1])
                final_met = hist[4,-1]

            # Calculate costs
            drug_days = dur  # simplified (adaptive reduces drug days, but for comparison we assume full duration)
            drug_cost = 500 * 2 * drug_days
            scan_cost = 2000 * (dur // 60)
            hospital_days = 7 if final_primary > 1e9 else 0
            hospital_cost = hospital_days * 1500
            surg_cost = surgery_cost if surg else 0
            rad_cost = radiation_total_cost if rad else 0
            vacc_cost_actual = vaccine_cost if vacc else 0
            total_cost = drug_cost + scan_cost + hospital_cost + surg_cost + rad_cost + vacc_cost_actual

            acceptable = final_primary <= max_acceptable

            results.append({
                "Duration (months)": dur//30,
                "Vaccine": "Yes" if vacc else "No",
                "Radiation": "Yes" if rad else "No",
                "Surgery": "Yes" if surg else "No",
                "Final Primary": final_primary,
                "Metastatic Index": final_met,
                "Total Cost (USD)": total_cost,
                "Acceptable": acceptable
            })

            idx += 1
            progress_bar.progress(idx / total_combos)

        df_opt = pd.DataFrame(results)
        st.dataframe(df_opt.style.format({"Final Primary": "{:.2e}", "Total Cost (USD)": "${:,.0f}"}))

        # Pareto frontier
        df_sorted = df_opt.sort_values("Total Cost (USD)").reset_index(drop=True)
        pareto = []
        min_primary = float('inf')
        for _, row in df_sorted.iterrows():
            if row["Final Primary"] < min_primary:
                pareto.append(row)
                min_primary = row["Final Primary"]
        df_pareto = pd.DataFrame(pareto)

        st.markdown("### Pareto Frontier (Cost vs. Efficacy)")
        fig, ax = plt.subplots()
        ax.scatter(df_opt["Total Cost (USD)"], df_opt["Final Primary"], alpha=0.5, label="All scenarios")
        ax.scatter(df_pareto["Total Cost (USD)"], df_pareto["Final Primary"], color="red", label="Pareto optimal")
        ax.set_xlabel("Total Cost (USD)")
        ax.set_ylabel("Final Primary Burden (cells)")
        ax.set_yscale('log')
        ax.legend()
        st.pyplot(fig)

        # Best acceptable
        acceptable_df = df_opt[df_opt["Acceptable"] == True]
        if not acceptable_df.empty:
            best = acceptable_df.loc[acceptable_df["Total Cost (USD)"].idxmin()]
            st.success(f"**Lowest‑cost acceptable strategy:** {best['Duration (months)']} months, Vaccine={best['Vaccine']}, Radiation={best['Radiation']}, Surgery={best['Surgery']} → Total Cost = ${best['Total Cost (USD)']:,.0f}, Final Primary = {best['Final Primary']:.2e}")
        else:
            st.error("No scenario meets the acceptable primary burden threshold. Consider increasing threshold or adding more aggressive treatments.")

        # Export option
        csv = df_opt.to_csv(index=False).encode('utf-8')
        st.download_button("Download results as CSV", csv, "cost_optimization.csv", "text/csv")

# -----------------------------------------------------------------------------
# 8. PDF EXPORT (optional, same as v4.0)
# -----------------------------------------------------------------------------
def export_pdf():
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig, ax = plt.subplots(figsize=(8.5,11))
        ax.axis('off')
        text = f"OncoMechanics v4.1 Report\nPatient: Age {age}, {tumor_type}, diameter {tumor_diameter} mm\nResistance fractions: S={S0/diagnosed_cells:.1%}, RA={RA0/diagnosed_cells:.1%}, RB={RB0/diagnosed_cells:.1%}, RAB={RAB0/diagnosed_cells:.1%}\n\nMTD: Primary = {np.sum(hist_mtd[:4,-1]):.2e}, Mets = {hist_mtd[4,-1]:.2f}\nAdaptive: Primary = {np.sum(hist_adapt[:4,-1]):.2e}, Mets = {hist_adapt[4,-1]:.2f}\nMetronomic: Primary = {np.sum(hist_metro[:4,-1]):.2e}, Mets = {hist_metro[4,-1]:.2f}\n\nCosts: MTD ${fin_mtd['total_cost']:,.0f}, Adaptive ${fin_adapt['total_cost']:,.0f}, Metronomic ${fin_metro['total_cost']:,.0f}"
        ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=10, va='top')
        pdf.savefig(fig)
        plt.close(fig)
    buffer.seek(0)
    return buffer

st.markdown("---")
pdf_data = export_pdf()
st.download_button("📥 Download Complete PDF Report", data=pdf_data,
                   file_name=f"OncoMechanics_Report_{tumor_type.replace(' ', '_')}.pdf",
                   mime="application/pdf")

st.caption("v4.1 – Now includes cost optimization with vaccine, radiation, surgery, and variable duration.")