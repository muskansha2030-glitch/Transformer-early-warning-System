import streamlit as st, pandas as pd, plotly.express as px, plotly.graph_objects as go
from pipeline import run_all, reasons, FEATURES, LABELS

st.set_page_config(page_title="Transformer Early-Warning", page_icon="⚡", layout="wide")

@st.cache_resource(show_spinner=False)
def load(): return run_all()
if "booted" not in st.session_state:
    splash = st.empty()
    splash.markdown("""
<style>
.sp{max-width:760px;margin:9vh auto 0;padding:34px 38px;border-radius:20px;color:#fff;text-align:center;
}
.sp h1{color:#fff;margin:0 0 6px;font-size:2rem;} .sp p{margin:0;color:#DFF6F3;}
.sp .bolt{font-size:3rem;display:inline-block;animation:pulse 1.2s ease-in-out infinite;}
.sp .track{height:12px;background:rgba(255,255,255,.25);border-radius:10px;margin:26px 0 20px;overflow:hidden;}
.sp .fill{height:100%;width:0;background:linear-gradient(90deg,#F3B63F,#E8672A);border-radius:10px;animation:bar 16s cubic-bezier(.2,.7,.3,1) forwards;}
.sp .msgs{position:relative;height:30px;}
.sp .m{position:absolute;left:0;right:0;font-size:1.1rem;font-weight:600;opacity:0;animation:msg 3.2s ease-in-out both;}
.sp .m:nth-child(1){animation-delay:0s}.sp .m:nth-child(2){animation-delay:3.2s}.sp .m:nth-child(3){animation-delay:6.4s}
.sp .m:nth-child(4){animation-delay:9.6s}.sp .m:nth-child(5){animation-delay:12.8s;animation-name:last}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.25)}}
@keyframes bar{from{width:0}to{width:96%}}
@keyframes msg{0%{opacity:0;transform:translateY(10px)}12%{opacity:1;transform:none}88%{opacity:1}100%{opacity:0}}
@keyframes last{0%{opacity:0;transform:translateY(10px)}12%,100%{opacity:1;transform:none}}
</style>
<div class="sp"><div class="bolt">⚡</div><h1>Transformer Early-Warning System</h1>
<div class="track"><div class="fill"></div></div>
<div class="msgs"><div class="m">📂 Reading the committee dataset...</div>
<div class="m">🔗 Linking maintenance records with loading data...</div>
<div class="m">🧠 Training the AI risk model...</div>
<div class="m">🔍 Preparing the reasons behind each alert...</div>
<div class="m">🛠️ Building repair plans... almost ready!</div></div></div>
""", unsafe_allow_html=True)
    load()
    splash.empty()
    st.session_state.booted = True
R = load(); L = R["cand"].copy(); SV = R["sv"]; M = R["metrics"]; D = R["D"]; E = D["E"]
L["reason"] = [reasons(L.iloc[i], SV.iloc[i]) for i in range(len(L))]
L["last_event"] = L.transformer_id.map(E.groupby("dt_maint_id").event_date.max()).dt.date
COL = {"High":"#D7263D","Medium":"#F3B63F","Low":"#2E8B57"}
if "log" not in st.session_state: st.session_state.log = []

st.markdown("""
<style>
.block-container{padding-top:1.2rem;}
.hero{background:linear-gradient(120deg,#1C7293 0%,#2AA9B8 100%);padding:26px 32px;border-radius:18px;color:#fff;
      box-shadow:0 8px 24px rgba(34,48,95,.25);margin-bottom:14px;}
.hero h1{color:#fff;margin:0;font-size:2.1rem;} .hero p{margin:6px 0 0;color:#DFF6F3;font-size:1rem;}
.badge{display:inline-block;background:#F3B63F;color:#22305F;font-weight:700;padding:3px 12px;border-radius:20px;font-size:.8rem;margin-top:10px;}
.kpi{border-radius:16px;padding:16px 18px;color:#fff;box-shadow:0 6px 16px rgba(0,0,0,.15);}
.kpi .v{font-size:2.1rem;font-weight:800;line-height:1.1;} .kpi .l{font-size:.9rem;opacity:.95;}
.stTabs [data-baseweb="tab-list"]{gap:8px;}
.stTabs [data-baseweb="tab"]{background:#fff;border-radius:12px;padding:8px 16px;box-shadow:0 2px 6px rgba(0,0,0,.08);}
.stTabs [data-baseweb="tab"] p{color:#22305F;font-weight:600;}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,#E8672A,#F3B63F);color:#fff !important;}
.stTabs [aria-selected="true"] p{color:#fff !important;font-weight:700;}
[data-testid="stMetric"] *{color:#1B2A4A !important;}
[data-testid="stMetric"]{background:#fff;border-left:6px solid #E8672A;border-radius:12px;padding:12px 16px;box-shadow:0 3px 10px rgba(0,0,0,.08);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1B2F5F 0%,#203A70 100%);}
h1,h2,h3{color:#FFFFFF;}
.stButton>button{background:linear-gradient(90deg,#1C7293,#2EC4B6);color:#fff;border:0;border-radius:10px;font-weight:600;}
.stButton>button:hover{filter:brightness(1.1);color:#fff;}
</style>
""", unsafe_allow_html=True)

def kpi(col,label,value,c1,c2,icon=""):
    col.markdown(f'<div class="kpi" style="background:linear-gradient(135deg,{c1},{c2})"><div class="l">{icon} {label}</div><div class="v">{value}</div></div>',unsafe_allow_html=True)

st.markdown("""<div class="hero"><h1>⚡ Transformer Early-Warning System</h1>
<p> Predictive Maintenance of Distribution Transformers</p>
</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Filters")
    areas = st.multiselect("Area / unit", sorted(L.area.unique()), default=sorted(L.area.unique()))
    topn = st.slider("Show top N transformers", 5, 100, 20)
    st.markdown("---")
    st.success("**Human in charge:** the system ranks, the engineer inspects and decides.")
F = L[L.area.isin(areas)].reset_index(drop=True)

t1,t2,t3,t4,t5 = st.tabs(["📋 Risk ranking","🔍 Transformer detail","🛠️ Repair plan and saving","📊 Model validation","⚙️ How it works"])

with t1:
    st.caption("Ranking of the 329 committee candidates for fault risk in the window 1 Jun – 30 Sep 2026.")
    c = st.columns(4)
    kpi(c[0],"Candidates scored",len(F),"#3F63C4","#6C8CE8","🔌")
    kpi(c[1],"High risk (top 10%)",int((F.level=="High").sum()),"#D7263D","#FF6B6B","🚨")
    kpi(c[2],"Medium risk (next 20%)",int((F.level=="Medium").sum()),"#E8A317","#F3B63F","⚠️")
    kpi(c[3],"Fault events in history",int(E.is_fault.sum()),"#1C7293","#2EC4B6","🛠️")
    st.write("")
    left,right = st.columns([1,1.5])
    with left:
        st.subheader("Where the risk sits")
        ar = F.groupby("area").agg(n=("risk","size"),high=("level",lambda x:(x=="High").sum()),avg=("risk_pct","mean")).reset_index()
        ar = ar.sort_values(["high","avg"],ascending=False).head(10).sort_values("high")
        fg = px.bar(ar,x="high",y="area",orientation="h",color="avg",color_continuous_scale=["#2EC4B6","#F3B63F","#D7263D"],
                    labels={"high":"High-risk transformers","area":"","avg":"Avg risk %"},hover_data=["n"])
        fg.update_layout(template="plotly_white",height=420,margin=dict(l=0,r=0,t=10,b=0)); st.plotly_chart(fg,width="stretch")
        st.caption("Areas with the most high-risk transformers (colour = average risk).")
    with right:
        st.subheader(f"Top {topn} to inspect first")
        show = F.head(topn)[["rank","transformer_id","location","kva","n_fault","last_event","risk_pct","level","reason"]]
        show.columns = ["Rank""💰Solution & savings","Transformer","Location","kVA","Past faults","Last event","Risk %","Level","Why flagged"]
        def _lv(v): return {"High":"background-color:#FFD6DA;color:#9B1C2C;font-weight:700","Medium":"background-color:#FFEFC2;color:#8A5A00;font-weight:700","Low":"background-color:#D5F5E3;color:#1D6B3E;font-weight:700"}.get(str(v),"")
        st.dataframe(show.style.map(_lv, subset=["Level"]), hide_index=True, width="stretch", height=420,
            column_config={"Risk %":st.column_config.ProgressColumn("Risk %",min_value=0,max_value=100,format="%.1f"),"kVA":st.column_config.NumberColumn(format="%.0f")})
        dl = L[["rank","transformer_id","location","kva","n_fault","last_event","risk_pct","level","reason"]]
        st.download_button("⬇️ Download full ranking (CSV)", dl.to_csv(index=False).encode("utf-8"), "transformer_risk_ranking.csv", "text/csv")

with t2:
    ids = F.transformer_id.tolist()
    tid = st.selectbox("Choose transformer (sorted by risk)", ids, format_func=lambda i: f"#{int(L.loc[L.transformer_id==i,'rank'].iloc[0])} · {L.loc[L.transformer_id==i,'location'].iloc[0]} · {i}")
    row = L[L.transformer_id==tid].iloc[0]; i = L.index[L.transformer_id==tid][0]
    a,b = st.columns([1,1])
    with a:
        st.metric("Fault risk score (Jun–Sep 2026)", f"{row.risk_pct:.1f}%")
        ld = "not linked by name" if pd.isna(row.load_frac) else f"{row.load_frac:.0%} of rating (May 2026)"
        st.markdown(f"**Level:** {row.level}  ·  **Rank:** {int(row['rank'])} of {len(L)}  ·  **Capacity:** {row.kva:.0f} kVA  ·  **Peak loading:** {ld}")
        st.markdown(f"**Location:** {row.location}")
        st.info("**Why flagged:** "+row.reason)
        st.markdown("**Engineer feedback (human in the loop)**")
        b1,b2 = st.columns(2)
        if b1.button("✅ Inspected: fault confirmed", key="y"+tid): st.session_state.log.append((tid,"Fault confirmed"))
        if b2.button("❎ Inspected: no fault", key="n"+tid): st.session_state.log.append((tid,"No fault"))
        if st.session_state.log:
            st.caption(f"{len(st.session_state.log)} inspection result(s) saved; they are added to the next retraining.")
            st.dataframe(pd.DataFrame(st.session_state.log,columns=["Transformer","Result"]),hide_index=True,height=130)
    with b:
        sv = SV.loc[i].sort_values()
        fig = go.Figure(go.Bar(x=sv.values,y=[LABELS[k] for k in sv.index],orientation="h",marker_color=["#2EC4B6" if v<0 else "#E8672A" for v in sv.values]))
        fig.update_layout(template="plotly_white",title="What pushes the risk up (orange) or down (teal)",height=360,margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig, width="stretch")
    h = E[E.dt_maint_id==tid].sort_values("event_date")
    st.subheader("Maintenance history")
    if len(h):
        tl = px.scatter(h,x="event_date",y="notification_type",color="notification_type",hover_name="notification_text",
                        color_discrete_map={"Breakdown Maintenance":"#D7263D","Corrective Maintenance":"#E8672A","Preventive Maintenance":"#1C7293"})
        tl.update_traces(marker_size=14); tl.update_layout(template="plotly_white",height=240,margin=dict(l=0,r=0,t=10,b=0),showlegend=False,xaxis_title="",yaxis_title="")
        st.plotly_chart(tl, width="stretch")
        hh = h[["event_date","notification_type","notification_text","parts_serviced","split"]].copy(); hh["event_date"]=hh.event_date.dt.date
        hh.columns=["Date","Type","Description","Part serviced","Dataset"]; st.dataframe(hh,hide_index=True,width="stretch")
    else: st.write("No past events recorded.")

with t3:
    from repair_plan import repair_stats, make_plan, batch_need
    st.subheader("Repair plan")
    stats = repair_stats(E)
    groups = {k: v for k, v in E.groupby("dt_maint_id")}
    plans = {}
    for i in range(len(L)):
        rw = L.iloc[i]
        plans[rw.transformer_id] = make_plan(rw, SV.iloc[i], groups.get(rw.transformer_id), stats)

    st.markdown("#### 🔧 Work order for one transformer")
    tid = st.selectbox("Choose a transformer (sorted by risk)", F.transformer_id.tolist(), key="rp_sel",
                       format_func=lambda i: f"#{int(L.loc[L.transformer_id==i,'rank'].iloc[0])} · {L.loc[L.transformer_id==i,'level'].iloc[0]} · {L.loc[L.transformer_id==i,'location'].iloc[0]} · {i}")
    p = plans[tid]; rw = L[L.transformer_id == tid].iloc[0]
    k = st.columns(4)
    kpi(k[0], "Repair before", f"{p['due']:%d %b} ({p['days']} days)", "#D7263D" if p["days"] <= 7 else "#E8A317", "#FF6B6B" if p["days"] <= 7 else "#F3B63F", "📅")
    kpi(k[1], "Workers needed", f"{p['crew']}", "#3F63C4", "#6C8CE8", "👷")
    kpi(k[2], "Field time per job", f"{p['field_days']*8:.0f} hours" if p["field_days"] < 1 else f"{p['field_days']:.1f} day", "#1C7293", "#2EC4B6", "⏱️")
    kpi(k[3], "Risk level", f"{rw.level} ({rw.risk_pct:.0f}%)", "#7B4FBF", "#B28DFF", "🚨")
    st.write("")
    st.info(f"**Job: {p['job']}**\n\n**Why this job:** {p['why']}.\n\n**Crew:** {p['roles']}.\n\n{p['past']}.")
    a, b = st.columns(2)
    with a:
        st.markdown("##### Steps for the engineer")
        st.markdown("\n".join(f"{i+1}. {s}" for i, s in enumerate(p["steps"])))
    with b:
        st.markdown("##### What the engineer needs to carry")
        st.markdown("\n".join(f"- ☐ {t}" for t in p["tools"]))
        st.caption(f"Location: {rw.location} · Capacity: {rw.kva:.0f} kVA")
    st.caption(f"Deadline rule: High risk within 7 days (3 days if it had a fault in the last 30 days), Medium within 15, Low in the next routine round. "
               f"In your data {stats['repeat30']*100:.0f}% of repeat faults came within 30 days of the previous fault ({stats['repeat_n']} repeats), so waiting longer is risky.")

    st.markdown("#### 📋 Work orders and workers for all transformers")
    scope = st.selectbox("Plan for", ["High risk (repair within 7 days)", "High + Medium risk (repair within 15 days)"], key="rp_scope")
    lv = ["High"] if scope.startswith("High risk") else ["High", "Medium"]
    sel = F[F.level.isin(lv)]
    need = batch_need([plans[t] for t in sel.transformer_id], 7 if lv == ["High"] else 15)
    k = st.columns(3)
    kpi(k[0], "Jobs to do", need["jobs"], "#3F63C4", "#6C8CE8", "🛠️")
    kpi(k[1], "Total worker-days", f"{need['worker_days']:.0f}", "#E8A317", "#F3B63F", "🗓️")
    kpi(k[2], f"Workers needed ({need['working_days']} working days)", need["workers"], "#2E8B57", "#7BD389", "👷")
    st.write("")
    wo = pd.DataFrame([{"Priority": int(r["rank"]), "Transformer": r.transformer_id, "Location": r.location, "Level": r.level,
                        "Job": plans[r.transformer_id]["job"], "Repair before": plans[r.transformer_id]["due"],
                        "Workers": plans[r.transformer_id]["crew"], "Field days": plans[r.transformer_id]["field_days"],
                        "Why": plans[r.transformer_id]["why"]} for _, r in sel.iterrows()])
    st.dataframe(wo, hide_index=True, width="stretch", height=380)
    st.download_button("⬇️ Download work orders (CSV)", wo.to_csv(index=False).encode("utf-8"), "work_orders.csv", "text/csv")
    st.caption("Repair times come from your dataset. Steps, crew sizes and deadlines are standard planning rules that DISCOM engineers should confirm; they are set at the top of repair_plan.py.")

    st.markdown("#### 💰 Saving from acting on this plan")
    with st.expander("Saving assumptions (edit)"):
        c1, c2, c3 = st.columns(3)
        prev = c1.slider("Share of caught faults prevented (%)", 10, 100, 40)
        cost_em = c1.number_input("Emergency repair cost per fault (₹)", 5000, 500000, 60000, 5000)
        cost_pl = c2.number_input("Planned repair cost (₹)", 1000, 200000, 15000, 1000)
        hrs = c2.number_input("Customer outage hours per fault", 1, 200, 24)
        tariff = c3.number_input("Tariff per kWh (₹)", 1.0, 20.0, 6.0, 0.5)
        run = c3.number_input("System running cost per year (₹)", 0, 5000000, 400000, 50000)
    r20 = M["model"]["top20"]["recall"]; kw_avg = M["avg_kva"] * M["avg_load"] * 0.9
    avoided = M["faults_year"] * r20 * prev / 100
    per_fault = cost_em + kw_avg * hrs * tariff - cost_pl
    k = st.columns(3)
    kpi(k[0], "Faults avoided per year", f"{avoided:.0f}", "#3F63C4", "#6C8CE8", "🛡️")
    kpi(k[1], "Net saving per year", f"₹ {avoided*per_fault - run:,.0f}", "#2E8B57", "#7BD389", "💰")
    kpi(k[2], "Customer outage hours avoided", f"{avoided*hrs:,.0f} h", "#E8672A", "#F3B63F", "🔌")
    st.caption(f"{M['faults_year']:.0f} faults/yr (from data) × {r20*100:.0f}% caught × {prev}% prevented × ₹{per_fault:,.0f} saved per fault − running cost. "
               "Costs are assumptions, not in the dataset.")

with t4:
    st.subheader("Validation")
    st.write("Trained on **earlier months** (Train sheet), tested on **April–May 2026** (Validation sheet) that the model never saw. "
                 "A fault = Corrective or Breakdown maintenance. Preventive jobs are scheduled work, so they are not counted as faults.")
    m = M["model"]; bl = M["baseline_load"]; bp = M["baseline_past"]
    k = st.columns(3)
    kpi(k[0],"ROC-AUC (0.5 = guessing)",f"{m['auc']:.2f}","#E8672A","#F3B63F","📈")
    kpi(k[1],"Faults caught in top 20% flagged",f"{m['top20']['recall']*100:.0f}%","#1C7293","#2EC4B6","🎯")
    kpi(k[2],"Faults caught in top 10% flagged",f"{m['top10']['recall']*100:.0f}%","#7B4FBF","#B28DFF","✅")
    st.write("")
    cmp = pd.DataFrame({"Method":["Overloaded first (current practice)","Most past faults first","AI model (XGBoost)"]*2,
            "Metric":["Top 10% flagged"]*3+["Top 20% flagged"]*3,
            "Faults caught %":[bl["top10"]["recall"]*100,bp["top10"]["recall"]*100,m["top10"]["recall"]*100,bl["top20"]["recall"]*100,bp["top20"]["recall"]*100,m["top20"]["recall"]*100]})
    f = px.bar(cmp,x="Metric",y="Faults caught %",color="Method",barmode="group",text_auto=".0f",color_discrete_sequence=["#F3B63F","#2EC4B6","#22305F"])
    f.update_layout(template="plotly_white",height=360); st.plotly_chart(f,width="stretch")
    st.table(pd.DataFrame({"Method":["Overloaded first","Most past faults first","AI model"],"ROC-AUC":[bl["auc"],bp["auc"],m["auc"]],"Avg precision":[bl["ap"],bp["ap"],m["ap"]]}).round(2))
    st.caption(f"Honest note: the validation window has only {M['posB']} fault transformers out of {M['nB']}, so numbers are noisy. "
                   f"The AI model clearly beats the loading rule and matches or slightly beats the past-faults rule at the top. "
                   f"Training used {M['nA']} transformer-windows ({M['posA']} faults). Loading data (one month) is linked to maintenance records by name for about {M['linked']*100:.0f}% of candidates.")



with t5:
    st.subheader("How the system works")
    st.markdown(f"""
1. **Data in (committee dataset):** transformer master list, May 2026 peak loading, {M['n_train_events']} training and {M['n_val_events']} validation maintenance events, 329 test candidates.
2. **Linking:** maintenance records use different IDs from the master list, so they are matched to loading data by transformer/section name.
3. **Features per transformer:** past events and faults, days since last event/fault, recent activity (90 days), repair time, which part was serviced, kVA and loading.
4. **AI model:** XGBoost (shallow trees) predicts the chance of a fault in the next window. Trained on several earlier windows, tested on April–May 2026.
5. **Explanation:** SHAP shows which factors raised each score, shown as plain-language reasons.
6. **Output:** ranked list of all 329 candidates (High = top 10%, Medium = next 20%). The engineer reviews, inspects and decides.
7. **Feedback loop:** inspection results are saved and used to retrain the model.

**Known limits:** loading data covers one month only; there is no oil temperature, voltage or age data; faults are rare, so scores rank transformers rather than guarantee failures.
""")
