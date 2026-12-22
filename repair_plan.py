"""Rule-based repair plan for a flagged transformer: job, steps, tools, crew, time, deadline.
Repair times come from the committee dataset. Steps, crew sizes and deadlines are standard planning rules
(edit them below) and should be checked by DISCOM engineers."""
import math
import numpy as np, pandas as pd
from datetime import date, timedelta

OTHER_PARTS = {"TRANSFORMER OIL", "BREATHER", "SILICA GEL", "BUCHHOLTZ RELAY", "CONSERVATOR"}
DEADLINE_DAYS = {"High": 7, "Medium": 15, "Low": 30}     # repair before this many days
URGENT_DAYS = 3                                          # High risk + a fault in the last 30 days

JOBS = {
 "body": dict(title="Full transformer health check and repair", field_days=1.0, group="body",
   steps=["Take shutdown permit, isolate and earth the transformer, inform consumers.",
          "Visual check: oil leaks, cracked bushings, burnt smell, tank bulge, loose jumpers.",
          "Check oil level and colour; take an oil sample for the BDV (breakdown voltage) test.",
          "Insulation (megger) test: HV-LV, HV-earth, LV-earth. Check earthing resistance.",
          "Check HG/LT fuses, lugs and cable ends; replace burnt or loose parts.",
          "Top up or filter oil, change gaskets or bushings if leaking.",
          "If insulation or oil test fails: replace the transformer or send it to the workshop.",
          "Restore supply, record readings and the result in the app."],
   tools=["Insulation tester (megger)", "Oil BDV test kit", "Clamp meter", "Earth tester", "Thermal camera or IR gun",
          "Spare bushings, gaskets, HG/LT fuses, lugs", "Transformer oil", "PPE, earthing rods, shutdown permit"]),
 "oil": dict(title="Oil and breather service", field_days=0.5, group="oil",
   steps=["Take shutdown permit, isolate and earth the transformer.",
          "Check oil level; top up with tested transformer oil if low.",
          "Take an oil sample and run the BDV test.",
          "Replace silica gel if pink or white; clean the breather and refill the oil cup.",
          "Check gaskets, conservator and Buchholz relay for leaks or alarms.",
          "Restore supply and record the result in the app."],
   tools=["Oil BDV test kit", "Fresh blue silica gel", "Transformer oil can and funnel", "Spanner set", "PPE, shutdown permit"]),
 "load": dict(title="Load check and balancing", field_days=0.5, group="all",
   steps=["Measure current on all three phases at peak time with a clamp meter.",
          "Move single-phase connections to balance the phases.",
          "Check LT cable, fuses and joints for heating.",
          "If load stays above 80% of rating, raise a proposal to shift load or upgrade capacity.",
          "Record the readings in the app."],
   tools=["Clamp meter", "Spare LT fuses, lugs, jumpers", "Thermal camera or IR gun", "PPE"]),
 "check": dict(title="Routine inspection and tightening", field_days=0.25, group="all",
   steps=["Visual check of the tank, bushings, oil level and breather.",
          "Thermal scan of jumpers and LT terminals; tighten loose joints.",
          "Check earthing and fuse ratings.",
          "Record the result in the app."],
   tools=["Thermal camera or IR gun", "Spanner set", "Earth tester", "PPE"]),
}
EXTRA_LOAD = ["Also: measure phase currents with a clamp meter and balance the load (transformer is heavily loaded)."]

def repair_stats(E):
    """Repair duration (days) of past fault jobs, by job group, from the dataset."""
    f = E[(E.is_fault == 1) & E.repair_days.notna()].copy()
    ps = f.parts_serviced.fillna("").str.upper()
    f["grp"] = np.where(ps == "TRANSFORMER", "body", np.where(ps.isin(OTHER_PARTS), "oil", "other"))
    def s(d): return dict(n=len(d), median=float(d.repair_days.median()), mean=float(d.repair_days.mean()), p90=float(d.repair_days.quantile(.9)))
    out = {g: s(d) for g, d in f.groupby("grp")}; out["all"] = s(f)
    ff = E[E.is_fault == 1].sort_values(["dt_maint_id", "event_date"])
    gap = ff.groupby("dt_maint_id").event_date.diff().dt.days.dropna()
    out["repeat30"] = float((gap <= 30).mean()) if len(gap) else 0.0
    out["repeat_n"] = int(len(gap))
    return out

def _crew(kva, job):
    kva = 250 if pd.isna(kva) else kva
    base = 2 if kva <= 100 else 3 if kva <= 315 else 4
    n = base if job == "body" else 2
    roles = {2: "1 lineman + 1 helper", 3: "1 junior engineer + 1 lineman + 1 helper",
             4: "1 junior engineer + 2 linemen + 1 helper (with vehicle/crane)"}[n]
    return n, roles

def make_plan(row, sv_row, hist, stats):
    hist = hist if hist is not None else pd.DataFrame(columns=["is_fault", "parts_serviced"])
    fp = hist[hist.is_fault == 1].parts_serviced.fillna("").str.upper() if len(hist) else pd.Series([], dtype=str)
    n_body = int((fp == "TRANSFORMER").sum()); n_oil = int(fp.isin(OTHER_PARTS).sum())
    repeat = row.n_fault >= 2 or row.n_fault_90d >= 1
    over = (pd.notna(row.load_frac) and row.load_frac >= 0.8) or (pd.notna(row.overloaded_share) and row.overloaded_share >= 0.5)
    why = []
    if n_body >= 1 or repeat:
        job = "body"
        if repeat: why.append(f"Repeat faults: {int(row.n_fault)} on record, {int(row.n_fault_90d)} in the last 90 days")
        if n_body >= 1: why.append(f"{n_body} past repair(s) involved the transformer body")
    elif n_oil >= 1:
        job = "oil"; why.append(f"Past fault(s) involved oil, breather or silica gel ({n_oil})")
    elif over:
        job = "load"
    else:
        job = "check"; why.append("No strong fault history; risk comes from the model score")
    if over:
        lf = f"{row.load_frac:.0%} of rating" if pd.notna(row.load_frac) else "overloaded readings"
        why.append(f"Heavily loaded ({lf})")
    J = JOBS[job]
    days = DEADLINE_DAYS[row.level]
    if row.level == "High" and (row.n_fault_90d >= 1 or row.days_since_last_fault <= 30): days = URGENT_DAYS
    crew, roles = _crew(row.kva, job)
    steps = list(J["steps"]) + (EXTRA_LOAD if over and job not in ("load",) else [])
    tools = list(J["tools"]) + (["Vehicle with crane or lifting gear (above 250 kVA)"] if job == "body" and pd.notna(row.kva) and row.kva > 250 else [])
    g = stats.get(J["group"]) or stats.get("all")
    past = (f"Past similar repairs: typical {'same day' if g['median'] < 1 else str(round(g['median']))+' days'}, "
            f"average {g['mean']:.1f} days, 90% done within {g['p90']:.0f} days ({g['n']} jobs)") if g else "No past data for this job type"
    field = J["field_days"] + (0.5 if over and job not in ("load",) else 0)
    return dict(job=J["title"], why="; ".join(why), steps=steps, tools=tools, crew=crew, roles=roles, field_days=field,
                days=days, due=date.today() + timedelta(days=days), past=past)

def batch_need(plans, levels_days):
    """Workers needed to finish the given plans inside the deadline (6 working days per week)."""
    wd = sum(p["crew"] * p["field_days"] for p in plans)
    working = max(1, round(levels_days * 6 / 7))
    return dict(jobs=len(plans), worker_days=wd, workers=math.ceil(wd / working), working_days=working)