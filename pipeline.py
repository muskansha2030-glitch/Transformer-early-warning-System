"""Real-data pipeline: committee dataset -> features -> XGBoost -> ranked risk list + explanations."""
import re, numpy as np, pandas as pd, shap
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path(__file__).parent/"data"/"Problem4_Complete_Dataset.xlsx"
FAULT = ["Corrective Maintenance","Breakdown Maintenance"]
FEATURES = ["n_events","n_fault","n_breakdown","n_preventive","days_since_last_event","days_since_last_fault",
            "n_events_90d","n_fault_90d","avg_repair_days","n_part_transformer","n_part_other","kva","load_frac","overloaded_share"]
LABELS = {"n_events":"Past maintenance events","n_fault":"Past fault events","n_breakdown":"Past breakdowns","n_preventive":"Past preventive jobs",
 "days_since_last_event":"Days since last event","days_since_last_fault":"Days since last fault","n_events_90d":"Events in last 90 days",
 "n_fault_90d":"Faults in last 90 days","avg_repair_days":"Avg repair time (days)","n_part_transformer":"Transformer-body repairs",
 "n_part_other":"Oil/breather/silica/relay jobs","kva":"Capacity (kVA)","load_frac":"Peak loading (May 2026)","overloaded_share":"Share of overloaded readings"}

norm = lambda s: re.sub(r"[^A-Z0-9]","",str(s).upper())
section = lambda s: str(s).split(" SEC ",1)[1] if " SEC " in str(s) else str(s)
area = lambda s: str(s).split(" SEC ",1)[0] if " SEC " in str(s) else str(s)
def kva_of(t):
    m = re.search(r"(\d{2,4})\s*KVA", str(t).upper()); return float(m.group(1)) if m else np.nan
mode = lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan

def load_data():
    x = pd.read_excel(DATA, sheet_name=None)
    M,P,T,V,C = x["DT_Master"],x["Peak_Loading"],x["Train_Maintenance"],x["Validation"],x["Test_Candidates"]
    T["split"]="train"; V["split"]="validation"
    E = pd.concat([T,V],ignore_index=True)
    E = E[E.dt_maint_id.notna()].copy()
    E["event_date"]=E.malfunct_start
    E["is_fault"]=E.notification_type.isin(FAULT).astype(int)
    E["is_breakdown"]=(E.notification_type=="Breakdown Maintenance").astype(int)
    E["is_prev"]=(E.notification_type=="Preventive Maintenance").astype(int)
    E["repair_days"]=(E.malfunct_end-E.malfunct_start).dt.days.clip(lower=0)
    ps=E.parts_serviced.fillna("").str.upper()
    E["p_tr"]=(ps=="TRANSFORMER").astype(int); E["p_oth"]=ps.isin(["TRANSFORMER OIL","BREATHER","SILICA GEL","BUCHHOLTZ RELAY","CONSERVATOR"]).astype(int)
    # id-level info and name-link to loading sheet
    info = E.groupby("dt_maint_id").agg(location=("functional_location_text",mode), kva_text=("equipment_text",lambda s: pd.Series([kva_of(v) for v in s]).median()))
    info["sec"]=info.location.map(lambda s: norm(section(s))); info["area"]=info.location.map(area)
    info["section"]=info.location.map(section)
    P["k"]=P.dt_name.map(norm)
    ld=P.groupby("k").agg(load_frac=("loading_fraction","mean"),overloaded_share=("persistent_loading_band",lambda x:(x=="Overloaded").mean()))
    M["k"]=M.dt_name.map(norm); mk=M.groupby("k").agg(feeder=("feeder_name","first"),rating=("rating_kva","first"))
    info=info.join(ld,on="sec").join(mk,on="sec")
    info["kva"]=info.kva_text.fillna(info.rating)
    info["linked"]=info.load_frac.notna()
    return dict(M=M,P=P,E=E,C=C,info=info)

def feats(D, ids, cutoff):
    E=D["E"]; cutoff=pd.Timestamp(cutoff); h=E[E.event_date<cutoff]
    g=h.groupby("dt_maint_id")
    f=pd.DataFrame(index=g.size().index)
    f["n_events"]=g.size(); f["n_fault"]=g.is_fault.sum(); f["n_breakdown"]=g.is_breakdown.sum(); f["n_preventive"]=g.is_prev.sum()
    f["days_since_last_event"]=(cutoff-g.event_date.max()).dt.days
    f["days_since_last_fault"]=(cutoff-h[h.is_fault==1].groupby("dt_maint_id").event_date.max()).dt.days
    r=h[h.event_date>=cutoff-pd.Timedelta(days=90)].groupby("dt_maint_id")
    f["n_events_90d"]=r.size(); f["n_fault_90d"]=r.is_fault.sum()
    f["avg_repair_days"]=g.repair_days.mean(); f["n_part_transformer"]=g.p_tr.sum(); f["n_part_other"]=g.p_oth.sum()
    f=f.reindex(ids); f[["n_events","n_fault","n_breakdown","n_preventive","n_events_90d","n_fault_90d","n_part_transformer","n_part_other"]]=f[["n_events","n_fault","n_breakdown","n_preventive","n_events_90d","n_fault_90d","n_part_transformer","n_part_other"]].fillna(0)
    f["days_since_last_fault"]=f.days_since_last_fault.fillna(400)
    f=f.join(D["info"][["kva","load_frac","overloaded_share"]])
    return f

def labels(D, ids, start, end):
    E=D["E"]; w=E[(E.event_date>=pd.Timestamp(start))&(E.event_date<pd.Timestamp(end))&(E.is_fault==1)]
    return pd.Series(ids,index=ids).isin(w.dt_maint_id).astype(int)

def topk(y, s, k):
    d=pd.DataFrame({"y":y.values,"s":np.asarray(s)}).sort_values("s",ascending=False); n=max(1,int(round(len(d)*k)))
    return dict(recall=d.head(n).y.sum()/max(1,d.y.sum()), precision=d.head(n).y.mean())
def evaluate(y,s):
    return dict(auc=roc_auc_score(y,s), ap=average_precision_score(y,s), top10=topk(y,s,.10), top20=topk(y,s,.20))

def mk_model(pos,neg):
    return XGBClassifier(n_estimators=200,max_depth=2,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,min_child_weight=3,
                         scale_pos_weight=neg/max(1,pos),eval_metric="logloss",random_state=3)

TRAIN_FOLDS=[("2025-12-01","2025-12-01","2026-02-01"),("2026-01-01","2026-01-01","2026-03-01"),("2026-02-01","2026-02-01","2026-04-01")]

def run_all():
    D=load_data(); E=D["E"]; info=D["info"]
    def fold(cut,s,e):
        ids=E[E.event_date<pd.Timestamp(cut)].dt_maint_id.unique()
        return feats(D,ids,cut),labels(D,ids,s,e)
    parts=[fold(*f) for f in TRAIN_FOLDS]
    XA=pd.concat([p[0] for p in parts]); yA=pd.concat([p[1] for p in parts])      # train: history to Dec-Feb, labels from Train sheet
    XB,yB=fold("2026-04-01","2026-04-01","2026-06-01")                            # validation: history to Mar, labels Apr-May (Validation sheet)
    m=mk_model(yA.sum(),(yA==0).sum()).fit(XA[FEATURES],yA)
    sB=m.predict_proba(XB[FEATURES])[:,1]
    base_load=XB.load_frac.fillna(XB.load_frac.median()).values
    base_past=(XB.n_fault+0.1*XB.n_events).values
    metrics=dict(model=evaluate(yB,sB),baseline_load=evaluate(yB,base_load),baseline_past=evaluate(yB,base_past),
                 nA=len(yA),posA=int(yA.sum()),nB=len(yB),posB=int(yB.sum()),
                 n_train_events=int((E.split=="train").sum()),n_val_events=int((E.split=="validation").sum()),
                 linked=float(info.loc[D["C"].dt_maint_id,"linked"].mean()))
    Ec=E[E.dt_maint_id.isin(D["C"].dt_maint_id)]; fe=Ec[Ec.is_fault==1]; ci=info.loc[D["C"].dt_maint_id]
    metrics.update(faults_year=len(fe)*12/7, mttr_mean=float(fe.repair_days.mean()), mttr_median=float(fe.repair_days.median()),
                   mttr_p90=float(fe.repair_days.quantile(.9)), mttr_n=int(fe.repair_days.notna().sum()),
                   avg_kva=float(ci.kva.mean()), avg_load=float(ci.load_frac.mean()))
    # final model: train on both folds, score the 329 candidates with history to 31 May 2026
    X=pd.concat([XA,XB]); y=pd.concat([yA,yB])
    final=mk_model(y.sum(),(y==0).sum()).fit(X[FEATURES],y)
    cand=D["C"].dt_maint_id.tolist(); XC=feats(D,cand,"2026-06-01")
    risk=final.predict_proba(XC)[:,1]
    sv=pd.DataFrame(shap.TreeExplainer(final).shap_values(XC[FEATURES]),columns=FEATURES,index=XC.index)
    out=XC.join(info[["location","area","section","feeder","linked"]]); out["risk"]=risk; out["transformer_id"]=out.index
    out=out.sort_values("risk",ascending=False); sv=sv.loc[out.index]; out=out.reset_index(drop=True); sv=sv.reset_index(drop=True)
    n=len(out); out["rank"]=np.arange(1,n+1)
    out["level"]=np.where(out["rank"]<=round(n*.10),"High",np.where(out["rank"]<=round(n*.30),"Medium","Low"))
    out["risk_pct"]=(out.risk*100).round(1)
    return dict(D=D,cand=out,sv=sv,metrics=metrics,model=final)

def reasons(row, sv_row, top=3):
    t={"n_events":"{v:.0f} past maintenance events","n_fault":"{v:.0f} past fault events","n_breakdown":"{v:.0f} past breakdown(s)","n_preventive":"{v:.0f} past preventive jobs",
       "days_since_last_event":"Last event {v:.0f} days ago","days_since_last_fault":"Last fault {v:.0f} days ago","n_events_90d":"{v:.0f} events in last 90 days",
       "n_fault_90d":"{v:.0f} fault(s) in last 90 days","avg_repair_days":"Slow repairs (avg {v:.0f} days)","n_part_transformer":"{v:.0f} transformer-body repair(s)",
       "n_part_other":"{v:.0f} oil/breather/relay job(s)","kva":"Capacity {v:.0f} kVA","load_frac":"Peak loading {v:.0%} of rating","overloaded_share":"Overloaded in loading data"}
    out=[t[f].format(v=row[f]) for f,s in sv_row.sort_values(ascending=False).items() if s>0.02 and pd.notna(row[f])][:top]
    return "; ".join(out) if out else "No strong risk drivers"
