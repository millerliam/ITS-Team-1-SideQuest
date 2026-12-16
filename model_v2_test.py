#!/usr/bin/env python3
"""
model_v2_test.py - does adding service-level signals to incident history improve prediction?

  python3 model_v2_test.py analysis/ap_hour_table.csv mist/inventory/aps_2026-11-18.csv

Features tested:
  history:  hours since last incident, incidents in past 24h
  combo:    24h average roaming, time to connect, capacity (hours with 3+ clients)
            + coverage-below-70%-with-3+-clients flag
Hourly model (incident in next 24h, train earlier / test later) and AP-level model
(any incident in second half of the period, 5-fold cross-validation).
The "RECHECK" section is the one to trust: it drops the missing-data flag and
scores "new problems" as APs with no incident in the past 48 hours.
Needs feature_analysis.py in the same folder and scikit-learn.
"""
import pandas as pd, numpy as np, feature_analysis as fa
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import warnings, sys; warnings.filterwarnings("ignore")
if len(sys.argv) < 3:
    sys.exit("usage: python3 model_v2_test.py analysis/ap_hour_table.csv mist/inventory/aps_<date>.csv")
df=fa.build(sys.argv[1], sys.argv[2]).sort_values(["ap_mac","hour"])
busy=df.est_clients.fillna(0)>=3
for m in ["roaming","time-to-connect","capacity"]:
    tmp=pd.DataFrame({"ap":df.ap_mac.values,"hour":df.hour.values,"v":df[m].where(busy).values}).set_index("hour")
    mean=tmp.groupby("ap").v.rolling("24h",min_periods=1).mean().values; cnt=tmp.groupby("ap").v.rolling("24h").count().values
    df[m+"_24h"]=np.where(cnt>=4,mean,np.nan)
df["cov_flag"]=((df.coverage<0.7)&busy).astype(int)
df["sle_missing"]=df["roaming_24h"].isna().astype(int)
SLE=["roaming_24h","time-to-connect_24h","capacity_24h","cov_flag","sle_missing"]
HIST=["hours_since_last_incident","inc_past_24h"]
d=df[df.label.notna()&(df.hour>=df.hour.min()+pd.Timedelta(hours=48))].copy()
hrs=np.sort(d.hour.unique()); split=hrs[int(len(hrs)*.55)]
tr=d[d.hour<split-pd.Timedelta(hours=24)]; te=d[d.hour>=split]; y=te.label.values
rule=(te.inc_past_24h>=1).values; k=int(rule.sum()); silent=~rule
def fit(cols):
    med=tr[cols].median(); m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)).fit(tr[cols].fillna(med),tr.label)
    return m.predict_proba(te[cols].fillna(med))[:,1], m
def at(s,kk,mask=None):
    yy=y if mask is None else y[mask]; ss=s if mask is None else s[mask]
    top=np.argsort(-ss)[:kk]; tp=yy[top].sum(); return tp/kk, tp/yy.sum()
print(f"HOURLY  test {te.hour.min():%b %d}-{te.hour.max():%b %d}, {len(te):,} AP-hours, {y.mean():.2%} positive; rule flags {k}")
print(f"{'model':42}{'ROC':>6}{'PR':>7}{'prec@rule':>10}{'rec@rule':>9} | silent-zone ROC  top-500 hits (new problems)")
tp=(rule&(y==1)).sum(); print(f"{'Rule: incident in past 24h':42}{'':>6}{'':>7}{tp/k:>10.3f}{tp/(y==1).sum():>9.3f} |       —         0")
ysil=y[silent]; base=500*ysil.mean()
for name,cols in [("History only",HIST),("New combo: 3 SLE 24h avgs + coverage flag",SLE),("History + new combo",HIST+SLE)]:
    s,m=fit(cols); p,r=at(s,k); 
    sroc=roc_auc_score(ysil,s[silent]); top=np.argsort(-s[silent])[:500]; hits=ysil[top].sum()
    print(f"{name:42}{roc_auc_score(y,s):>6.3f}{average_precision_score(y,s):>7.3f}{p:>10.3f}{r:>9.3f} | {sroc:>8.3f}   {hits:>4.0f} (chance {base:.1f})")
    if name.startswith("History +"): print("   coefs:",dict(zip(cols,np.round(m[-1].coef_[0],2))))
print(f"silent zone = AP-hours with no incident in past 24h: {silent.mean():.0%} of rows, {ysil.sum()/(y==1).sum():.0%} of positives")
# AP-level
mid=df.hour.min()+(df.hour.max()-df.hour.min())/2; a,b=df[df.hour<mid],df[df.hour>=mid]
ab=a[a.est_clients.fillna(0)>=3]; g=a.groupby("ap_mac"); gb=ab.groupby("ap_mac")
days=(a.hour.max()-a.hour.min()).total_seconds()/86400
last=a[a.incident_count>0].groupby("ap_mac").hour.max()
X=pd.DataFrame({"incidents_per_day":g.incident_count.sum()/days,
 "hours_since_last_incident":((mid-last).dt.total_seconds()/3600).reindex(g.size().index).fillna(96).clip(upper=96),
 "roaming_avg":gb.roaming.mean(),"ttc_avg":gb["time-to-connect"].mean(),"capacity_avg":gb.capacity.mean(),
 "cov_flag_share":gb.coverage.apply(lambda s:(s<0.7).mean())}).reindex(g.size().index)
X["sle_missing"]=X.roaming_avg.isna().astype(int); X=X.fillna(X.median())
Y=b.groupby("ap_mac").incident_count.sum().reindex(X.index).fillna(0).gt(0).astype(int)
cv=StratifiedKFold(5,shuffle=True,random_state=0); ruleA=(X.incidents_per_day>0).values; clean=~ruleA
print(f"\nAP-LEVEL  {len(X)} APs, {Y.sum()} with incidents in 2nd half; {Y[clean].sum()} of them had a clean 1st half")
print(f"{'model':42}{'ROC':>6}{'PR':>7}  top25 top50 top100 | clean-AP ROC  clean top-50 hits")
for name,cols in [("History only",["incidents_per_day","hours_since_last_incident"]),("New combo (SLE averages + coverage flag)",["roaming_avg","ttc_avg","capacity_avg","cov_flag_share","sle_missing"]),("History + new combo",["incidents_per_day","hours_since_last_incident","roaming_avg","ttc_avg","capacity_avg","cov_flag_share","sle_missing"])]:
    p=cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),X[cols],Y,cv=cv,method="predict_proba")[:,1]
    hits=[Y.values[np.argsort(-p)[:kk]].sum() for kk in (25,50,100)]
    yc=Y.values[clean]; pc=p[clean]; ch=yc[np.argsort(-pc)[:50]].sum()
    print(f"{name:42}{roc_auc_score(Y,p):>6.3f}{average_precision_score(Y,p):>7.3f}  {hits[0]:>5}{hits[1]:>6}{hits[2]:>7} | {roc_auc_score(yc,pc):>9.3f}   {ch:>4} (chance {50*yc.mean():.1f})")

print("\n--- RECHECK ---")
new=(te.hours_since_last_incident>=48).values
yn=y[new]; print(f"truly-new zone (no incident in past 48h): {new.mean():.0%} of rows, {yn.sum()/(y==1).sum():.0%} of positives, rate {yn.mean():.3%}")
SLE2=["roaming_24h","time-to-connect_24h","capacity_24h","cov_flag"]
for name,cols in [("History only",HIST),("Combo with missing-flag",SLE),("Combo WITHOUT missing-flag",SLE2),("History + combo w/o missing-flag",HIST+SLE2)]:
    s,m=fit(cols); p,r=at(s,k)
    top=np.argsort(-s[new])[:500]; hits=yn[top].sum()
    print(f"{name:36} ROC {roc_auc_score(y,s):.3f} PR {average_precision_score(y,s):.3f} prec@rule {p:.3f} rec {r:.3f} | new-zone ROC {roc_auc_score(yn,s[new]):.3f} top500 hits {hits:.0f} (chance {500*yn.mean():.1f})")
# AP-level without missing
for name,cols in [("AP combo w/o missing",["roaming_avg","ttc_avg","capacity_avg","cov_flag_share"]),("AP history + combo w/o missing",["incidents_per_day","hours_since_last_incident","roaming_avg","ttc_avg","capacity_avg","cov_flag_share"])]:
    p=cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),X[cols],Y,cv=cv,method="predict_proba")[:,1]
    hits=[Y.values[np.argsort(-p)[:kk]].sum() for kk in (25,50,100)]
    yc=Y.values[clean]; pc=p[clean]; ch=yc[np.argsort(-pc)[:50]].sum()
    print(f"{name:36} ROC {roc_auc_score(Y,p):.3f} PR {average_precision_score(Y,p):.3f} top25/50/100 {hits} | clean ROC {roc_auc_score(yc,pc):.3f} clean top50 {ch} (chance {50*yc.mean():.1f})")
print("missing-SLE APs: share with 2nd-half incidents", round(Y[X.sle_missing==1].mean(),3), "vs", round(Y[X.sle_missing==0].mean(),3), "n", int(X.sle_missing.sum()))
