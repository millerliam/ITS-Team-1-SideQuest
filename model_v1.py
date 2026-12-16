#!/usr/bin/env python3
"""
model_v1.py - first AP risk model: which APs will have incidents in the coming days?

  python3 model_v1.py --table analysis/ap_hour_table.csv --inventory mist/inventory/aps_2026-11-18.csv

Three features per AP, all from the earlier part of the data:
  incidents per day, hours since last incident, average time to connect.
Logistic regression (simple and explainable).

1. TEST: features from the first half of the period, label = any incident in the second half.
   Scored with 5-fold cross-validation and compared with the rule "had an incident before".
2. RANK: refit on the whole period and rank every AP by risk for the next period.

Writes analysis/model_v1/ap_risk_ranking.csv and test_results.csv.
Needs feature_analysis.py in the same folder and scikit-learn.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import feature_analysis as fa

DATA = Path(os.environ.get("DATA_DIR", "."))
FEATURES = ["incidents_per_day", "hours_since_last_incident", "avg_time_to_connect"]
CAP = 96  # hours; "no incident seen" is capped here so it means the same for every AP


def ap_features(t, end):
    g = t.groupby("ap_mac")
    last = t[t.incident_count > 0].groupby("ap_mac").hour.max()
    since = ((end - last).dt.total_seconds() / 3600).reindex(g.size().index)
    days = max((t.hour.max() - t.hour.min()).total_seconds() / 86400, 1)
    return pd.DataFrame({"incidents_per_day": g.incident_count.sum() / days,
                         "hours_since_last_incident": since.fillna(CAP).clip(upper=CAP),
                         "avg_time_to_connect": g["time-to-connect"].mean()})


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--table", default=str(DATA / "analysis" / "ap_hour_table.csv"))
    pa.add_argument("--inventory", required=True)
    args = pa.parse_args()
    out = DATA / "analysis" / "model_v1"
    out.mkdir(parents=True, exist_ok=True)

    t = fa.build(args.table, args.inventory)
    names = t.groupby("ap_mac").agg(site=("site", "first"), ap_name=("ap_name", "last"))
    inv = pd.read_csv(args.inventory)
    inv["ap_mac"] = inv["ap_mac"].map(fa.norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")

    # 1. test
    mid = t.hour.min() + (t.hour.max() - t.hour.min()) / 2
    a, b = t[t.hour < mid], t[t.hour >= mid]
    X = ap_features(a, mid)
    X = X.fillna(X.median())
    y = b.groupby("ap_mac").incident_count.sum().reindex(X.index).fillna(0).gt(0).astype(int)
    p = cross_val_predict(model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    rule = (X.incidents_per_day > 0).values
    print(f"TEST: features {a.hour.min():%b %d} to {a.hour.max():%b %d}, "
          f"label = any incident {b.hour.min():%b %d} to {b.hour.max():%b %d}")
    print(f"  {len(X):,} APs; {y.sum()} ({y.mean():.1%}) had incidents in the test period")
    print(f"  ROC AUC {roc_auc_score(y, p):.3f}   PR AUC {average_precision_score(y, p):.3f} "
          f"(random guess {y.mean():.3f})\n")
    rows = []
    for k in [10, 25, 50, 100, int(rule.sum())]:
        top = np.argsort(-p)[:k]
        hit = int(y.values[top].sum())
        rows.append((f"Model: top {k} APs", k, hit, hit / k, hit / y.sum()))
    hit = int((rule & (y.values == 1)).sum())
    rows.append(("Rule: had an incident before", int(rule.sum()), hit, hit / rule.sum(), hit / y.sum()))
    R = pd.DataFrame(rows, columns=["list", "aps_flagged", "had_incident", "precision", "share_of_incidents_caught"])
    print(R.to_string(index=False, float_format="%.2f"))
    R.to_csv(out / "test_results.csv", index=False)
    clean = ~rule
    if y.values[clean].sum() and (y.values[clean] == 0).any():
        print(f"\n  APs with no earlier incidents: model ROC AUC {roc_auc_score(y.values[clean], p[clean]):.3f} "
              f"({y.values[clean].sum()} of {clean.sum()} had a first incident)")

    # 2. rank every AP for the next period, trained on the full period
    fit = model().fit(X, y)
    coef = dict(zip(FEATURES, fit[-1].coef_[0].round(3)))
    print(f"\n  Coefficients (standardized; bigger = more influence): {coef}")
    Xall = ap_features(t, t.hour.max())
    Xall = Xall.fillna(Xall.median())
    rank = names.join(Xall).assign(risk=fit.predict_proba(Xall)[:, 1])
    rank["switch"] = rank.index.map(inv["switch_name"])
    rank["switch_port"] = rank.index.map(inv["switch_port"])
    rank = rank.sort_values("risk", ascending=False)
    rank.insert(0, "rank", range(1, len(rank) + 1))
    rank.to_csv(out / "ap_risk_ranking.csv")
    print("\nRANKING FOR THE NEXT PERIOD (top 15):")
    show = rank.head(15)[["rank", "site", "ap_name", "risk", "incidents_per_day", "hours_since_last_incident",
                          "avg_time_to_connect", "switch"]]
    print(show.to_string(index=False, float_format="%.3f"))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
