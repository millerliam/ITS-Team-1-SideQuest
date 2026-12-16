#!/usr/bin/env python3
"""
deeper_analysis.py - questions that decide what kind of model and features make sense.

  python3 deeper_analysis.py --table analysis/ap_hour_table.csv --inventory mist/inventory/aps_2026-11-18.csv

Needs feature_analysis.py in the same folder and scikit-learn.

Q1  Is the signal just a few bad switches?        (feature scores with top switches removed)
Q2  Is risk about WHICH AP, or WHAT'S HAPPENING NOW? (static AP history vs recent-hours features)
Q3  Do service levels drop BEFORE an incident on the same AP? (within-AP comparison)
Q4  Do APs fall into natural behavior groups?       (k-means clustering of AP profiles)

Writes analysis/deeper/ap_clusters.csv and cluster_profiles.csv.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import feature_analysis as fa

DATA = Path(os.environ.get("DATA_DIR", "."))


def auc(y, x):
    m = x.notna()
    a = roc_auc_score(y[m], x[m])
    return max(a, 1 - a)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--table", default=str(DATA / "analysis" / "ap_hour_table.csv"))
    pa.add_argument("--inventory", required=True)
    pa.add_argument("--top-switches", type=int, default=5)
    args = pa.parse_args()
    out = DATA / "analysis" / "deeper"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    df = fa.build(args.table, args.inventory)
    inv = pd.read_csv(args.inventory)
    inv["ap_mac"] = inv["ap_mac"].map(fa.norm_mac)
    df["switch"] = df.ap_mac.map(inv.drop_duplicates("ap_mac").set_index("ap_mac").switch_name)
    d = df[df.label.notna() & (df.hour >= df.hour.min() + pd.Timedelta(hours=fa.WARMUP))].copy()
    feats = ["hours_since_last_incident", "inc_past_24h", "time-to-connect", "failed-to-connect",
             "roaming", "switch_other_inc_24h", "residence_hall", "est_clients"]

    # Q1
    top = d.groupby("switch").label.sum().sort_values(ascending=False).head(args.top_switches).index
    worst = top[0]
    exw, ext = d[d.switch != worst], d[~d.switch.isin(top)]
    print("Q1. IS THE SIGNAL JUST A FEW BAD SWITCHES?  (ROC AUC, 0.50 = no signal)")
    print(f"    top {len(top)} switches hold {d[d.switch.isin(top)].label.sum() / d.label.sum():.0%} "
          f"of positive AP-hours; worst switch alone {d[d.switch == worst].label.sum() / d.label.sum():.0%} ({worst})")
    print(f"    {'feature':28} {'all':>6} {'-worst':>7} {'-top' + str(len(top)):>7}")
    for f in feats:
        print(f"    {f:28} {auc(d.label, d[f]):6.3f} {auc(exw.label, exw[f]):7.3f} {auc(ext.label, ext[f]):7.3f}")

    # Q2
    hrs = np.sort(d.hour.unique())
    split = hrs[len(hrs) // 2]
    hist = df[df.hour < split].groupby("ap_mac").incident_count.sum()
    sec = d[d.hour >= split].copy()
    sec["ap_had_incidents_earlier"] = sec.ap_mac.map(hist).fillna(0)
    print("\nQ2. WHICH AP vs WHAT'S HAPPENING NOW  (scored on the second half of the period)")
    print(f"    static: AP had incidents in the first half      AUC {auc(sec.label, sec.ap_had_incidents_earlier):.3f}")
    print(f"    recent: incidents in past 24h                    AUC {auc(sec.label, sec.inc_past_24h):.3f}")
    print(f"    recent: hours since last incident                AUC {auc(sec.label, sec.hours_since_last_incident):.3f}")
    a1 = set(hist[hist > 0].index)
    a2 = set(sec[sec.incident_count > 0].ap_mac)
    clean = sec[sec.ap_had_incidents_earlier == 0]
    print(f"    {len(a2 & a1)} of {len(a2)} APs with second-half incidents ({len(a2 & a1) / max(len(a2), 1):.0%}) "
          f"also had first-half incidents; {len(a2 & a1) / max(len(a1), 1):.0%} of first-half APs recurred.")
    print(f"    New-problem APs (clean in first half) produce {clean.label.sum() / sec.label.sum():.0%} "
          f"of second-half positives. What flags them:")
    for f in ["time-to-connect", "roaming", "failed-to-connect", "switch_other_inc_24h", "est_clients", "coverage"]:
        print(f"      {f:26} AUC {auc(clean.label, clean[f]):.3f}")

    # Q3
    print("\nQ3. DO SERVICE LEVELS DROP BEFORE AN INCIDENT ON THE SAME AP?")
    e = d[d.groupby("ap_mac").label.transform("max") == 1].copy()
    for m in ["time-to-connect", "failed-to-connect", "roaming", "coverage", "capacity"]:
        e[m + "_vs_ap_avg"] = e[m] - e.groupby("ap_mac")[m].transform("mean")
        b = e[e.label == 1][m + "_vs_ap_avg"].mean() * 100
        o = e[e.label == 0][m + "_vs_ap_avg"].mean() * 100
        print(f"    {m:20} next 24h has incident: {b:+.2f} pts vs AP's avg; otherwise {o:+.2f} pts; "
              f"within-AP AUC {auc(e.label, e[m + '_vs_ap_avg']):.3f}")
    apl = d.groupby("ap_mac").agg(ttc=("time-to-connect", "mean"), roam=("roaming", "mean"),
                                  any=("label", "max"))
    print(f"    Between APs: APs that had incidents average time-to-connect {apl[apl['any'] == 1].ttc.mean():.1%} "
          f"vs {apl[apl['any'] == 0].ttc.mean():.1%}; roaming {apl[apl['any'] == 1].roam.mean():.1%} "
          f"vs {apl[apl['any'] == 0].roam.mean():.1%}")

    # Q4
    t = pd.read_csv(args.table)
    inc = t.incident_types.fillna("")
    t["port_down"] = inc.str.contains("AP_PORT_DOWN").astype(int)
    t["restart"] = inc.str.contains("AP_RESTARTED").astype(int)
    t["disconnect"] = inc.str.contains("AP_DISCONNECTED|device_down").astype(int)
    g = t.groupby("ap_mac")
    ap = pd.DataFrame({"site": g.site.first(), "ap_name": g.ap_name.last(),
                       "incident_hours": g.in_incident.sum(), "port_down_hours": g.port_down.sum(),
                       "restart_hours": g.restart.sum(), "disconnect_hours": g.disconnect.sum(),
                       "time_to_connect": g["time-to-connect"].mean(), "roaming": g.roaming.mean(),
                       "coverage": g.coverage.mean(), "peak_clients": g.est_clients.quantile(.95)}).dropna()
    X = ap.drop(columns=["site", "ap_name"]).copy()
    cnt = ["incident_hours", "port_down_hours", "restart_hours", "disconnect_hours"]
    X[cnt] = np.log1p(X[cnt])
    ap["cluster"] = KMeans(5, n_init=20, random_state=0).fit_predict(StandardScaler().fit_transform(X))
    prof = ap.groupby("cluster").agg(aps=("site", "size"), incident_hours=("incident_hours", "mean"),
                                     port_down=("port_down_hours", "mean"), restart=("restart_hours", "mean"),
                                     disconnect=("disconnect_hours", "mean"),
                                     time_to_connect=("time_to_connect", "mean"), roaming=("roaming", "mean"),
                                     coverage=("coverage", "mean"), peak_clients=("peak_clients", "mean"))
    prof["share_of_incidents"] = ap.groupby("cluster").incident_hours.sum() / ap.incident_hours.sum()
    prof["top_buildings"] = ap.groupby("cluster").site.agg(lambda s: ", ".join(s.value_counts().head(3).index))
    print("\nQ4. BEHAVIOR CLUSTERS (k-means, 5 groups)")
    print(prof.round(3).to_string())
    ap.to_csv(out / "ap_clusters.csv")
    prof.to_csv(out / "cluster_profiles.csv")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
