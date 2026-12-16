#!/usr/bin/env python3
"""
threshold_analysis.py - when a service level falls below a threshold, do more incidents follow?

  python3 threshold_analysis.py --table analysis/ap_hour_table.csv --inventory mist/inventory/aps_2026-11-18.csv

For coverage, roaming, time to connect, failed-to-connect and capacity:
  A. Incident risk by service-level band (each AP-hour), next 24 hours.
  B. Threshold scan: risk below vs above each threshold, two ways:
       all-APs ratio  - compares different APs (are low-coverage APs riskier?)
       same-AP ratio  - compares each AP with itself (does an AP get riskier when IT dips?)
     (same-AP ratio = Mantel-Haenszel risk ratio stratified by AP; 1.0 = no change)
  C. AP level: APs whose AVERAGE is below a threshold vs the rest.

Writes analysis/thresholds/*.csv. Needs feature_analysis.py in the same folder.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import feature_analysis as fa

DATA = Path(os.environ.get("DATA_DIR", "."))
METRICS = ["coverage", "roaming", "time-to-connect", "failed-to-connect", "capacity"]
BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
LABELS = ["<50%", "50-70%", "70-80%", "80-90%", "90-95%", "95-99%", "99-100%"]
THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95]


def same_ap_ratio(ap, below, y):
    g = pd.DataFrame({"ap": ap.values, "b": below.values, "y": y.values})
    agg = g.groupby(["ap", "b"]).y.agg(["sum", "size"]).unstack(fill_value=0)
    if True not in agg["size"] or False not in agg["size"]:
        return np.nan
    agg = agg[(agg["size"][True] > 0) & (agg["size"][False] > 0)]
    a, n1 = agg["sum"][True], agg["size"][True]
    c, n0 = agg["sum"][False], agg["size"][False]
    N = n1 + n0
    den = (c * n1 / N).sum()
    return (a * n0 / N).sum() / den if den > 0 else np.nan


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--table", default=str(DATA / "analysis" / "ap_hour_table.csv"))
    pa.add_argument("--inventory", required=True)
    args = pa.parse_args()
    out = DATA / "analysis" / "thresholds"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    df = fa.build(args.table, args.inventory)
    d = df[df.label.notna() & (df.hour >= df.hour.min() + pd.Timedelta(hours=fa.WARMUP))].copy()
    print(f"{len(d):,} AP-hours, {d.ap_mac.nunique():,} APs; overall risk of an incident "
          f"in the next 24h: {d.label.mean():.1%}")

    print("\nA. RISK OF AN INCIDENT IN THE NEXT 24H, BY SERVICE-LEVEL BAND")
    bands = []
    for m in METRICS:
        x = d[d[m].notna()].copy()
        x["band"] = pd.cut(x[m], BINS, labels=LABELS)
        s = x.groupby("band", observed=False).label.agg(["size", "mean"])
        s["vs_99_100"] = s["mean"] / s.loc["99-100%", "mean"]
        s.insert(0, "metric", m)
        bands.append(s.reset_index().rename(columns={"size": "ap_hours", "mean": "risk_next_24h"}))
        print(f"  {m:18} " + "  ".join(f"{b}: {r:.1%}" for b, r in zip(LABELS, s["mean"])))
    pd.concat(bands).to_csv(out / "a_risk_by_band.csv", index=False)

    print("\nB. BELOW vs ABOVE THRESHOLD (risk ratio; 1.0 = no difference)")
    print(f"  {'metric':18}{'below':>7}{'% hours':>9}{'risk below':>12}{'risk above':>12}"
          f"{'all-APs':>9}{'same-AP':>9}")
    rows = []
    for m in METRICS:
        x = d[d[m].notna()]
        for thr in THRESHOLDS:
            below = x[m] < thr
            if below.sum() < 300:
                continue
            rb, ra = x.label[below].mean(), x.label[~below].mean()
            within = same_ap_ratio(x.ap_mac, below, x.label)
            rows.append((m, thr, below.mean(), rb, ra, rb / ra, within))
            print(f"  {m:18}{thr:>7.0%}{below.mean():>9.1%}{rb:>12.1%}{ra:>12.1%}{rb / ra:>9.2f}{within:>9.2f}")
    pd.DataFrame(rows, columns=["metric", "threshold", "share_hours_below", "risk_below", "risk_above",
                                "ratio_all_aps", "ratio_same_ap"]).to_csv(out / "b_threshold_scan.csv", index=False)

    print("\nC. AP LEVEL: APs whose AVERAGE is below the threshold")
    print(f"  {'metric':18}{'avg below':>10}{'APs':>6}{'had incidents':>15}{'rest of APs':>13}{'ratio':>7}")
    ap = d.groupby("ap_mac").agg(**{m: (m, "mean") for m in METRICS}, any=("now" if "now" in d else "incident_count", "max"))
    ap["any"] = d.groupby("ap_mac").incident_count.sum().gt(0)
    rows = []
    for m in METRICS:
        for thr in [0.8, 0.9, 0.95]:
            below = ap[m] < thr
            if below.sum() < 20:
                continue
            rb, ra = ap["any"][below].mean(), ap["any"][~below].mean()
            rows.append((m, thr, int(below.sum()), rb, ra, rb / ra if ra else np.nan))
            print(f"  {m:18}{thr:>10.0%}{below.sum():>6}{rb:>15.1%}{ra:>13.1%}{rb / ra:>7.2f}")
    pd.DataFrame(rows, columns=["metric", "avg_below", "aps", "share_with_incidents", "share_rest",
                                "ratio"]).to_csv(out / "c_ap_level.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
