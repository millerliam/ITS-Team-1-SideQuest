#!/usr/bin/env python3
"""
feature_analysis.py - which features predict an AP incident in the next 24 hours?

  python3 feature_analysis.py
  python3 feature_analysis.py --table analysis/ap_hour_table.csv --inventory mist/inventory/aps_2026-11-18.csv

Needs: pip install scikit-learn
Input:  the AP-hour table from analyze.py, plus the latest AP inventory.
Output: printed results and analysis/feature_analysis/*.csv

1. Builds candidate features (incident history, switch context, service levels,
   load, time, static AP facts). Every feature uses only the past, never the future.
2. Scores each feature on its own (ROC AUC: 0.5 = no signal, 1.0 = perfect).
3. Trains models on earlier days and tests on later days, adding one feature group
   at a time, and compares them with the simple baseline rule at the same alert volume.
4. Ranks features by how much the test score drops when each one is scrambled.
"""
import argparse
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(os.environ.get("DATA_DIR", "."))
H = 24          # label horizon (hours)
WARMUP = 48     # skip the first hours of data: before this, "no past incidents" really means "no history yet"
SLE = ["coverage", "capacity", "time-to-connect", "failed-to-connect", "roaming",
       "ap-availability", "ap-health"]


def norm_mac(m):
    return re.sub(r"[^0-9a-f]", "", str(m or "").lower())


def build(table_path, inv_path):
    t = pd.read_csv(table_path)
    t["hour"] = pd.to_datetime(t["hour"], utc=True)
    t["ap_mac"] = t["ap_mac"].map(norm_mac)
    inv = pd.read_csv(inv_path)
    inv["ap_mac"] = inv["ap_mac"].map(norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")

    hours = pd.date_range(t.hour.min(), t.hour.max(), freq="h")
    M = t.pivot_table(index="ap_mac", columns="hour", values="incident_count",
                      aggfunc="sum").reindex(columns=hours).fillna(0)
    A, T = M.values, M.shape[1]
    c = np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(A, 1)], 1)
    idx = np.arange(1, T + 1)

    def past(k):
        return c[:, idx] - c[:, np.maximum(idx - k, 0)]

    fut = np.full(A.shape, np.nan)
    ok = np.arange(T) + H <= T - 1
    fut[:, ok] = c[:, np.arange(T)[ok] + 1 + H] - c[:, np.arange(T)[ok] + 1]

    # hours since last incident, capped at the warm-up length so "none seen" means the same everywhere
    since = np.full(A.shape, float(WARMUP))
    last = np.full(A.shape[0], -1e9)
    for j in range(T):
        last = np.where(A[:, j] > 0, j, last)
        since[:, j] = np.minimum(j - last, WARMUP)

    sw = inv["switch_name"].reindex(M.index).fillna("unknown").values
    p24 = past(24)
    sw24 = pd.DataFrame(p24).groupby(sw).transform("sum").values - p24
    sw_aps = pd.Series(sw).map(pd.Series(sw).value_counts()).values[:, None]
    sw_frac = pd.DataFrame((p24 > 0).astype(float)).groupby(sw).transform("sum").values - (p24 > 0)
    sw_frac = sw_frac / np.maximum(sw_aps - 1, 1)

    F = {"inc_this_hour": A, "inc_past_6h": past(6), "inc_past_24h": p24,
         "inc_past_168h": past(168), "hours_since_last_incident": since,
         "switch_other_inc_24h": sw24, "switch_share_aps_with_inc_24h": sw_frac,
         "label": fut}
    long = pd.DataFrame({"ap_mac": np.repeat(M.index.values, T),
                         "hour": np.tile(hours.values, len(M.index))})
    long["hour"] = pd.to_datetime(long["hour"], utc=True)
    for k, v in F.items():
        long[k] = np.asarray(v, float).reshape(-1)

    t = t.sort_values(["ap_mac", "hour"])
    g = t.groupby("ap_mac")
    for m in ["coverage", "time-to-connect", "roaming", "capacity"]:
        if m in t:
            base = g[m].transform(lambda s: s.rolling(24, min_periods=6).mean().shift(1))
            t[f"{m}_vs_own_24h"] = t[m] - base
    t["coverage_min_6h"] = g["coverage"].transform(lambda s: s.rolling(6, min_periods=1).min())
    t["clients_vs_own_24h"] = t["est_clients"] - g["est_clients"].transform(
        lambda s: s.rolling(24, min_periods=6).mean().shift(1))

    df = t.merge(long, on=["ap_mac", "hour"], how="left")
    local = df.hour.dt.tz_convert("America/New_York")
    df["hour_of_day"], df["weekend"] = local.dt.hour, (local.dt.dayofweek >= 5).astype(int)
    df["port_multigig"] = df.ap_mac.map(inv["switch_port"]).fillna("").str.startswith("mge").astype(int)
    df["residence_hall"] = df.site.str.contains("_Res", na=False).astype(int)
    df["switch_ap_count"] = df.ap_mac.map(pd.Series(sw, index=M.index).map(pd.Series(sw).value_counts()))
    df["label"] = (df["label"] > 0).astype(float).where(df["label"].notna())
    return df


GROUPS = {
    "History (AP's own past incidents)": ["inc_this_hour", "inc_past_6h", "inc_past_24h",
                                          "hours_since_last_incident"],
    "Switch context": ["switch_other_inc_24h", "switch_share_aps_with_inc_24h"],
    "Service levels (this hour)": SLE,
    "Service-level changes": ["coverage_vs_own_24h", "time-to-connect_vs_own_24h",
                              "roaming_vs_own_24h", "capacity_vs_own_24h", "coverage_min_6h"],
    "Load and time": ["est_clients", "clients_vs_own_24h", "hour_of_day", "weekend"],
    "Static AP facts": ["port_multigig", "residence_hall"],
}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--table", default=str(DATA / "analysis" / "ap_hour_table.csv"))
    pa.add_argument("--inventory", default=(sorted(glob.glob(str(DATA / "mist/inventory/aps_*.csv"))) or [""])[-1])
    args = pa.parse_args()
    out = DATA / "analysis" / "feature_analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    df = build(args.table, args.inventory)
    d = df[df.label.notna() & (df.hour >= df.hour.min() + pd.Timedelta(hours=WARMUP))].copy()
    feats = [f for g in GROUPS.values() for f in g if f in d]
    print(f"Skipping the first {WARMUP} hours (no incident history yet).")
    print(f"Rows with a label: {len(d):,} AP-hours, {d.ap_mac.nunique():,} APs, "
          f"{d.hour.nunique()} hours. Incident in next {H}h: {d.label.mean() * 100:.2f}% of rows.\n")

    # 1. each feature alone
    rows = []
    for gname, fs in GROUPS.items():
        for f in fs:
            if f not in d:
                continue
            x = d[f]
            m = x.notna()
            if x[m].nunique() < 2:
                rows.append((gname, f, np.nan, "constant"))
                continue
            auc = roc_auc_score(d.label[m], x[m])
            rows.append((gname, f, max(auc, 1 - auc), "higher = riskier" if auc >= 0.5 else "lower = riskier"))
    uni = pd.DataFrame(rows, columns=["group", "feature", "auc_alone", "direction"])
    uni.to_csv(out / "1_single_feature_auc.csv", index=False)
    print("1. EACH FEATURE ALONE (ROC AUC; 0.50 = no signal)")
    print(uni.sort_values("auc_alone", ascending=False).to_string(index=False, float_format="%.3f"))

    rep = d.groupby(d.inc_past_24h.clip(upper=3)).label.agg(["mean", "size"])
    rep.index = ["0", "1", "2", "3+"][:len(rep)]
    rep.columns = ["share_with_incident_next_24h", "ap_hours"]
    rep.to_csv(out / "1b_repeat_risk.csv")
    print("\n1b. RISK BY INCIDENTS IN THE PAST 24 HOURS")
    print(rep.to_string(float_format="%.3f"))

    # 2. time split with a purge gap so training labels never peek into the test period
    hrs = np.sort(d.hour.unique())
    split = hrs[int(len(hrs) * 0.55)]
    train = d[d.hour < split - pd.Timedelta(hours=H)]
    test = d[d.hour >= split]
    print(f"\n2. TRAIN ON EARLIER HOURS, TEST ON LATER ONES")
    print(f"   train: {train.hour.min():%b %d %H:00} to {train.hour.max():%b %d %H:00} UTC "
          f"({len(train):,} rows), test: {test.hour.min():%b %d %H:00} to {test.hour.max():%b %d %H:00} "
          f"({len(test):,} rows, {test.label.mean() * 100:.2f}% positive)")

    rule = (test.inc_past_24h >= 1).values
    k = int(rule.sum())
    y = test.label.values

    def at_volume(score):
        top = np.argsort(-score)[:k]
        flag = np.zeros(len(score), bool)
        flag[top] = True
        tp = (flag & (y == 1)).sum()
        return tp / k, tp / (y == 1).sum()

    res = [("Baseline rule: 1+ incident in past 24h", np.nan, np.nan,
            (rule & (y == 1)).sum() / k, (rule & (y == 1)).sum() / (y == 1).sum())]
    used = []
    model = None
    for gname, fs in GROUPS.items():
        used += [f for f in fs if f in d and d[f].nunique() > 1]
        gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                            min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        gb.fit(train[used], train.label)
        s = gb.predict_proba(test[used])[:, 1]
        p, r = at_volume(s)
        res.append((f"+ {gname}", roc_auc_score(y, s), average_precision_score(y, s), p, r))
        model = gb
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    lr.fit(train[used].fillna(train[used].median()), train.label)
    s = lr.predict_proba(test[used].fillna(train[used].median()))[:, 1]
    p, r = at_volume(s)
    res.append(("Logistic regression, all features", roc_auc_score(y, s), average_precision_score(y, s), p, r))
    R = pd.DataFrame(res, columns=["model (groups added cumulatively)", "roc_auc", "pr_auc",
                                   "precision_at_rule_volume", "recall_at_rule_volume"])
    R.to_csv(out / "2_models_vs_baseline.csv", index=False)
    print(f"   Precision/recall compare every model at the SAME number of alerts as the rule ({k:,} AP-hours).")
    print(f"   PR AUC of a random guess = {y.mean():.3f}.")
    print(R.to_string(index=False, float_format="%.3f"))

    # 3. which features the full model relies on
    pi = permutation_importance(model, test[used], y, scoring="average_precision",
                                n_repeats=5, random_state=0)
    imp = pd.DataFrame({"feature": used, "pr_auc_drop_when_scrambled": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("pr_auc_drop_when_scrambled", ascending=False)
    imp.to_csv(out / "3_feature_importance.csv", index=False)
    print("\n3. FULL MODEL: PR AUC LOST WHEN EACH FEATURE IS SCRAMBLED (bigger = more useful)")
    print(imp.to_string(index=False, float_format="%.4f"))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
