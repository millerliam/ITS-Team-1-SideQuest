#!/usr/bin/env python3
"""
outage_forecast.py - predict which APs will have an OUTAGE in the next 24 hours, then check it.

  python3 outage_forecast.py evaluate              # test models on held-out days (prints results)
  python3 outage_forecast.py predict               # evaluate, then save tomorrow's ranked AP list
  python3 outage_forecast.py score --pred predictions/outage_pred_<time>.csv
                                                   # after collecting the next 24h: how did it do?
Options:
  --days 60        how many days of raw data to load (default: 60, i.e. everything recent)
  --top 50         list size used for the headline numbers (default 50)
  --mass 5         leave out mass events (5+ APs down on one switch, or 10+ in one building, in the
                   same hour - likely maintenance or power work) and predict isolated outages only
  --exclude-planned  remove mass events labeled planned by planned_events.py (run that first);
                   add --keep-overnight to remove only events with planned-work evidence
  --exclude-dates 2026-11-24:2026-11-29
                   leave a date range (e.g. a holiday) out of training and testing
  --table FILE     use an existing ap_hour_table.csv instead of the raw Mist files
                   (evaluate only; assumes no gaps in the data)

Outage = AP_DISCONNECTED event or Mist "device_down" alarm.
Data gaps: hours with no saved device-events file are treated as UNKNOWN, not "no outage".
Training rows need 72h of observed history and >= 60% of the previous 24h observed;
labels need >= 80% of the next 24h observed. Outages recur over days, not hours, so the
features use all observed history (AP and switch outage rates) plus 3-day recency.

Run from the folder with analyze.py, with config.sh sourced (DATA_DIR set).
Needs scikit-learn.
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402

H = 24
TZ = "America/New_York"
OUTAGE_RE = r"AP_DISCONNECTED|alarm:device_down"
OUT = an.DATA / "predictions"

WARMUP = 72      # hours of observed history a row needs before it is used for training/testing
RECENCY_CAP = 72
HIST = ["outage_rate_history", "hours_since_last_outage", "outages_past_72h", "incidents_past_24h"]
SWITCH = ["switch_outage_rate_history", "switch_other_outages_72h"]
SLE = ["roaming_24h", "ttc_24h", "capacity_24h", "low_coverage_24h", "peak_clients_24h"]
RULES = {
    "Rule: repeat offenders (AP outage rate so far)": lambda d: d.outage_rate_history,
    "Rule: AP + switch repeat offenders": lambda d: d.outage_rate_history + 0.5 * d.switch_outage_rate_history,
    "Rule: outage in past 3 days (most recent first)": lambda d: -d.hours_since_last_outage,
    "Busiest APs (peak clients, past 24h)": lambda d: d.peak_clients_24h.fillna(0),
}
FLAGS = ["roaming_below_90", "ttc_below_96", "capacity_below_96", "coverage_below_70_now"]
FEATURE_SETS = {
    "History": HIST,
    "History + threshold flags": HIST + FLAGS,
    "History + switch": HIST + SWITCH,
    "History + switch + threshold flags": HIST + SWITCH + FLAGS,
    "History + switch + service levels + load": HIST + SWITCH + SLE,
}


def norm_mac(m):
    return re.sub(r"[^0-9a-f]", "", str(m or "").lower())


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------ loading

def event_hours():
    hrs = []
    for f in glob.glob(str(an.MIST / "device_events" / "*" / "device_events_*.json")):
        m = re.search(r"_(\d{8}T\d{4})\.json$", f)
        if m:
            hrs.append(pd.Timestamp(datetime.strptime(m.group(1), "%Y%m%dT%H%M"), tz="UTC"))
    return pd.DatetimeIndex(sorted(set(hrs)))


def load_raw(days):
    an.SINCE = f"{datetime.now(timezone.utc) - timedelta(days=days):%Y-%m-%d}"
    log(f"loading raw Mist files since {an.SINCE} (can take a few minutes)...")
    table, _ = an.load_sle([], fill=True)
    inc, _, _ = an.load_incidents()
    table = an.add_incidents(table, inc)
    cov = event_hours()
    cov = cov[cov >= pd.Timestamp(an.SINCE, tz="UTC")]
    return table, cov


def load_table(path):
    t = pd.read_csv(path)
    t["hour"] = pd.to_datetime(t["hour"], utc=True)
    return t, pd.date_range(t.hour.min(), t.hour.max(), freq="h")


def latest_inventory():
    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    if not files:
        return pd.DataFrame(columns=["ap_mac", "switch_name", "switch_port"]).set_index("ap_mac")
    inv = pd.read_csv(files[-1])
    inv["ap_mac"] = inv["ap_mac"].map(norm_mac)
    return inv.drop_duplicates("ap_mac").set_index("ap_mac")


def coverage_report(cov):
    if not len(cov):
        sys.exit("No device-event files found: can't tell when outages happened.")
    s = pd.Series(1, index=cov.tz_convert(TZ)).groupby(lambda h: h.date()).sum()
    print("Hours of event data per day (Boston dates; 24 = complete):")
    print("  " + "  ".join(f"{d:%b %d}: {n}" for d, n in s.items()))


# ------------------------------------------------------------------ features

EXCLUDE_DATES = None  # set by --exclude-dates: (first, last) Boston dates left out of training/testing
PLANNED = None   # set by --exclude-planned: labels from planned_events.py to remove
MASS = 0   # set by --mass: an hour with this many APs down on one switch (or 2x on one building) is a mass event


def build(table, cov):
    t = table.copy()
    t["ap_mac"] = t["ap_mac"].map(norm_mac)
    t["hour"] = pd.to_datetime(t["hour"], utc=True)
    it = t["incident_types"].fillna("") if "incident_types" in t else pd.Series("", index=t.index)
    t["is_out"] = it.str.contains(OUTAGE_RE).astype(int)
    t["is_inc"] = (t["incident_count"].fillna(0) > 0).astype(int)

    hours = pd.date_range(min(t.hour.min(), cov.min()), max(t.hour.max(), cov.max()), freq="h")
    T = len(hours)
    aps = np.array(sorted(t.ap_mac.unique()))
    O = t.pivot_table(index="ap_mac", columns="hour", values="is_out", aggfunc="max") \
        .reindex(index=aps, columns=hours).fillna(0).values
    I = t.pivot_table(index="ap_mac", columns="hour", values="is_inc", aggfunc="max") \
        .reindex(index=aps, columns=hours).fillna(0).values
    seen = hours.isin(cov)

    inv = latest_inventory()
    sw = pd.Series(aps).map(inv["switch_name"]).fillna("unknown").values
    if PLANNED:
        f = an.DATA / "analysis" / "planned" / "planned_hours.csv"
        if not f.exists():
            sys.exit("Run python3 planned_events.py first (it writes planned_hours.csv).")
        P = pd.read_csv(f)
        P = P[P.label.isin(PLANNED)]
        P["hour_utc"] = pd.to_datetime(P.hour_utc, utc=True)
        site_of = pd.Series(aps).map(t.groupby("ap_mac").site.last()).fillna("").values
        col = pd.Series(range(len(hours)), index=hours)
        before = int((O > 0).sum())
        for r in P.itertuples():
            if r.hour_utc in col.index:
                rows = site_of == r.site
                O[rows, col[r.hour_utc]] = 0
        after = int((O > 0).sum())
        print(f"Removed {before - after} AP outage-hours inside {len(P)} mass events labeled "
              f"{' / '.join(PLANNED)}. {after} outage-hours remain (isolated + unexplained mass events).")
    if MASS:
        site = pd.Series(aps).map(t.groupby("ap_mac").site.last()).fillna("unknown").values
        per_sw = pd.DataFrame(O).groupby(sw).transform("sum").values
        per_site = pd.DataFrame(O).groupby(site).transform("sum").values
        mass = (O > 0) & (((per_sw >= MASS) & (np.asarray(sw)[:, None] != "unknown")) | (per_site >= 2 * MASS))
        n_mass, n_all = int(mass.sum()), int((O > 0).sum())
        hrs_mass = int(mass.any(0).sum())
        print(f"Mass events (>= {MASS} APs on one switch or >= {2 * MASS} in one building, same hour): "
              f"{n_mass} of {n_all} AP outage-hours, in {hrs_mass} hours. Predicting the other {n_all - n_mass} "
              f"(isolated outages) only.")
        O = np.where(mass, 0, O)

    def csum(A):
        return np.concatenate([np.zeros((A.shape[0], 1)), np.cumsum(A, 1)], 1)

    cO, cI = csum(O), csum(I)
    cc = np.concatenate([[0], np.cumsum(seen)])
    idx = np.arange(T)

    def past(c, k):
        return c[:, idx + 1] - c[:, np.maximum(idx + 1 - k, 0)]

    out72, inc24 = past(cO, 72), past(cI, 24)
    pastcov = (cc[idx + 1] - cc[np.maximum(idx + 1 - 24, 0)]) / np.minimum(24, idx + 1)
    observed = cc[idx + 1]                                   # observed hours so far
    rate = cO[:, idx + 1] / np.maximum(observed, 1) * 24     # outage-hours per observed day, all history
    end = np.minimum(idx + 1 + H, T)
    fut = cO[:, end] - cO[:, idx + 1]
    futcov = cc[end] - cc[idx + 1]
    label_ok = (idx + H <= T - 1) & (futcov >= 0.8 * H)

    since = np.full(O.shape, float(RECENCY_CAP))
    last = np.full(len(aps), -1e9)
    for j in range(T):
        last = np.where(O[:, j] > 0, j, last)
        since[:, j] = np.minimum(j - last, RECENCY_CAP)

    sw_other = pd.DataFrame(out72).groupby(sw).transform("sum").values - out72
    sw_n = pd.Series(sw).map(pd.Series(sw).value_counts()).values[:, None]
    sw_rate = (pd.DataFrame(rate).groupby(sw).transform("sum").values - rate) / np.maximum(sw_n - 1, 1)
    sw_rate[np.asarray(sw) == "unknown"] = 0

    sel = np.where(seen)[0]
    n = len(sel)
    L = pd.DataFrame({"ap_mac": np.repeat(aps, n), "hour": np.tile(hours[sel], len(aps))})
    for name, M in [("outage_rate_history", rate), ("hours_since_last_outage", since),
                    ("outages_past_72h", out72), ("incidents_past_24h", inc24),
                    ("switch_outage_rate_history", sw_rate), ("switch_other_outages_72h", sw_other),
                    ("future_outages", fut)]:
        L[name] = M[:, sel].reshape(-1)
    L["past_coverage"] = np.tile(pastcov[sel], len(aps))
    L["observed_hours"] = np.tile(observed[sel], len(aps))
    L["label_ok"] = np.tile(label_ok[sel], len(aps))
    L["label"] = (L["future_outages"] > 0).astype(int)

    # service levels: AP's average over the previous 24h, hours with 3+ clients only
    t = t.sort_values(["ap_mac", "hour"])
    busy = t["est_clients"].fillna(0) >= 3
    g = pd.DataFrame({"ap": t.ap_mac.values, "hour": t.hour.values}).set_index("hour")
    for src, dst in [("roaming", "roaming_24h"), ("time-to-connect", "ttc_24h"), ("capacity", "capacity_24h")]:
        if src in t:
            g["v"] = t[src].where(busy).values
            r = g.groupby("ap")["v"].rolling("24h", min_periods=1)
            m, c = r.mean().values, g.groupby("ap")["v"].rolling("24h").count().values
            t[dst] = np.where(c >= 4, m, np.nan)
    g["v"] = ((t["coverage"] < 0.7) & busy).astype(float).values if "coverage" in t else 0.0
    t["low_coverage_24h"] = g.groupby("ap")["v"].rolling("24h", min_periods=1).max().values
    t["coverage_below_70_now"] = ((t["coverage"] < 0.7) & busy).astype(float) if "coverage" in t else 0.0
    g["v"] = t["est_clients"].fillna(0).values
    t["peak_clients_24h"] = g.groupby("ap")["v"].rolling("24h", min_periods=1).max().values
    keep = ["ap_mac", "hour", "roaming_24h", "ttc_24h", "capacity_24h", "low_coverage_24h",
            "coverage_below_70_now", "peak_clients_24h"]
    L = L.merge(t[[c for c in keep if c in t]], on=["ap_mac", "hour"], how="left")
    for c in keep[2:]:
        if c not in L:
            L[c] = np.nan
    # threshold flags from the threshold analysis (24h averages, 3+ client hours)
    L["roaming_below_90"] = (L["roaming_24h"] < 0.90).astype(int)
    L["ttc_below_96"] = (L["ttc_24h"] < 0.96).astype(int)
    L["capacity_below_96"] = (L["capacity_24h"] < 0.96).astype(int)
    L["low_coverage_24h"] = L["low_coverage_24h"].fillna(0)
    L["coverage_below_70_now"] = L["coverage_below_70_now"].fillna(0)
    names = t.groupby("ap_mac").agg(site=("site", "last"), ap_name=("ap_name", "last"))
    L = L.join(names, on="ap_mac")
    L["switch_name"] = L.ap_mac.map(inv["switch_name"])
    L["switch_port"] = L.ap_mac.map(inv["switch_port"]) if "switch_port" in inv else None
    return L


# ------------------------------------------------------------------ modelling

def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))


def snapshot_scores(test, score, top):
    """Use it like a daily list: every 6 hours, rank all APs and check the next 24h."""
    rows = []
    d = test.assign(score=score)
    times = sorted(d.hour.unique())
    for h in times[::6]:
        s = d[d.hour == h]
        pos = s.label.sum()
        if pos == 0:
            continue
        topk = s.nlargest(top, "score")
        hits = topk.label.sum()
        rows.append((hits / top, hits / pos, pos))
    if not rows:
        return np.nan, np.nan, 0
    a = np.array(rows)
    return a[:, 0].mean(), a[:, 1].mean(), len(rows)


def evaluate(L, top):
    lab = L[L.label_ok & (L.past_coverage >= 0.6) & (L.observed_hours >= WARMUP)]
    if EXCLUDE_DATES:
        d0, d1 = EXCLUDE_DATES
        start = lab.hour.dt.tz_convert(TZ).dt.date
        end = (lab.hour + pd.Timedelta(hours=H)).dt.tz_convert(TZ).dt.date
        drop = ((start >= d0) & (start <= d1)) | ((end >= d0) & (end <= d1)) | ((start < d0) & (end > d1))
        print(f"Leaving out {lab[drop].hour.nunique()} prediction hours on or touching {d0:%b %d} to {d1:%b %d} "
              f"(their next-24h window overlaps those dates). Outage history from those days is still used.")
        lab = lab[~drop]
    times = np.sort(lab.hour.unique())
    print(f"\nUsable hours (label known, >= {WARMUP}h of history behind them): {len(times)}")
    if len(times) < 36:
        sys.exit("Too few usable hours. Collect more gap-free data (ideally 4+ days) and try again.")
    split = times[int(len(times) * 0.6)]
    train = lab[lab.hour < split - pd.Timedelta(hours=H)]
    test = lab[lab.hour >= split]
    print(f"\nTRAIN {train.hour.min().tz_convert(TZ):%b %d %H:00} to {train.hour.max().tz_convert(TZ):%b %d %H:00} "
          f"({train.hour.nunique()} hours) | TEST {test.hour.min().tz_convert(TZ):%b %d %H:00} to "
          f"{test.hour.max().tz_convert(TZ):%b %d %H:00} ({test.hour.nunique()} hours)")
    print(f"Outage in next 24h: {train.label.mean():.2%} of training rows, {test.label.mean():.2%} of test rows "
          f"({test[test.label == 1].ap_mac.nunique()} different APs in the test period)\n")
    print(f"Daily-list view: every 6 hours rank all APs; of the top {top}, how many had an outage in the next 24h?")
    print(f"{'method':46}{'ROC':>6}{'PR':>7}{'precision@' + str(top):>14}{'recall@' + str(top):>11}")
    y = test.label.values
    if y.sum() == 0:
        sys.exit("No outages in the test period to score against. Collect more data and try again.")
    res = {}
    for name, fn in RULES.items():
        s = fn(test).values.astype(float)
        p, r, _ = snapshot_scores(test, s, top)
        res[name] = dict(roc=roc_auc_score(y, s), pr=average_precision_score(y, s), precision=p, recall=r,
                         model=False, busiest=name.startswith("Busiest"))
    n_train_pos = int(train.label.sum())
    if n_train_pos < 10:
        print(f"  note: only {n_train_pos} outages in the training period, so trained models are skipped.")
    for name, cols in (FEATURE_SETS.items() if n_train_pos >= 10 else []):
        med = train[cols].median()
        m = model().fit(train[cols].fillna(med), train.label)
        s = m.predict_proba(test[cols].fillna(med))[:, 1]
        p, r, k = snapshot_scores(test, s, top)
        res[name] = dict(roc=roc_auc_score(y, s), pr=average_precision_score(y, s), precision=p, recall=r,
                         model=True, cols=cols, busiest=False)
        if roc_auc_score(y, s) < 0.5:
            print(f"  note: '{name}' learned a backwards pattern (too little training data); it won't be chosen.")
    for name, v in res.items():
        print(f"{name:46}{v['roc']:6.3f}{v['pr']:7.3f}{v['precision']:14.1%}{v['recall']:11.1%}")
    ok = [n for n in res if not res[n]["busiest"] and res[n]["roc"] >= 0.5 and pd.notna(res[n]["recall"])]
    if not ok:
        print("\nNo method beat chance on this test period. Falling back to the AP + switch repeat-offender rule.")
        ok = ["Rule: AP + switch repeat offenders"]
    best = max(ok, key=lambda n: (round(res[n]["recall"], 3), res[n]["pr"]))
    print(f"\nBest method by recall@{top}: {best}")
    return res, best, lab


REASONS = [
    ("hours_since_last_outage", lambda v: v < 72, lambda v: f"outage {v:.0f}h ago"),
    ("outage_rate_history", lambda v: v > 0, lambda v: f"{v:.2f} outage-hours/day so far"),
    ("switch_outage_rate_history", lambda v: v >= 0.05, lambda v: f"switch-mates average {v:.2f} outage-hours/day"),
    ("switch_other_outages_72h", lambda v: v >= 1, lambda v: f"{v:.0f} outages on same switch in past 3 days"),
    ("incidents_past_24h", lambda v: v >= 3, lambda v: f"{v:.0f} incident-hours in past day"),
    ("roaming_24h", lambda v: v < 0.9, lambda v: f"roaming {v:.0%}"),
    ("ttc_24h", lambda v: v < 0.96, lambda v: f"time to connect {v:.0%}"),
    ("capacity_24h", lambda v: v < 0.96, lambda v: f"capacity {v:.0%}"),
    ("coverage_below_70_now", lambda v: v >= 1, lambda v: "coverage under 70% with 3+ users now"),
    ("low_coverage_24h", lambda v: v >= 1, lambda v: "coverage under 70% with 3+ users in past day"),
]


def reasons(row):
    out = [fmt(row[c]) for c, test, fmt in REASONS if pd.notna(row.get(c)) and test(row[c])]
    return "; ".join(out) or "elevated combined risk"


def predict(L, res, best, lab, top):
    now = L.hour.max()
    cur = L[L.hour == now].copy()
    if res[best]["model"]:
        cols = res[best]["cols"]
        med = lab[cols].median()
        m = model().fit(lab[cols].fillna(med), lab.label)
        cur["risk"] = m.predict_proba(cur[cols].fillna(med))[:, 1]
    else:
        cols = []
        cur["risk"] = RULES[best](cur).values.astype(float)
    cur = cur.sort_values("risk", ascending=False)
    cur.insert(0, "rank", range(1, len(cur) + 1))
    cur["why"] = cur.apply(reasons, axis=1)
    ws, we = now + pd.Timedelta(hours=1), now + pd.Timedelta(hours=1 + H)
    cur["window_start_utc"], cur["window_end_utc"] = ws.isoformat(), we.isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%dT%H%M}"
    path = OUT / f"outage_pred_{stamp}.csv"
    keep = ["rank", "risk", "site", "ap_name", "ap_mac", "switch_name", "switch_port", "why",
            "outage_rate_history", "hours_since_last_outage", "outages_past_72h", "incidents_past_24h",
            "switch_outage_rate_history", "switch_other_outages_72h", "roaming_below_90", "ttc_below_96",
            "capacity_below_96", "coverage_below_70_now", "roaming_24h", "ttc_24h", "capacity_24h", "low_coverage_24h",
            "peak_clients_24h", "window_start_utc", "window_end_utc"]
    cur[keep].to_csv(path, index=False)
    meta = {"made_at": datetime.now().isoformat(timespec="minutes"), "model": best, "features": cols,
            "data_through_utc": now.isoformat(), "window_start_utc": ws.isoformat(), "window_end_utc": we.isoformat(),
            "evaluation": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                               if kk != "cols"} for k, v in res.items()}}
    json.dump(meta, open(path.with_suffix(".json"), "w"), indent=2)
    print(f"\nPREDICTION: outages from {ws.tz_convert(TZ):%a %b %d %H:00} to {we.tz_convert(TZ):%a %b %d %H:00} (Boston)")
    print(f"Model: {best}. Data through {now.tz_convert(TZ):%a %b %d %H:00}.")
    if (L[L.hour == now].past_coverage.iloc[0] if len(cur) else 0) < 0.6:
        print("WARNING: less than 60% of the last 24 hours has event data. Collect the latest hours first for a better list.")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(cur.head(25)[["rank", "risk", "site", "ap_name", "switch_name", "why"]].to_string(index=False,
                                                                                          float_format="%.3f"))
    print(f"\nSaved {path}\nAfter collecting the next 24 hours, run:\n  python3 outage_forecast.py score --pred {path}")


def score(pred_path, days, top):
    pred = pd.read_csv(pred_path)
    ws = pd.Timestamp(pred.window_start_utc.iloc[0])
    we = pd.Timestamp(pred.window_end_utc.iloc[0])
    an.SINCE = f"{ws - timedelta(days=1):%Y-%m-%d}"
    inc, _, _ = an.load_incidents()
    cov = event_hours()
    need = pd.date_range(ws, we - pd.Timedelta(hours=1), freq="h")
    have = need.isin(cov).mean()
    print(f"Prediction window {ws.tz_convert(TZ):%a %b %d %H:00} to {we.tz_convert(TZ):%a %b %d %H:00} (Boston); "
          f"event data covers {have:.0%} of it.")
    if have < 0.8:
        print("WARNING: collect the rest of the window first (mist_collect.py hourly --hours 48), then score again.")
    o = inc[(inc.hour >= ws) & (inc.hour < we) & inc.type.str.contains(OUTAGE_RE)].copy()
    o["ap_mac"] = o.ap_mac.map(norm_mac)
    if PLANNED:
        f = an.DATA / "analysis" / "planned" / "planned_hours.csv"
        if not f.exists():
            sys.exit("Run python3 planned_events.py first (after collecting the window).")
        P = pd.read_csv(f)
        P = P[P.label.isin(PLANNED)]
        P["hour_utc"] = pd.to_datetime(P.hour_utc, utc=True)
        inv = latest_inventory()
        o["site"] = o.ap_mac.map(inv["site_name"]) if "site_name" in inv else None
        drop = o.merge(P[["site", "hour_utc"]], left_on=["site", "hour"], right_on=["site", "hour_utc"], how="inner")
        print(f"Leaving out {drop.ap_mac.nunique()} APs whose outages fell inside planned mass events.")
        o = o[~o.set_index(["ap_mac", "hour"]).index.isin(drop.set_index(["ap_mac", "hour"]).index)]
    actual = set(o.ap_mac)
    pred["ap_mac"] = pred.ap_mac.map(norm_mac)
    pred["had_outage"] = pred.ap_mac.isin(actual)
    n = int(pred.had_outage.sum())
    print(f"{n} of the {len(pred):,} APs had an outage in the window.\n")
    if n == 0:
        return
    rows = []
    for k in sorted({10, 25, top, 100}):
        h = int(pred.head(k).had_outage.sum())
        rows.append((f"Model: top {k}", k, h, h / k, h / n))
    rule = pred.sort_values("outage_rate_history", ascending=False).head(top)
    rule = rule[rule.outage_rate_history > 0]
    h = int(rule.had_outage.sum())
    rows.append((f"Rule: top {top} repeat offenders", len(rule), h, h / max(len(rule), 1), h / n))
    busy = pred.sort_values("peak_clients_24h", ascending=False).head(top)
    h = int(busy.had_outage.sum())
    rows.append((f"Busiest {top} APs", top, h, h / top, h / n))
    R = pd.DataFrame(rows, columns=["list", "aps_flagged", "had_outage", "precision", "share_of_outages_caught"])
    print(R.to_string(index=False, float_format="%.2f"))
    caught = pred[pred.had_outage].head(15)[["rank", "site", "ap_name", "switch_name", "why"]]
    print("\nAPs that had outages, with their predicted rank:")
    print(caught.to_string(index=False))
    out = Path(pred_path).with_name(Path(pred_path).stem + "_scored.csv")
    pred.to_csv(out, index=False)
    R.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    print(f"\nSaved {out}")


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("step", choices=["evaluate", "predict", "score"])
    pa.add_argument("--days", type=int, default=60)
    pa.add_argument("--top", type=int, default=50)
    pa.add_argument("--table")
    pa.add_argument("--pred")
    pa.add_argument("--exclude-dates", help="leave out a date range (Boston), e.g. 2026-11-24:2026-11-29")
    pa.add_argument("--exclude-planned", action="store_true",
                    help="remove mass events labeled planned (admin change), network-wide or overnight")
    pa.add_argument("--keep-overnight", action="store_true",
                    help="with --exclude-planned: keep 'overnight, no evidence' events in")
    pa.add_argument("--mass", type=int, default=0,
                    help="leave out mass events: hours with this many APs down on one switch (try 5)")
    a = pa.parse_args()
    global MASS, PLANNED, EXCLUDE_DATES
    MASS = a.mass
    if a.exclude_dates:
        d0, d1 = a.exclude_dates.split(":")
        EXCLUDE_DATES = (pd.Timestamp(d0).date(), pd.Timestamp(d1).date())
    if a.exclude_planned:
        PLANNED = ["planned (admin change)", "network-wide"] + ([] if a.keep_overnight else ["overnight, no evidence"])
    if a.step == "score":
        if not a.pred:
            sys.exit("score needs --pred <prediction csv>")
        return score(a.pred, a.days, a.top)
    if a.table:
        if a.step == "predict":
            sys.exit("predict needs the raw files (drop --table) so it uses the latest hours.")
        table, cov = load_table(a.table)
    else:
        table, cov = load_raw(a.days)
    coverage_report(cov)
    log("building features...")
    L = build(table, cov)
    res, best, lab = evaluate(L, a.top)
    if a.step == "predict":
        predict(L, res, best, lab, a.top)


if __name__ == "__main__":
    main()
