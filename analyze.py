#!/usr/bin/env python3
"""
analyze.py - turn raw Mist files into an AP-by-hour table and answer:
  Q1  How do SLEs change around incidents?
  Q2  Which APs in crowded areas have the most incidents?

  python3 analyze.py                   # all collected data
  python3 analyze.py --sites "Snell"   # only matching sites
  python3 analyze.py --crowded 0.8     # "crowded" = top 20% of APs by peak load (default)

Reads  $DATA_DIR/mist/{sle,device_events,alarms,inventory}
Writes $DATA_DIR/analysis/*.csv

Incident definition: device events whose type matches INCIDENT_PATTERN (env var,
regex) plus every alarm tied to an AP. The script prints which event types it saw
and which it counted, so the definition can be tuned.
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("DATA_DIR", "data"))
MIST = DATA / "mist"
OUT = DATA / "analysis"
TZ = "America/New_York"
INCIDENT_PATTERN = os.environ.get(
    "INCIDENT_PATTERN", r"DISCONNECT|RESTART|REBOOT|CRASH|OFFLINE|UNREACHABLE|DOWN")
METRIC_ORDER = ["coverage", "capacity", "time-to-connect", "failed-to-connect",
                "roaming", "throughput", "ap-availability", "ap-health"]


def norm_mac(m):
    return re.sub(r"[^0-9a-f]", "", str(m or "").lower())


SINCE = None   # "YYYY-MM-DD": skip older day folders (set by pipeline.py to save time)


def load_json_files(kind):
    for f in sorted(glob.glob(str(MIST / kind / "*" / "*.json"))):
        if SINCE and Path(f).parent.name < SINCE:
            continue
        try:
            yield json.load(open(f))
        except Exception as ex:
            print(f"  skipping unreadable {f}: {ex}")


# ---------------------------------------------------------------- SLE table

NO_FILL = {"throughput"}   # Mist often reports no APs for throughput; don't assume 100%


def load_sle(site_filter, fill=True):
    rows = []
    collected = []   # (site, hour, metric) that were actually fetched for that building-hour
    for d in load_json_files("sle"):
        site = d.get("site_name") or ""
        if site_filter and not any(w in site.lower() for w in site_filter):
            continue
        hour = pd.to_datetime(d["start"], unit="s", utc=True)
        for metric, e in (d.get("metrics") or {}).items():
            ia = e.get("impacted-aps") or {}
            if isinstance(ia.get("aps"), list):
                collected.append((site, hour, metric))
            for ap in ia.get("aps") or []:
                rows.append({"site": site, "hour": hour,
                             "ap_mac": norm_mac(ap.get("ap_mac")),
                             "ap_name": ap.get("name"), "metric": metric,
                             "degraded": ap.get("degraded") or 0,
                             "total": ap.get("total") or 0})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No SLE data found. Run mist_collect.py hourly first.")
    df = df.drop_duplicates(["ap_mac", "hour", "metric"], keep="last")
    df["sle"] = (1 - df["degraded"] / df["total"]).where(df["total"] > 0)

    keys = ["site", "ap_mac", "hour"]
    wide = df.pivot_table(index=keys, columns="metric", values="sle", aggfunc="mean")
    metrics = [m for m in METRIC_ORDER if m in wide.columns] + \
              [m for m in wide.columns if m not in METRIC_ORDER]
    wide = wide[metrics]

    # Mist's impacted-aps lists only APs with SOME degradation. An AP that was active that
    # hour (listed for another metric) but missing for this one had zero degradation: 100%.
    if fill:
        col = pd.DataFrame(collected, columns=["site", "hour", "metric"]).drop_duplicates()
        col["ok"] = True
        got = col.pivot_table(index=["site", "hour"], columns="metric", values="ok",
                              aggfunc="any", fill_value=False)
        idx = wide.index.droplevel("ap_mac")
        filled = 0
        for m in metrics:
            if m in NO_FILL or m not in got.columns:
                continue
            was_fetched = got[m].reindex(idx).fillna(False).astype(bool).values
            mask = wide[m].isna().values & was_fetched
            filled += int(mask.sum())
            wide.loc[mask, m] = 1.0
        print(f"Filled {filled:,} AP-hour values as 100% (AP active, not listed as degraded).")

    # Load: coverage "total" is user-minutes; fall back to the largest total of any metric.
    cov = df[df.metric == "coverage"].groupby(keys)["total"].max()
    anyt = df.groupby(keys)["total"].max()
    wide["user_minutes"] = cov.reindex(wide.index).fillna(anyt.reindex(wide.index))
    wide["est_clients"] = wide["user_minutes"] / 60
    wide = wide.reset_index()
    names = df.dropna(subset=["ap_name"]).groupby("ap_mac")["ap_name"].last()
    wide["ap_name"] = wide["ap_mac"].map(names)
    return wide, metrics


# ---------------------------------------------------------------- incidents

def load_incidents():
    rows, ev_types, al_types = [], {}, {}
    pat = re.compile(INCIDENT_PATTERN, re.I)

    for batch in load_json_files("device_events"):
        for e in batch or []:
            if e.get("device_type") not in (None, "ap"):
                continue
            t = str(e.get("type") or "UNKNOWN")
            ev_types[t] = ev_types.get(t, 0) + 1
            if pat.search(t) and e.get("timestamp"):
                rows.append({"ap_mac": norm_mac(e.get("mac") or e.get("ap")),
                             "ts": e["timestamp"], "type": t, "source": "event"})

    for batch in load_json_files("alarms"):
        for a in batch or []:
            t = str(a.get("type") or "UNKNOWN")
            macs = a.get("aps") or a.get("macs") or ([a["mac"]] if a.get("mac") else [])
            if not macs:
                continue
            al_types[t] = al_types.get(t, 0) + 1
            ts = a.get("timestamp") or a.get("last_seen")
            for m in macs:
                rows.append({"ap_mac": norm_mac(m), "ts": ts,
                             "type": "alarm:" + t, "source": "alarm"})

    inc = pd.DataFrame(rows, columns=["ap_mac", "ts", "type", "source"])
    if not inc.empty:
        ts = pd.to_numeric(inc["ts"], errors="coerce")
        ts = ts.where(ts < 1e11, ts / 1000)  # ms -> s if needed
        inc["hour"] = pd.to_datetime(ts, unit="s", utc=True).dt.floor("h")
        inc = inc.dropna(subset=["hour"]).drop_duplicates(["ap_mac", "ts", "type"])
    return inc, ev_types, al_types


def print_types(title, counts, pat=None):
    print(f"\n{title}")
    if not counts:
        print("  (none)")
        return
    for t, n in sorted(counts.items(), key=lambda x: -x[1])[:40]:
        mark = ""
        if pat is not None:
            mark = "  <- counted as incident" if re.search(pat, t, re.I) else ""
        print(f"  {n:7d}  {t}{mark}")


# ---------------------------------------------------------------- analysis

def add_incidents(table, inc):
    keys = ["ap_mac", "hour"]
    if inc.empty:
        table["incident_count"] = 0
        table["incident_types"] = ""
    else:
        g = inc.groupby(keys).agg(incident_count=("type", "size"),
                                  incident_types=("type", lambda s: ";".join(sorted(set(s)))))
        known = table[["site", "ap_mac", "ap_name"]].drop_duplicates("ap_mac")
        g = g.reset_index().merge(known, on="ap_mac", how="inner")  # only APs we have SLE for
        table = table.merge(g, on=["site", "ap_mac", "ap_name", "hour"], how="outer")
        table["incident_count"] = table["incident_count"].fillna(0).astype(int)
        table["incident_types"] = table["incident_types"].fillna("")
    table["in_incident"] = table["incident_count"] > 0
    return table.sort_values(["site", "ap_mac", "hour"]).reset_index(drop=True)


def q1(table, metrics):
    """SLE during incident hours vs the same AP's normal for that hour of day."""
    t = table.copy()
    t["hod"] = t["hour"].dt.tz_convert(TZ).dt.hour
    normal = t[~t.in_incident]
    by_hod = normal.groupby(["ap_mac", "hod"])[metrics].median()
    by_ap = normal.groupby("ap_mac")[metrics].median()
    base = by_hod.reindex(pd.MultiIndex.from_frame(t[["ap_mac", "hod"]])).reset_index(drop=True)
    base = base.fillna(by_ap.reindex(t["ap_mac"]).reset_index(drop=True))
    for m in metrics:
        t[f"d_{m}"] = t[m] - base[m]
    dcols = [f"d_{m}" for m in metrics]

    # Average change during incident hours, overall and per incident type
    inc_rows = t[t.in_incident].copy()
    inc_rows["type"] = inc_rows["incident_types"].str.split(";")
    inc_rows = inc_rows.explode("type")
    overall = inc_rows.drop_duplicates(["ap_mac", "hour"]).assign(type="ANY INCIDENT")
    ref = t[~t.in_incident].assign(type="(reference) no incident")
    both = pd.concat([overall, inc_rows, ref])
    summary = both.groupby("type")[dcols].mean().mul(100).round(1)
    summary.columns = metrics
    summary.insert(0, "ap_hours", both.groupby("type").size())
    summary = summary.sort_values("ap_hours", ascending=False)

    # Before / during / after: hours relative to incident start
    t = t.sort_values(["ap_mac", "hour"])
    prev = t.groupby("ap_mac")["in_incident"].shift(1, fill_value=False)
    onsets = t.loc[t.in_incident & ~prev, ["ap_mac", "hour"]]
    idx = t.set_index(["ap_mac", "hour"])[dcols]
    frames = []
    for k in range(-3, 4):
        look = pd.MultiIndex.from_arrays([onsets.ap_mac, onsets.hour + pd.Timedelta(hours=k)])
        frames.append(idx.reindex(look).mean().rename(f"{k:+d}h"))
    timeline = pd.DataFrame(frames).mul(100).round(1)
    timeline.columns = metrics
    timeline.index.name = "hours from incident start"
    return summary, timeline, len(onsets)


def q2(table, metrics, crowded_q):
    site_hours = table.groupby("site")["hour"].nunique()
    g = table.groupby(["site", "ap_mac"])
    ap = pd.DataFrame({
        "ap_name": g["ap_name"].last(),
        "peak_clients_p95": g["est_clients"].quantile(0.95),
        "client_hours": g["user_minutes"].sum() / 60,
        "incidents": g["incident_count"].sum(),
        "incident_hours": g["in_incident"].sum(),
        "top_incident_type": g["incident_types"].agg(
            lambda s: pd.Series([x for v in s for x in v.split(";") if x]).mode().iat[0]
            if any(s) else ""),
    }).reset_index()
    weeks = ap["site"].map(site_hours) / 168
    ap["incidents_per_week"] = (ap["incidents"] / weeks).round(2)
    ap["incidents_per_1000_client_hours"] = (
        ap["incidents"] / ap["client_hours"].where(ap["client_hours"] > 0) * 1000).round(2)

    # SLE during each AP's own busy hours (top quarter of its hours by load)
    t = table.copy()
    t["busy_cut"] = t.groupby("ap_mac")["est_clients"].transform(lambda s: s.quantile(0.75))
    busy = t[t.est_clients >= t.busy_cut].groupby("ap_mac")[metrics].mean().mul(100).round(1)
    busy.columns = [f"busy_{m}" for m in metrics]
    ap = ap.merge(busy, left_on="ap_mac", right_index=True, how="left")

    inv_files = sorted(glob.glob(str(MIST / "inventory" / "aps_*.csv")))
    if inv_files:
        inv = pd.read_csv(inv_files[-1])
        inv["ap_mac"] = inv["ap_mac"].map(norm_mac)
        cols = [c for c in ["model", "firmware", "switch_name", "switch_port"] if c in inv]
        ap = ap.merge(inv[["ap_mac"] + cols].drop_duplicates("ap_mac"), on="ap_mac", how="left")

    cut = ap["peak_clients_p95"].quantile(crowded_q)
    ap["crowded"] = ap["peak_clients_p95"] >= cut
    ap = ap.sort_values(["crowded", "incidents_per_week", "incidents_per_1000_client_hours"],
                        ascending=[False, False, False])
    return ap, cut


# ---------------------------------------------------------------- main

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--sites", help="comma-separated site-name substrings")
    pa.add_argument("--no-fill", action="store_true",
                    help="don't treat unlisted (non-degraded) AP-hours as 100%%")
    pa.add_argument("--crowded", type=float, default=0.8,
                    help="quantile of peak load that counts as crowded (default 0.8 = top 20%%)")
    args = pa.parse_args()
    filt = [w.strip().lower() for w in (args.sites or "").split(",") if w.strip()]

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    OUT.mkdir(parents=True, exist_ok=True)

    table, metrics = load_sle(filt, fill=not args.no_fill)
    inc, ev_types, al_types = load_incidents()
    print_types("AP device event types seen (top 40):", ev_types, INCIDENT_PATTERN)
    print_types("Alarm types tied to APs:", al_types)

    table = add_incidents(table, inc)
    table.to_csv(OUT / "ap_hour_table.csv", index=False)
    span = f"{table.hour.min():%Y-%m-%d %H:%M} to {table.hour.max():%Y-%m-%d %H:%M} UTC"
    print(f"\nTable: {table.ap_mac.nunique()} APs, {table.site.nunique()} sites, "
          f"{table.hour.nunique()} hours ({span}), "
          f"{int(table.in_incident.sum())} AP-hours with incidents")

    summary, timeline, n_onsets = q1(table, metrics)
    summary.to_csv(OUT / "q1_sle_during_incidents.csv")
    timeline.to_csv(OUT / "q1_sle_timeline.csv")
    print("\nQ1. SLE change during incident hours, in percentage points vs that AP's "
          "normal at the same hour of day (negative = worse):")
    print(summary.head(15).to_string())
    print(f"\nQ1. Before/during/after ({n_onsets} incident starts), points vs normal:")
    print(timeline.to_string())

    ap, cut = q2(table, metrics, args.crowded)
    ap.to_csv(OUT / "q2_ap_ranking.csv", index=False)
    crowded = ap[ap.crowded]
    print(f"\nQ2. Crowded = peak load >= {cut:.1f} est. clients (95th pct of hourly load). "
          f"{len(crowded)} crowded APs. Top 20 by incidents per week:")
    show = ["site", "ap_name", "peak_clients_p95", "incidents", "incidents_per_week",
            "incidents_per_1000_client_hours", "top_incident_type"] + \
           [c for c in ["model", "switch_name"] if c in ap]
    print(crowded[show].head(20).to_string(index=False))
    for col in ["model", "firmware", "switch_name"]:
        if col in crowded:
            top = crowded.head(20)[col].value_counts().head(5)
            if len(top):
                print(f"\n  Top-20 problem APs by {col}:\n" +
                      "\n".join(f"    {n:3d}  {v}" for v, n in top.items()))

    print(f"\nSaved CSVs to {OUT}")


if __name__ == "__main__":
    main()
