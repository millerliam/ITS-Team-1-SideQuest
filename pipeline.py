#!/usr/bin/env python3
"""
pipeline.py - Wi-Fi health pipeline for Juniper Mist.

  python3 pipeline.py status     # what data is on disk, latest report, is a run going
  python3 pipeline.py collect    # fetch every missing hour in the lookback window (self-healing)
  python3 pipeline.py report     # weekly switch + AP ranking, switch-wide events, alerts
  python3 pipeline.py features   # ML-ready AP-hour table + scores for simple alert rules
  python3 pipeline.py run        # collect, report, features: what the daily schedule runs

Settings live in pipeline_config.json; credentials in config.sh (environment variables).
See README.md.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "pipeline_config.json"
DEFAULTS = {
    "sites": "ALL", "metrics": None, "collect_summaries": False, "collect_lookback_hours": 168,
    "incident_event_pattern": "DISCONNECT|RESTART|REBOOT|CRASH|OFFLINE|UNREACHABLE|DOWN",
    "report_days": 7, "crowded_quantile": 0.8,
    "alerts": {"ap_incidents_24h": 3, "switch_wide_min_aps": 3, "switch_incidents_per_week": 50},
    "webhook_url": "", "feature_days": 28, "label_horizon_hours": 24,
}


def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.load(open(CONFIG)))
    cfg["alerts"] = {**DEFAULTS["alerts"], **cfg.get("alerts", {})}
    return cfg


CFG = load_config()
# These modules read settings from the environment when imported.
if CFG.get("metrics"):
    os.environ["MIST_METRICS"] = ",".join(CFG["metrics"])
os.environ["INCIDENT_PATTERN"] = CFG["incident_event_pattern"]
sys.path.insert(0, str(HERE))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

import analyze as an        # noqa: E402

DATA = an.DATA
TZ = an.TZ
REPORTS = DATA / "reports"
ML = DATA / "ml"
LOCK = DATA / ".pipeline.lock"


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def site_filter():
    s = CFG["sites"]
    if s == "ALL" or not s:
        return []
    return [w.strip().lower() for w in (s if isinstance(s, list) else s.split(",")) if w.strip()]


# ------------------------------------------------------------------ lock

def acquire_lock():
    DATA.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().strip())
            os.kill(pid, 0)
            sys.exit(f"Another pipeline run is in progress (pid {pid}). If not, delete {LOCK}.")
        except (ValueError, ProcessLookupError, PermissionError):
            pass  # stale lock
    LOCK.write_text(str(os.getpid()))


def release_lock():
    try:
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
    except OSError:
        pass


# ------------------------------------------------------------------ status

def cmd_status():
    sle = sorted(an.MIST.glob("sle/*/*.json"))
    days = sorted({p.parent.name for p in sle})
    sites = {p.name.split("_")[1] for p in sle[-5000:]}
    ev = sorted(an.MIST.glob("device_events/*/*.json"))
    inv = sorted(an.MIST.glob("inventory/aps_*.csv"))
    reps = sorted(REPORTS.glob("*/weekly_report.xlsx"))
    print(f"Data folder:        {DATA}")
    print(f"SLE files:          {len(sle):,}  ({days[0]} to {days[-1]})" if sle else "SLE files: none")
    print(f"Buildings (recent): {len(sites)}")
    print(f"Latest events hour: {ev[-1].stem.split('_')[-1]} UTC" if ev else "Events: none")
    print(f"Latest inventory:   {inv[-1].name}" if inv else "Inventory: none")
    print(f"Latest report:      {reps[-1].parent.name}" if reps else "Reports: none yet")
    print(f"ML features:        {'yes' if (ML / 'ap_hour_features.csv.gz').exists() else 'not built yet'}")
    print(f"Run in progress:    {'yes (pid ' + LOCK.read_text().strip() + ')' if LOCK.exists() else 'no'}")


# ------------------------------------------------------------------ collect

def cmd_collect():
    import mist_collect as mc
    m = mc.Mist()
    org = m.org_id()
    s = CFG["sites"]
    sites = m.sites(org, None if s == "ALL" else (",".join(s) if isinstance(s, list) else s))
    log(f"collect: {len(sites)} buildings, lookback {CFG['collect_lookback_hours']} h "
        f"(hours already on disk are skipped)")

    today = f"{datetime.now(timezone.utc):%Y-%m-%d}"
    if not (an.MIST / "inventory" / f"aps_{today}.csv").exists():
        mc.cmd_inventory(m, org, sites)

    parts = ("summary", "impacted-aps") if CFG["collect_summaries"] else ("impacted-aps",)
    mc.cmd_hourly(m, org, sites, CFG["collect_lookback_hours"], parts=parts)


# ------------------------------------------------------------------ shared loading

def load_window(days):
    """AP-hour table (healthy hours filled as 100%) with incidents, for the last `days` days."""
    since = datetime.now(timezone.utc) - timedelta(days=days + 1)
    an.SINCE = f"{since:%Y-%m-%d}"
    table, metrics = an.load_sle(site_filter(), fill=True)
    cut = table.hour.max() - timedelta(days=days)
    table = table[table.hour > cut].copy()
    inc, ev_types, _ = an.load_incidents()
    if not inc.empty:
        inc = inc[inc.hour > cut]
    table = an.add_incidents(table, inc)
    return table, metrics


def latest_inventory():
    files = sorted(an.MIST.glob("inventory/aps_*.csv"))
    if not files:
        return pd.DataFrame(columns=["ap_mac", "switch_name", "switch_port", "model", "firmware"])
    inv = pd.read_csv(files[-1])
    inv["ap_mac"] = inv["ap_mac"].map(an.norm_mac)
    return inv.drop_duplicates("ap_mac")


# ------------------------------------------------------------------ report

def switch_tables(table, ap):
    sw = ap.set_index("ap_mac")["switch_name"] if "switch_name" in ap else pd.Series(dtype=str)
    inc = table[table.incident_count > 0].assign(switch=lambda d: d.ap_mac.map(sw))
    per_hour = inc.groupby(["switch", "hour"]).ap_mac.nunique().rename("aps").reset_index()
    total = len(ap) and ap.incidents.sum()
    S = ap.groupby("switch_name").agg(
        building=("site", "first"), aps=("ap_mac", "size"),
        aps_with_incidents=("incidents", lambda s: int((s > 0).sum())),
        incidents=("incidents", "sum"), crowded_aps=("crowded", "sum"))
    wide = per_hour[per_hour.aps >= CFG["alerts"]["switch_wide_min_aps"]]
    W = wide.groupby("switch").agg(switch_wide_hours=("hour", "size"), most_aps_at_once=("aps", "max"))
    S = S.join(W).fillna({"switch_wide_hours": 0, "most_aps_at_once": 0})
    S["share_of_incidents_pct"] = (S.incidents / max(total, 1) * 100).round(1)
    S = S[S.incidents > 0].sort_values("incidents", ascending=False).reset_index()
    wide = wide.assign(building=lambda d: d.switch.map(ap.groupby("switch_name").site.first()),
                       aps_on_switch=lambda d: d.switch.map(ap.groupby("switch_name").size()))
    return S, wide.sort_values(["aps", "hour"], ascending=[False, True])


def build_alerts(table, ap, S, wide):
    a = CFG["alerts"]
    out = []
    last24 = table[table.hour > table.hour.max() - timedelta(hours=24)]
    c24 = last24.groupby(["site", "ap_name"]).incident_count.sum()
    for (site, name), n in c24[c24 >= a["ap_incidents_24h"]].sort_values(ascending=False).items():
        out.append(("AP", "high" if n >= 2 * a["ap_incidents_24h"] else "medium", site, name,
                    f"{int(n)} incidents in the last 24 hours"))
    recent = wide[wide.hour > table.hour.max() - timedelta(hours=24)]
    for r in recent.itertuples():
        out.append(("Switch", "high", r.building, r.switch,
                    f"{r.aps} of {r.aps_on_switch} APs had incidents in the same hour "
                    f"({r.hour.tz_convert(TZ):%a %b %d %H:00})"))
    weeks = CFG["report_days"] / 7
    for r in S[S.incidents / weeks >= a["switch_incidents_per_week"]].itertuples():
        out.append(("Switch", "medium", r.building, r.switch_name,
                    f"{int(r.incidents)} incidents over {CFG['report_days']} days "
                    f"({r.share_of_incidents_pct}% of all)"))
    return pd.DataFrame(out, columns=["level", "severity", "building", "device", "message"])


def write_xlsx(path, sheets, notes):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    hf, hfill = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3864")
    bf = Font(name="Arial", size=10)
    for name, df in sheets:
        ws = wb.create_sheet(name[:31])
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(1, j, col.replace("_", " ").capitalize())
            c.font, c.fill = hf, hfill
            c.alignment = Alignment(wrap_text=True, vertical="center")
            width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
            ws.column_dimensions[get_column_letter(j)].width = min(max(width, 10), 45)
        for i, row in enumerate(df.itertuples(index=False), 2):
            for j, v in enumerate(row, 1):
                if isinstance(v, float) and np.isnan(v):
                    v = None
                elif isinstance(v, (np.integer,)):
                    v = int(v)
                elif isinstance(v, (np.floating,)):
                    v = round(float(v), 2)
                elif isinstance(v, (np.bool_, bool)):
                    v = "Yes" if v else "No"
                elif isinstance(v, pd.Timestamp):
                    v = v.tz_convert(TZ).strftime("%Y-%m-%d %H:%M") if v.tzinfo else str(v)
                ws.cell(i, j, v).font = bf
        ws.row_dimensions[1].height = 30
        ws.freeze_panes = "A2"
    ws = wb.create_sheet("Notes")
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 28, 100
    for i, (k, v) in enumerate(notes, 1):
        ws.cell(i, 1, k).font = Font(name="Arial", bold=True, size=10)
        c = ws.cell(i, 2, v)
        c.font, c.alignment = bf, Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def post_webhook(text):
    url = CFG.get("webhook_url")
    if not url:
        return
    try:
        import requests
        requests.post(url, json={"text": text}, timeout=20).raise_for_status()
        log("alerts posted to webhook")
    except Exception as ex:
        log(f"webhook failed: {ex}")


def cmd_report():
    days = CFG["report_days"]
    table, metrics = load_window(days)
    ap, crowd_cut = an.q2(table, metrics, CFG["crowded_quantile"])
    S, wide = switch_tables(table, ap)
    alerts = build_alerts(table, ap, S, wide)

    start, end = table.hour.min().tz_convert(TZ), table.hour.max().tz_convert(TZ)
    out = REPORTS / f"{datetime.now():%Y-%m-%d}"
    out.mkdir(parents=True, exist_ok=True)

    problem = ap[ap.incidents_per_week >= 3].copy()
    keep = [c for c in ["site", "ap_name", "switch_name", "switch_port", "incidents",
                        "incidents_per_week", "incidents_per_1000_client_hours",
                        "top_incident_type", "crowded", "peak_clients_p95", "busy_coverage",
                        "busy_time-to-connect", "model", "firmware"] if c in problem]
    wide_out = wide.assign(hour=wide.hour)[["switch", "building", "hour", "aps", "aps_on_switch"]]
    total, n_aps = int(ap.incidents.sum()), len(ap)
    top5 = S.head(5).share_of_incidents_pct.sum() if len(S) else 0

    summary = [
        ("Period", f"{start:%a %b %d %H:00} to {end:%a %b %d %H:00} (Boston time), "
                   f"{table.site.nunique()} buildings, {n_aps:,} APs"),
        ("Incidents", f"{total:,} incidents on {int((ap.incidents > 0).sum()):,} APs "
                      f"({(ap.incidents > 0).mean() * 100:.0f}% of APs)"),
        ("Concentration", f"Top 5 switches = {top5:.0f}% of incidents"),
        ("Worst switch", f"{S.iloc[0].switch_name} ({S.iloc[0].building}): "
                         f"{int(S.iloc[0].incidents)} incidents, {int(S.iloc[0].aps_with_incidents)} "
                         f"of {int(S.iloc[0].aps)} APs" if len(S) else "none"),
        ("Alerts", f"{len(alerts)} ({(alerts.severity == 'high').sum()} high)"),
    ]
    notes = summary + [
        ("", ""),
        ("Incident", "Mist AP event matching: " + CFG["incident_event_pattern"] + ", or a Mist alarm tied to the AP."),
        ("Crowded AP", f"Top {round((1 - CFG['crowded_quantile']) * 100)}% of APs by peak load "
                       f"(95th percentile hourly clients >= {crowd_cut:.1f})."),
        ("Switch-wide event", f"An hour when {CFG['alerts']['switch_wide_min_aps']}+ APs on one switch had incidents."),
        ("Problem APs", "APs with 3+ incidents per week."),
        ("Alert rules", json.dumps(CFG["alerts"])),
        ("Generated", f"{datetime.now():%Y-%m-%d %H:%M} by pipeline.py"),
    ]
    write_xlsx(out / "weekly_report.xlsx", [
        ("Alerts", alerts),
        ("Switches", S),
        ("Problem APs", problem[keep]),
        ("Switch-wide events", wide_out),
        ("All APs", ap),
    ], notes)
    alerts.to_csv(out / "alerts.csv", index=False)
    S.to_csv(out / "switches.csv", index=False)
    ap.to_csv(out / "aps.csv", index=False)

    lines = [f"# Wi-Fi weekly report {datetime.now():%Y-%m-%d}", ""] + \
            [f"- **{k}:** {v}" for k, v in summary] + ["", "## Top switches", ""] + \
            [f"{i + 1}. {r.switch_name} ({r.building}): {int(r.incidents)} incidents, "
             f"{int(r.aps_with_incidents)}/{int(r.aps)} APs, {r.share_of_incidents_pct}%"
             for i, r in enumerate(S.head(5).itertuples())] + ["", "## Alerts", ""] + \
            ([f"- [{r.severity}] {r.level} {r.device} ({r.building}): {r.message}"
              for r in alerts.itertuples()] or ["- none"])
    (out / "summary.md").write_text("\n".join(lines))
    log(f"report written to {out}")
    print("\n".join(lines[:12 + min(len(S), 5)]))
    if len(alerts):
        post_webhook("\n".join(lines))


# ------------------------------------------------------------------ ML features

def cmd_features():
    H = CFG["label_horizon_hours"]
    table, metrics = load_window(CFG["feature_days"])
    inv = latest_inventory()
    hours = pd.date_range(table.hour.min(), table.hour.max(), freq="h")

    M = table.pivot_table(index="ap_mac", columns="hour", values="incident_count",
                          aggfunc="sum").reindex(columns=hours).fillna(0)
    arr = M.values
    c = np.concatenate([np.zeros((arr.shape[0], 1)), np.cumsum(arr, axis=1)], axis=1)
    T = arr.shape[1]

    def past(k):   # incidents in the k hours ending with this hour
        idx = np.arange(1, T + 1)
        return c[:, idx] - c[:, np.maximum(idx - k, 0)]

    fut = np.full(arr.shape, np.nan)   # incidents in the next H hours (the label)
    ok = np.arange(T) + H <= T - 1
    fut[:, ok] = c[:, np.arange(T)[ok] + 1 + H] - c[:, np.arange(T)[ok] + 1]

    feats = {"inc_past_6h": past(6), "inc_past_24h": past(24), "inc_past_168h": past(168),
             "inc_next_h": fut}
    sw = inv.set_index("ap_mac")["switch_name"].reindex(M.index)
    p24 = pd.DataFrame(feats["inc_past_24h"], index=M.index)
    sw_sum = p24.groupby(sw.fillna("unknown").values).transform("sum").values
    feats["switch_other_inc_24h"] = sw_sum - feats["inc_past_24h"]

    # wide (AP x hour) matrices -> one long table, same layout on any pandas version
    long = pd.DataFrame({"ap_mac": np.repeat(M.index.values, T),
                         "hour": np.tile(hours.values, len(M.index))})
    long["hour"] = pd.to_datetime(long["hour"], utc=True)
    for name, v in feats.items():
        long[name] = np.asarray(v, dtype=float).reshape(-1)

    df = table.merge(long, on=["ap_mac", "hour"], how="left")
    local = df.hour.dt.tz_convert(TZ)
    df["hour_of_day"], df["day_of_week"] = local.dt.hour, local.dt.dayofweek
    df = df.merge(inv[[c for c in ["ap_mac", "switch_name", "model", "firmware", "map_id"]
                       if c in inv]], on="ap_mac", how="left")
    df[f"label_incident_next_{H}h"] = (df["inc_next_h"] > 0).astype("float").where(df["inc_next_h"].notna())
    df = df.drop(columns=["inc_next_h", "in_incident", "incident_types"])

    ML.mkdir(parents=True, exist_ok=True)
    df.to_csv(ML / "ap_hour_features.csv.gz", index=False)

    lab = f"label_incident_next_{H}h"
    known = df[df[lab].notna()]
    base = known[lab].mean()
    rules = {"had 1+ incident in past 24h": known.inc_past_24h >= 1,
             "had 3+ incidents in past 7 days": known.inc_past_168h >= 3,
             "another AP on same switch had incident in past 24h": known.switch_other_inc_24h >= 1}
    scores = {"rows_with_label": len(known), "base_rate": round(base, 4), "rules": {}}
    print(f"\nML table: {len(df):,} AP-hours, {df.ap_mac.nunique():,} APs, label = incident in next {H}h "
          f"(true for {base * 100:.1f}% of rows).")
    print(f"{'baseline rule':52} {'precision':>9} {'recall':>7} {'APs flagged':>12}")
    for name, pred in rules.items():
        tp = (pred & (known[lab] == 1)).sum()
        prec = tp / max(pred.sum(), 1)
        rec = tp / max((known[lab] == 1).sum(), 1)
        distinct = pred.groupby(known.ap_mac).any().sum()   # APs flagged at least once
        avg_flagged = pred.sum() / max(known.hour.nunique(), 1)   # APs flagged at a typical moment
        scores["rules"][name] = {"precision": round(prec, 3), "recall": round(rec, 3),
                                 "avg_aps_flagged_at_once": round(avg_flagged, 1),
                                 "distinct_aps_flagged": int(distinct)}
        print(f"{name:52} {prec:9.2f} {rec:7.2f} {avg_flagged:12.1f}")
    print("precision = share of flags followed by a real incident; recall = share of incidents "
          "that were flagged beforehand.")
    json.dump(scores, open(ML / "baseline_scores.json", "w"), indent=2)
    log(f"features written to {ML}  (a model should beat these rules on precision and recall)")


# ------------------------------------------------------------------ main

def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("step", choices=["status", "collect", "report", "features", "run"])
    args = pa.parse_args()
    if args.step == "status":
        return cmd_status()
    acquire_lock()
    t0 = time.time()
    try:
        steps = ["collect", "report", "features"] if args.step == "run" else [args.step]
        for st in steps:
            log(f"=== {st} ===")
            try:
                {"collect": cmd_collect, "report": cmd_report, "features": cmd_features}[st]()
            except SystemExit:
                raise
            except Exception as ex:
                log(f"{st} FAILED: {ex.__class__.__name__}: {ex}")
                if args.step != "run":
                    raise
    finally:
        release_lock()
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
