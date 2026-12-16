#!/usr/bin/env python3
"""
ml_pipeline.py - daily Wi-Fi outage ML pipeline (Juniper Mist).

  python3 ml_pipeline.py run              # the daily job: collect, label, score, train, predict, report
  python3 ml_pipeline.py run --no-collect # same, using data already on disk
  python3 ml_pipeline.py status           # registry, latest report, performance so far

Each daily run:
  1. COLLECT   latest device events + alarms for the whole org (cheap: via one small building)
  2. LABEL     mass outages -> planned / network-wide / switch rebooted / overnight / unexplained
  3. SCORE     every earlier prediction whose 24h window has passed, against what happened;
               results appended to ml/metrics_history.csv (the pipeline's track record)
  4. TRAIN     trained models compete with simple rules on held-out recent days; the best becomes
               the champion (ML takes over automatically once it beats the rules)
  5. PREDICT   ranked outage-risk list for the next 24h, plus the WATCH LIST
               (APs with a port drop / restart / incident in the past 24h)
  6. REVIEW LISTS
               AP review tracker (repeat failures, flapping, restarting; new/ongoing/returned/cleared),
               switch port groups, building groups (shared upstream), poor user experience, data health
  7. REPORT    ml/dashboard.html : the daily dashboard (urgent checks, building groups, poor experience,
               predicted degradation risk, and more) - open in any browser
               ml/daily/<date>/ : daily_report.xlsx (a tab per list), summary.md, CSVs
               ml/registry.json : champion method, features, scores, list sizes

Settings: ml_config.json (created with defaults on first run). Credentials: config.sh.
Uses mist_collect.py, planned_events.py, outage_forecast.py and analyze.py in this folder.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as an  # noqa: E402
import pipeline_modules as pm  # noqa: E402
import dashboard  # noqa: E402

CONFIG = HERE / "ml_config.json"
DEFAULTS = {
    "collect_lookback_hours": 48,
    "collect_events_via_site": "Hillel",
    "collect_service_levels_for_all_sites": False,   # True keeps the flags fresh (about 14,000 API calls/day, ~3 h)
    # only the service-level metrics the pipeline uses (user counts come from coverage)
    "collect_metrics": ["coverage", "roaming", "time-to-connect", "capacity"],
    "exclude_planned": True,
    "keep_overnight": False,
    "exclude_dates": ["2026-11-25:2026-11-29"],
    "top": 50,
    "days_of_history": 60,
    "rules": pm.DEFAULT_RULES,
    "urgent_days": 14,
    "urgent_min_outages": 3,
    "incident_new_problem_users": 1,
    "incident_users_list_min": 2,
    "new_quiet_days": 14,
}
ML = an.DATA / "ml"
PRED = an.DATA / "predictions"
TZ = "America/New_York"


def cfg():
    c = dict(DEFAULTS)
    if CONFIG.exists():
        c.update(json.load(open(CONFIG)))
    c["rules"] = {**pm.DEFAULT_RULES, **c.get("rules", {})}
    json.dump(c, open(CONFIG, "w"), indent=2)
    return c


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def run(cmd, check=True, env=None):
    log("$ " + " ".join(cmd))
    r = subprocess.run([sys.executable] + cmd, cwd=HERE, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"step failed: {' '.join(cmd)}")
    return r.returncode


def forecast_flags(c):
    f = []
    if c["exclude_planned"]:
        f.append("--exclude-planned")
        if c["keep_overnight"]:
            f.append("--keep-overnight")
    for rng in c.get("exclude_dates") or []:
        f += ["--exclude-dates", rng]
        break   # outage_forecast takes one range
    return f


# ------------------------------------------------------------------ steps

def step_collect(c):
    env = dict(os.environ, MIST_METRICS=",".join(c.get("collect_metrics") or DEFAULTS["collect_metrics"]))
    # events and alarms for every AP (org-wide), plus service levels for one small building
    run(["mist_collect.py", "hourly", "--hours", str(c["collect_lookback_hours"]), "--no-summary",
         "--sites", c["collect_events_via_site"]], env=env)
    if c["collect_service_levels_for_all_sites"]:
        log("collecting service levels for every building (4 metrics, no summaries; this takes a few hours)...")
        run(["mist_collect.py", "hourly", "--hours", str(c["collect_lookback_hours"]), "--no-summary"],
            check=False, env=env)


def step_label():
    run(["planned_events.py"])


def data_end():
    hrs = []
    for f in glob.glob(str(an.MIST / "device_events" / "*" / "device_events_*.json")):
        m = re.search(r"_(\d{8}T\d{4})\.json$", f)
        if m:
            hrs.append(datetime.strptime(m.group(1), "%Y%m%dT%H%M").replace(tzinfo=timezone.utc))
    return max(hrs) if hrs else None


def step_score(c):
    end = data_end()
    hist_f = ML / "metrics_history.csv"
    hist = pd.read_csv(hist_f) if hist_f.exists() else pd.DataFrame()
    done = set(hist.prediction) if len(hist) else set()
    new = []
    for p in sorted(PRED.glob("outage_pred_*.csv")):
        if p.stem.endswith(("_scored", "_summary")) or p.name in done:
            continue
        pred = pd.read_csv(p, nrows=1)
        we = pd.Timestamp(pred.window_end_utc.iloc[0])
        if end is None or we > pd.Timestamp(end) + pd.Timedelta(hours=1):
            log(f"not scored yet (window ends {we.tz_convert(TZ):%a %b %d %H:00}): {p.name}")
            continue
        flags = ["--exclude-planned"] if c["exclude_planned"] else []
        if run(["outage_forecast.py", "score", "--pred", str(p), "--top", str(c["top"])] + flags, check=False):
            continue
        summ = p.with_name(p.stem + "_scored_summary.csv")
        meta_f = p.with_suffix(".json")
        meta = json.load(open(meta_f)) if meta_f.exists() else {}
        row = {"prediction": p.name, "window_start_utc": pred.window_start_utc.iloc[0],
               "window_end_utc": pred.window_end_utc.iloc[0], "method": meta.get("model", "?"),
               "scored_at": datetime.now().isoformat(timespec="minutes")}
        if summ.exists():
            S = pd.read_csv(summ)
            for r in S.itertuples():
                key = re.sub(r"[^a-z0-9]+", "_", r.list.lower()).strip("_")
                row[f"{key}_caught"] = r.had_outage
                row[f"{key}_share"] = round(r.share_of_outages_caught, 3)
        else:
            row["note"] = "no outages in window"
        new.append(row)
    if new:
        hist = pd.concat([hist, pd.DataFrame(new)], ignore_index=True)
        ML.mkdir(parents=True, exist_ok=True)
        hist.to_csv(hist_f, index=False)
        log(f"scored {len(new)} prediction(s); history in {hist_f}")
    return hist


def step_train_predict(c):
    before = set(PRED.glob("outage_pred_*.csv"))
    run(["outage_forecast.py", "predict", "--days", str(c["days_of_history"]), "--top", str(c["top"])]
        + forecast_flags(c))
    made = sorted(set(PRED.glob("outage_pred_*.csv")) - before)
    made = [p for p in made if not p.stem.endswith(("_scored", "_summary"))]
    if not made:   # same-minute rerun overwrote the file: use the newest prediction
        made = sorted((p for p in PRED.glob("outage_pred_*.csv") if not p.stem.endswith(("_scored", "_summary"))),
                      key=lambda p: p.stat().st_mtime)
    return made[-1] if made else None


def watch_list(hours=24):
    an.SINCE = f"{datetime.now(timezone.utc) - timedelta(days=3):%Y-%m-%d}"
    inc, _, _ = an.load_incidents()
    if inc.empty:
        return pd.DataFrame()
    end = inc.hour.max()
    w = inc[inc.hour > end - pd.Timedelta(hours=hours)].copy()
    w["ap_mac"] = w.ap_mac.map(an.norm_mac)
    w["port_drops"] = w.type.str.contains("AP_PORT_DOWN").astype(int)
    w["restarts"] = w.type.str.contains("AP_RESTARTED").astype(int)
    w["outages"] = w.type.str.contains("AP_DISCONNECTED|device_down").astype(int)
    g = w.groupby("ap_mac").agg(port_drops=("port_drops", "sum"), restarts=("restarts", "sum"),
                                outages=("outages", "sum"), incidents=("type", "size"),
                                last_seen=("hour", "max")).reset_index()
    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    if files:
        inv = pd.read_csv(files[-1])
        inv["ap_mac"] = inv.ap_mac.map(an.norm_mac)
        inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")
        for col in ["site_name", "ap_name", "switch_name", "switch_port"]:
            if col in inv:
                g[col] = g.ap_mac.map(inv[col])
    # leave out APs whose only trouble was inside a mass event (those are building/network issues)
    mf = an.DATA / "analysis" / "planned" / "mass_events.csv"
    if mf.exists() and "site_name" in g:
        m = pd.read_csv(mf)
        m["hour_utc"] = pd.to_datetime(m.hour_utc, utc=True)
        keys = set(zip(m.site, m.hour_utc))
        w["site"] = w.ap_mac.map(g.set_index("ap_mac")["site_name"])
        w["mass"] = [(s, h) in keys for s, h in zip(w.site, w.hour)]
        only_mass = w.groupby("ap_mac").mass.all()
        g = g[~g.ap_mac.map(only_mass).fillna(False)]
    g = g.sort_values(["port_drops", "restarts", "incidents"], ascending=False)
    g["last_seen"] = g.last_seen.dt.tz_convert(TZ).dt.strftime("%a %b %d %H:00")
    return g


def step_incident(c):
    """Test all incident models (incl. the combined ranking) and predict the next 24h."""
    log("incident forecast: testing models and predicting the next 24h...")
    before = set(PRED.glob("incident_pred_*.json"))
    cmd = ["incident_forecast.py", "--predict", "--days", str(c["days_of_history"]), "--top", str(c["top"]),
           "--new-problem-users", str(c["incident_new_problem_users"]),
           "--users-list-min", str(c["incident_users_list_min"]),
           "--quiet-days", str(c["new_quiet_days"])]
    for rng in c.get("exclude_dates") or []:
        cmd += ["--exclude-dates", rng]
        break
    if run(cmd, check=False):
        return pd.DataFrame(), pd.DataFrame(), {"note": "incident forecast failed - see log"}
    made = sorted(set(PRED.glob("incident_pred_*.json")) - before) or sorted(PRED.glob("incident_pred_*.json"),
                                                                             key=lambda p: p.stat().st_mtime)
    if not made:
        return pd.DataFrame(), pd.DataFrame(), {"note": "no incident prediction produced"}
    info = json.load(open(made[-1]))
    risk = pd.read_csv(info["prediction_file"]).head(200)
    newp = pd.read_csv(info["new_problem_file"]).head(200)
    if "check_today" in info.get("files", {}):
        shutil.copy(info["files"]["check_today"], ML / "daily" / f"{datetime.now():%Y-%m-%d}" / "check_today.csv") \
            if (ML / "daily" / f"{datetime.now():%Y-%m-%d}").exists() else None
    log(f"incident forecast: check-today method = {info.get('check_today', {}).get('method')}, "
        f"users-list method = {info.get('users_list', {}).get('method')}")
    return risk, newp, info


def step_report(c, pred_path, hist):
    day = ML / "daily" / f"{datetime.now():%Y-%m-%d}"
    day.mkdir(parents=True, exist_ok=True)
    for old in ["check_today.csv"]:
        (day / old).unlink(missing_ok=True)
    log("building review lists...")
    ctx = pm.load_context()
    review = pm.ap_review(ctx, c["rules"], ML / "review_tracker.csv")
    wl = watch_list()
    groups = pm.switch_groups(ctx, c["rules"])
    bgroups = pm.building_groups(ctx)
    poor = pm.poor_experience(ctx, c["rules"])
    health, warnings = pm.data_health(ctx)
    urgent = pm.urgent_checks(ctx, c["urgent_days"], c["urgent_min_outages"], ML / "review_tracker.csv")
    risk_ap, newprob, model_info = step_incident(c)
    me = an.DATA / "analysis" / "planned" / "mass_events_merged.csv"
    mass = pd.read_csv(me) if me.exists() else pd.DataFrame()

    meta, risk = {}, pd.DataFrame()
    if pred_path:
        shutil.copy(pred_path, day / "outage_risk.csv")
        meta = json.load(open(pred_path.with_suffix(".json")))
        risk = pd.read_csv(pred_path)
    for name, df in [("ap_review", review), ("watch_list", wl), ("switch_groups", groups),
                     ("building_groups", bgroups), ("poor_experience", poor), ("data_health", health),
                     ("urgent_checks", urgent), ("incident_risk", risk_ap), ("new_problems", newprob)]:
        df.to_csv(day / f"{name}.csv", index=False)
    json.dump(model_info, open(day / "model_info.json", "w"), indent=2, default=str)
    ct = model_info.get("files", {}).get("check_today")
    if ct and Path(ct).exists():
        shutil.copy(ct, day / "check_today.csv")
    json.dump(warnings, open(day / "warnings.json", "w"))

    L = [f"# Wi-Fi network health - {datetime.now():%a %b %d %Y %H:%M}", ""]
    if warnings:
        L += ["**Data warnings:**", ""] + [f"- {w}" for w in warnings] + [""]
    L += ["| List | Count |", "| --- | --- |",
          f"| APs to review (repeat failures, flapping, restarting) | {len(review)} |",
          f"| Watch list (port drop / restart / incident in past 24h) | {len(wl)} |",
          f"| Switches with port-group drops (3+ APs together) | {len(groups)} |",
          f"| Building groups that go down together | {len(bgroups)} |",
          f"| APs with poor user experience this week | {len(poor)} |",
          f"| Mass events on record | {len(mass)} |", ""]
    if pred_path:
        ws = pd.Timestamp(meta["window_start_utc"]).tz_convert(TZ)
        we = pd.Timestamp(meta["window_end_utc"]).tz_convert(TZ)
        L += [f"## Outage risk, {ws:%a %b %d %H:00} to {we:%a %b %d %H:00}", "",
              f"Method: **{meta['model']}** (champion on held-out recent days).", ""]
        L += [f"{r.rank}. {r.ap_name} ({r.site}) - {r.why}" for r in risk.head(10).itertuples()] + [""]
    if len(review):
        L += ["## APs to review", ""] + [f"- [{r.status}] {r.ap_name} ({r.site_name}, {r.switch_name} {r.switch_port}): "
                                          f"{r.reasons}. Suggested: {r.suggested_check}" for r in review.head(10).itertuples()] + [""]
    if len(groups):
        L += ["## Switch port groups", ""] + [f"- {r.switch_name} ({r.building}): {r.events} event(s), up to {r.max_aps} APs; "
                                              f"ports {r.ports}; last {r.last_event}" for r in groups.head(8).itertuples()] + [""]
    if len(bgroups):
        L += ["## Buildings that go down together", ""] + [f"- {r.buildings}: {r.times_down_together} times ({r.when})"
                                                           for r in bgroups.itertuples()] + [""]
    if len(poor):
        L += ["## Poor user experience (RF review)", ""] + [f"- {r.ap_name} ({r.site}): {r.below_threshold}, "
                                                            f"~{r.avg_users:.0f} users" for r in poor.head(10).itertuples()] + [""]
    if len(hist):
        L += ["## Track record (scored predictions)", "", "```", hist.tail(10).to_string(index=False), "```"]
    (day / "summary.md").write_text("\n".join(L))

    summary = pd.DataFrame([{"item": "report date", "value": f"{datetime.now():%Y-%m-%d %H:%M}"},
                            {"item": "champion method", "value": meta.get("model", "")},
                            {"item": "data through", "value": meta.get("data_through_utc", "")}] +
                           [{"item": "warning", "value": w} for w in warnings])
    pm.write_workbook(day / "daily_report.xlsx", [
        ("Summary", summary), ("Urgent checks", urgent), ("Incident risk (24h)", risk_ap), ("New problems", newprob),
        ("Outage risk (24h)", risk.head(200)), ("AP review", review),
        ("Watch list", wl), ("Switch port groups", groups), ("Building groups", bgroups),
        ("Poor experience", poor), ("Mass events", mass), ("Track record", hist), ("Data health", health)])

    reg = {"updated": datetime.now().isoformat(timespec="minutes"), "champion": meta.get("model"),
           "features": meta.get("features"), "data_through_utc": meta.get("data_through_utc"),
           "evaluation": meta.get("evaluation"), "latest_prediction": str(pred_path) if pred_path else None,
           "scored_predictions": int(len(hist)), "lists": {"ap_review": len(review), "watch_list": len(wl),
           "switch_groups": len(groups), "building_groups": len(bgroups), "poor_experience": len(poor)},
           "settings": c}
    json.dump(reg, open(ML / "registry.json", "w"), indent=2, default=str)
    log(f"dashboard: {dashboard.build(day)}  (latest always at {ML / 'dashboard.html'})")
    log(f"report: {day / 'summary.md'}")
    log(f"workbook: {day / 'daily_report.xlsx'}")
    log(f"registry: {ML / 'registry.json'}")


def status():
    reg = ML / "registry.json"
    if reg.exists():
        r = json.load(open(reg))
        print(f"Champion: {r['champion']}  (updated {r['updated']}, data through {r['data_through_utc']})")
        print(f"Latest prediction: {r['latest_prediction']}")
        print(f"Scored predictions so far: {r['scored_predictions']}")
    else:
        print("No registry yet. Run: python3 ml_pipeline.py run")
    h = ML / "metrics_history.csv"
    if h.exists():
        print("\nTrack record:")
        print(pd.read_csv(h).tail(10).to_string(index=False))
    days = sorted((ML / "daily").glob("*/summary.md"))
    if days:
        print(f"\nLatest report: {days[-1]}")


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("step", choices=["run", "status"])
    pa.add_argument("--no-collect", action="store_true", help="use data already on disk")
    a = pa.parse_args()
    if a.step == "status":
        return status()
    c = cfg()
    ML.mkdir(parents=True, exist_ok=True)
    if not a.no_collect:
        log("=== 1. collect ===")
        step_collect(c)
    log("=== 2. label mass events ===")
    step_label()
    log("=== 3. score earlier predictions ===")
    hist = step_score(c)
    log("=== 4-5. train, pick champion, predict ===")
    pred = step_train_predict(c)
    log("=== 6. report ===")
    step_report(c, pred, hist)


if __name__ == "__main__":
    main()
