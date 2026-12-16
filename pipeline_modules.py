"""
pipeline_modules.py - the review lists produced by ml_pipeline.py every day.

  ap_review        APs that keep failing, flapping or restarting, with priority, reasons,
                   suggested check, and a persistent history (new / ongoing / returned / cleared)
  switch_groups    3+ APs on one switch dropping in the same hour; which switches repeat
  building_groups  buildings that go down together in network-wide events (shared upstream path)
  poor_experience  APs with users but poor roaming / time to connect / capacity / coverage this week
  data_health      gaps in collection, last data time, inventory age
  write_workbook   one Excel file with a tab per list
"""
import glob
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import analyze as an

TZ = "America/New_York"
OUTAGE = re.compile(r"AP_DISCONNECTED|device_down")

DEFAULT_RULES = {
    "review_repeat_outages_7d": 2,      # isolated outage-hours on 2+ different days in 7 days
    "review_many_outages_7d": 3,        # or 3+ isolated outage-hours in 7 days
    "review_port_drops_7d": 3,          # flapping
    "review_restarts_7d": 2,            # restarting
    "group_min_aps": 3,                 # switch port group size
    "experience_min_busy_hours": 10,    # hours with 3+ clients needed in the week
    "experience_roaming": 0.90,
    "experience_time_to_connect": 0.96,
    "experience_capacity": 0.96,
    "experience_coverage": 0.85,
}


def _event_hours():
    hrs = []
    for f in glob.glob(str(an.MIST / "device_events" / "*" / "device_events_*.json")):
        m = re.search(r"_(\d{8}T\d{4})\.json$", f)
        if m:
            hrs.append(pd.Timestamp(datetime.strptime(m.group(1), "%Y%m%dT%H%M"), tz="UTC"))
    return pd.DatetimeIndex(sorted(set(hrs)))


def load_context(days=30, sle_days=8):
    """Everything the modules need, loaded once."""
    ctx = {}
    an.SINCE = f"{datetime.now(timezone.utc) - timedelta(days=days):%Y-%m-%d}"
    inc, _, _ = an.load_incidents()
    inc["ap_mac"] = inc.ap_mac.map(an.norm_mac)
    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    inv = pd.read_csv(files[-1]) if files else pd.DataFrame(columns=["ap_mac"])
    inv["ap_mac"] = inv.ap_mac.map(an.norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")
    ctx["inventory_file"] = files[-1] if files else None
    for col in ["site_name", "ap_name", "switch_name", "switch_port"]:
        inc[col] = inc.ap_mac.map(inv[col]) if col in inv else None
    mf = an.DATA / "analysis" / "planned" / "mass_events.csv"
    mass = pd.read_csv(mf) if mf.exists() else pd.DataFrame(columns=["site", "hour_utc", "label"])
    mass["hour_utc"] = pd.to_datetime(mass.hour_utc, utc=True)
    keys = dict(zip(zip(mass.site, mass.hour_utc), mass.label))
    inc["mass_label"] = [keys.get((s, h)) for s, h in zip(inc.site_name, inc.hour)]
    an.SINCE = f"{datetime.now(timezone.utc) - timedelta(days=sle_days):%Y-%m-%d}"
    try:
        sle, _ = an.load_sle([], fill=True)
        sle["hour"] = pd.to_datetime(sle.hour, utc=True)
        sle["ap_mac"] = sle.ap_mac.map(an.norm_mac)
    except SystemExit:
        sle = pd.DataFrame(columns=["ap_mac", "hour", "site", "est_clients"])
    ev_hours = _event_hours()
    ctx.update(inc=inc, inv=inv, mass=mass, sle=sle, event_hours=ev_hours,
               end=ev_hours.max() if len(ev_hours) else (inc.hour.max() if len(inc) else None))
    return ctx


def _boston(h):
    return pd.Timestamp(h).tz_convert(TZ).strftime("%a %b %d %H:00") if pd.notna(h) else ""


# ------------------------------------------------------------------ AP review tracker

def ap_review(ctx, rules, tracker_path):
    inc, inv, end = ctx["inc"], ctx["inv"], ctx["end"]
    if end is None or inc.empty:
        return pd.DataFrame()
    w7 = inc[inc.hour > end - pd.Timedelta(days=7)]
    w1 = inc[inc.hour > end - pd.Timedelta(hours=24)]
    iso = lambda d: d[d.type.str.contains(OUTAGE) & d.mass_label.isna()]
    hrs = lambda d, pat: d[d.type.str.contains(pat)].groupby("ap_mac").hour.nunique()
    o7 = iso(w7)
    f = pd.DataFrame({
        "isolated_outages_7d": o7.groupby("ap_mac").hour.nunique(),
        "outage_days_7d": o7.assign(d=o7.hour.dt.tz_convert(TZ).dt.date).groupby("ap_mac").d.nunique(),
        "isolated_outages_30d": iso(inc).groupby("ap_mac").hour.nunique(),
        "port_drops_7d": hrs(w7, "AP_PORT_DOWN"), "restarts_7d": hrs(w7, "AP_RESTARTED"),
        "port_drops_24h": hrs(w1, "AP_PORT_DOWN"), "restarts_24h": hrs(w1, "AP_RESTARTED"),
        "last_outage": o7.groupby("ap_mac").hour.max(),
    }).fillna({"isolated_outages_7d": 0, "outage_days_7d": 0, "isolated_outages_30d": 0,
               "port_drops_7d": 0, "restarts_7d": 0, "port_drops_24h": 0, "restarts_24h": 0})
    sle = ctx["sle"]
    users = sle[sle.hour > end - pd.Timedelta(days=7)].groupby("ap_mac").est_clients.mean() if len(sle) else pd.Series(dtype=float)
    f["avg_users_7d"] = f.index.map(users).astype(float)
    f["avg_users_7d"] = f["avg_users_7d"].fillna(0).round(1)

    r = rules
    repeat = ((f.isolated_outages_7d >= r["review_repeat_outages_7d"]) & (f.outage_days_7d >= 2)) | \
             (f.isolated_outages_7d >= r["review_many_outages_7d"])
    flapping = f.port_drops_7d >= r["review_port_drops_7d"]
    restarting = f.restarts_7d >= r["review_restarts_7d"]
    f = f[repeat | flapping | restarting].copy()
    if f.empty:
        return f
    f["priority"] = (3 * f.isolated_outages_7d + f.restarts_7d + 0.5 * f.port_drops_7d
                     + 0.1 * f.isolated_outages_30d).round(1)

    def why(x):
        out = []
        if x.isolated_outages_7d:
            out.append(f"{int(x.isolated_outages_7d)} outage-hours on {int(x.outage_days_7d)} day(s) this week")
        if x.port_drops_7d:
            out.append(f"{int(x.port_drops_7d)} hours with port drops")
        if x.restarts_7d:
            out.append(f"{int(x.restarts_7d)} hours with restarts")
        if x.port_drops_24h or x.restarts_24h:
            out.append("active in the past 24h")
        return "; ".join(out)

    def check(x):
        sw = f"{x.get('switch_name') or 'its switch'} port {x.get('switch_port') or '?'}"
        if x.port_drops_7d >= 3 or x.restarts_7d >= 2:
            s = f"check cable, patch panel and PoE on {sw}; replace the AP if the port is clean"
        else:
            s = f"check AP hardware and {sw}"
        if x.avg_users_7d < 1:
            s += " (few users: low impact)"
        return s

    for col in ["site_name", "ap_name", "switch_name", "switch_port"]:
        f[col] = f.index.map(inv[col]) if col in inv else ""
    f["reasons"] = f.apply(why, axis=1)
    f["suggested_check"] = f.apply(check, axis=1)
    f["last_outage"] = f.last_outage.map(_boston)

    # persistent tracker
    today = datetime.now().strftime("%Y-%m-%d")
    T = pd.read_csv(tracker_path, dtype=str).fillna("") if tracker_path.exists() else pd.DataFrame(
        columns=["ap_mac", "ap_name", "site_name", "first_flagged", "last_flagged", "days_flagged",
                 "status", "cleared_on", "last_reasons"])
    T = T.set_index("ap_mac") if len(T) else T.set_index("ap_mac")
    for mac, x in f.iterrows():
        if mac in T.index:
            prev = T.loc[mac]
            if prev.last_flagged != today:
                T.loc[mac, "days_flagged"] = str(int(float(prev.days_flagged or 0)) + 1)
            T.loc[mac, "status"] = "returned" if prev.status == "cleared" else (
                "new" if prev.first_flagged == today else "ongoing")
            T.loc[mac, ["last_flagged", "last_reasons", "cleared_on"]] = [today, x.reasons, ""]
        else:
            T.loc[mac] = {"ap_name": x.ap_name, "site_name": x.site_name, "first_flagged": today,
                          "last_flagged": today, "days_flagged": "1", "status": "new", "cleared_on": "",
                          "last_reasons": x.reasons}
    gone = T.index.difference(f.index)
    active = T.loc[gone, "status"].isin(["new", "ongoing", "returned"]) if len(gone) else []
    if len(gone):
        T.loc[gone[active], ["status", "cleared_on"]] = ["cleared", today]
    T.reset_index().to_csv(tracker_path, index=False)
    f["status"] = f.index.map(T["status"])
    f["first_flagged"] = f.index.map(T["first_flagged"])
    f["days_on_list"] = f.index.map(T["days_flagged"]).astype(int)
    cols = ["priority", "status", "site_name", "ap_name", "switch_name", "switch_port", "reasons",
            "suggested_check", "avg_users_7d", "isolated_outages_7d", "port_drops_7d", "restarts_7d",
            "isolated_outages_30d", "last_outage", "first_flagged", "days_on_list"]
    f = f.sort_values(["priority", "avg_users_7d"], ascending=False).reset_index().rename(columns={"index": "ap_mac"})
    return f[cols + ["ap_mac"]]


# ------------------------------------------------------------------ switch port groups

def switch_groups(ctx, rules):
    inc = ctx["inc"]
    o = inc[inc.type.str.contains(OUTAGE) & inc.switch_name.notna()]
    if o.empty:
        return pd.DataFrame()
    g = o.groupby(["switch_name", "hour"]).agg(aps=("ap_mac", "nunique"), building=("site_name", "first"),
                                               ap_names=("ap_name", lambda s: ", ".join(sorted(set(map(str, s))))),
                                               ports=("switch_port", lambda s: ", ".join(sorted(set(map(str, s))))),
                                               label=("mass_label", "first")).reset_index()
    g = g[g.aps >= rules["group_min_aps"]]
    if g.empty:
        return g
    S = g.groupby("switch_name").agg(building=("building", "first"), events=("hour", "nunique"),
                                     max_aps=("aps", "max"), last_event=("hour", "max"),
                                     aps_involved=("ap_names", lambda s: ", ".join(sorted(set(", ".join(s).split(", "))))[:150]),
                                     ports=("ports", lambda s: ", ".join(sorted(set(", ".join(s).split(", "))))[:120]),
                                     labels=("label", lambda s: ", ".join(sorted({str(x) for x in s if pd.notna(x)})) or "not labeled"),
                                     times=("hour", lambda s: "; ".join(_boston(h) for h in sorted(s)[-5:]))).reset_index()
    S["recurring"] = np.where(S.events >= 2, "yes", "")
    S["last_event"] = S.last_event.map(_boston)
    return S.sort_values(["events", "max_aps"], ascending=False)


# ------------------------------------------------------------------ building groups

def building_groups(ctx, min_together=2):
    m = ctx["mass"]
    m = m[m.label == "network-wide"]
    if m.empty:
        return pd.DataFrame()
    sets = m.groupby("hour_utc").site.agg(lambda s: frozenset(s))
    sets = sets[sets.map(len) >= 2]
    pair = defaultdict(int)
    for s in sets:
        for a in s:
            for b in s:
                if a < b:
                    pair[(a, b)] += 1
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), n in pair.items():
        if n >= min_together:
            parent[find(a)] = find(b)
    groups = defaultdict(set)
    for x in list(parent):
        groups[find(x)].add(x)
    rows = []
    for members in groups.values():
        if len(members) < 2:
            continue
        hits = [h for h, s in sets.items() if len(s & members) >= 2]
        rows.append({"buildings": ", ".join(sorted(members)), "size": len(members), "times_down_together": len(hits),
                     "when": "; ".join(_boston(h) for h in sorted(hits)[-6:]),
                     "suggested_check": "shared upstream path: distribution switch, router, fiber or power feeding these buildings"})
    return pd.DataFrame(rows).sort_values("times_down_together", ascending=False) if rows else pd.DataFrame()


# ------------------------------------------------------------------ poor experience

def poor_experience(ctx, rules):
    sle, end, inv = ctx["sle"], ctx["end"], ctx["inv"]
    if sle.empty or end is None:
        return pd.DataFrame()
    w = sle[(sle.hour > end - pd.Timedelta(days=7)) & (sle.est_clients.fillna(0) >= 3)]
    g = w.groupby("ap_mac").agg(site=("site", "last"), busy_hours=("hour", "nunique"),
                                avg_users=("est_clients", "mean"), roaming=("roaming", "mean"),
                                time_to_connect=("time-to-connect", "mean"), capacity=("capacity", "mean"),
                                coverage=("coverage", "mean"))
    g = g[g.busy_hours >= rules["experience_min_busy_hours"]].copy()
    flags = {"roaming": rules["experience_roaming"], "time_to_connect": rules["experience_time_to_connect"],
             "capacity": rules["experience_capacity"], "coverage": rules["experience_coverage"]}
    g["n_flags"] = sum((g[c] < t).astype(int) for c, t in flags.items())
    g = g[g["n_flags"] > 0].copy()
    if g.empty:
        return g
    g["below_threshold"] = g.apply(lambda x: ", ".join(f"{c.replace('_', ' ')} {x[c]:.0%}" for c, t in flags.items()
                                                       if pd.notna(x[c]) and x[c] < t), axis=1)
    g["ap_name"] = g.index.map(inv["ap_name"]) if "ap_name" in inv else ""
    g["suggested_check"] = "RF review: channel, transmit power, placement, neighboring APs"
    for c in ["avg_users", "roaming", "time_to_connect", "capacity", "coverage"]:
        g[c] = g[c].round(3)
    g = g.sort_values(["n_flags", "avg_users"], ascending=False).reset_index()
    return g[["site", "ap_name", "n_flags", "below_threshold", "avg_users", "busy_hours", "roaming",
              "time_to_connect", "capacity", "coverage", "suggested_check", "ap_mac"]]


# ------------------------------------------------------------------ data health

def data_health(ctx):
    ev, end, sle = ctx["event_hours"], ctx["end"], ctx["sle"]
    rows, warnings = [], []
    if len(ev):
        per_day = pd.Series(1, index=ev.tz_convert(TZ)).groupby(lambda h: h.date()).sum()
        for d, n in per_day.tail(10).items():
            rows.append({"check": f"event hours collected {d:%a %b %d}", "value": int(n),
                         "ok": "yes" if n >= 22 else "GAP"})
        age = (datetime.now(timezone.utc) - ev.max().to_pydatetime()).total_seconds() / 3600
        rows.append({"check": "hours since latest event data", "value": round(age, 1), "ok": "yes" if age <= 6 else "STALE"})
        if age > 6:
            warnings.append(f"Event data is {age:.0f} hours old; predictions start from {ev.max().tz_convert(TZ):%a %b %d %H:00}.")
    else:
        warnings.append("No event data found.")
    if len(sle):
        last = sle.hour.max()
        rows.append({"check": "latest service-level hour", "value": _boston(last), "ok": ""})
        rows.append({"check": "buildings with service-level data in the last day",
                     "value": int(sle[sle.hour > last - pd.Timedelta(hours=24)].site.nunique()), "ok": ""})
    inv_f = ctx.get("inventory_file")
    if inv_f:
        d = re.search(r"aps_(\d{4}-\d{2}-\d{2})", inv_f)
        if d:
            days = (datetime.now() - datetime.strptime(d.group(1), "%Y-%m-%d")).days
            rows.append({"check": "inventory age (days)", "value": days, "ok": "yes" if days <= 7 else "OLD"})
            if days > 7:
                warnings.append("AP inventory is over a week old: run mist_collect.py inventory.")
    gaps = [r for r in rows if r["ok"] == "GAP"]
    if gaps:
        warnings.append(f"{len(gaps)} recent day(s) have gaps in event data; scores for those days are less reliable.")
    return pd.DataFrame(rows), warnings


# ------------------------------------------------------------------ workbook

def write_workbook(path, sheets):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    hf, fill, bf = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3864"), Font(name="Arial", size=10)
    for name, df in sheets:
        ws = wb.create_sheet(name[:31])
        if df is None or len(df) == 0:
            ws.cell(1, 1, "Nothing flagged today.").font = bf
            continue
        df = df.copy()
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(1, j, str(col).replace("_", " ").capitalize())
            c.font, c.fill = hf, fill
            c.alignment = Alignment(wrap_text=True, vertical="center")
            w = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
            ws.column_dimensions[get_column_letter(j)].width = min(max(w, 9), 60)
        for i, row in enumerate(df.itertuples(index=False), 2):
            for j, v in enumerate(row, 1):
                if isinstance(v, float) and np.isnan(v):
                    v = None
                elif isinstance(v, np.integer):
                    v = int(v)
                elif isinstance(v, np.floating):
                    v = round(float(v), 3)
                elif isinstance(v, pd.Timestamp):
                    v = _boston(v)
                ws.cell(i, j, v).font = bf
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = 30
    wb.save(path)


# ------------------------------------------------------------------ urgent checks

def _episodes(hours):
    """Count separate outages: back-to-back hours are one outage."""
    h = sorted(hours)
    return sum(1 for i, x in enumerate(h) if i == 0 or x - h[i - 1] > pd.Timedelta(hours=1))


def urgent_checks(ctx, days=14, min_outages=3, tracker_path=None):
    inc, inv, end, sle = ctx["inc"], ctx["inv"], ctx["end"], ctx["sle"]
    if end is None or inc.empty:
        return pd.DataFrame()
    w = inc[(inc.hour > end - pd.Timedelta(days=days)) & inc.type.str.contains(OUTAGE) & inc.mass_label.isna()]
    if w.empty:
        return pd.DataFrame()
    g = w.groupby("ap_mac").hour.agg(lambda s: sorted(set(s)))
    f = pd.DataFrame({"outages": g.map(_episodes), "outage_hours": g.map(len), "first": g.map(min), "last": g.map(max)})
    f = f[f.outages >= min_outages].copy()
    if f.empty:
        return f
    recent = inc[inc.hour > end - pd.Timedelta(days=days)]
    f["port_drop_hours"] = f.index.map(recent[recent.type.str.contains("AP_PORT_DOWN")].groupby("ap_mac").hour.nunique()).fillna(0).astype(int)
    f["restart_hours"] = f.index.map(recent[recent.type.str.contains("AP_RESTARTED")].groupby("ap_mac").hour.nunique()).fillna(0).astype(int)
    users = sle.groupby("ap_mac").est_clients.mean() if len(sle) else pd.Series(dtype=float)
    f["avg_users"] = f.index.map(users).astype(float)
    f["avg_users"] = f["avg_users"].fillna(0).round(1)
    for col in ["site_name", "ap_name", "switch_name", "switch_port"]:
        f[col] = f.index.map(inv[col]) if col in inv else ""
    f["suggested_check"] = np.where((f.port_drop_hours >= 3) | (f.restart_hours >= 2),
                                    "port drops/restarts before failing: check cable, patch panel, PoE, switch port; then the AP",
                                    "check AP hardware and switch port")
    if tracker_path is not None and tracker_path.exists():
        T = pd.read_csv(tracker_path, dtype=str).fillna("").set_index("ap_mac")
        f["on_review_list_since"] = f.index.map(T["first_flagged"]).fillna("")
    f["first"] = f["first"].map(_boston)
    f["last"] = f["last"].map(_boston)
    f = f.sort_values(["outages", "avg_users"], ascending=False).reset_index().rename(columns={"index": "ap_mac"})
    cols = ["site_name", "ap_name", "outages", "outage_hours", "first", "last", "port_drop_hours", "restart_hours",
            "avg_users", "switch_name", "switch_port", "suggested_check"]
    return f[[c for c in cols + ["on_review_list_since", "ap_mac"] if c in f]]


# ------------------------------------------------------------------ degradation risk model

def degradation_model(lookback_days=3, horizon_days=2, history_days=60, top=50, min_cov=0.8):
    """
    Which APs with users will start having incidents (port drops, restarts, disconnects) in the
    next `horizon_days`? AP-level logistic regression on daily snapshots, trained on earlier days,
    tested on later days, compared with the rule "had incidents in the lookback window".
    Incidents inside mass events (maintenance, network-wide, port groups...) are left out.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ctx = load_context(days=history_days, sle_days=history_days)
    inc, inv, sle, evh = ctx["inc"], ctx["inv"], ctx["sle"], ctx["event_hours"]
    if inc.empty or sle.empty or not len(evh):
        return pd.DataFrame(), {"note": "not enough data"}
    inc = inc[inc.mass_label.isna()]
    seen = pd.Series(1, index=evh)
    days = pd.date_range(evh.min().normalize() + pd.Timedelta(days=lookback_days), evh.max().normalize(), freq="D")

    def coverage(a, b):
        return seen[(seen.index >= a) & (seen.index < b)].sum() / ((b - a).total_seconds() / 3600)

    sle = sle.copy()
    sle["busy"] = sle.est_clients.fillna(0) >= 1
    snaps = []
    for t in days:
        back, fwd = coverage(t - pd.Timedelta(days=lookback_days), t), coverage(t, t + pd.Timedelta(days=horizon_days))
        is_now = t == days[-1]
        if back < min_cov or (fwd < min_cov and not is_now):
            continue
        p = inc[(inc.hour >= t - pd.Timedelta(days=lookback_days)) & (inc.hour < t)]
        s = sle[(sle.hour >= t - pd.Timedelta(days=lookback_days)) & (sle.hour < t)]
        sb = s[s.busy]
        f = pd.DataFrame({
            "incident_hours": p.groupby("ap_mac").hour.nunique(),
            "port_drop_hours": p[p.type.str.contains("AP_PORT_DOWN")].groupby("ap_mac").hour.nunique(),
            "restart_hours": p[p.type.str.contains("AP_RESTARTED")].groupby("ap_mac").hour.nunique(),
            "outage_hours": p[p.type.str.contains(OUTAGE)].groupby("ap_mac").hour.nunique(),
            "avg_users": s.groupby("ap_mac").est_clients.mean(),
            "roaming": sb.groupby("ap_mac").roaming.mean(),
            "time_to_connect": sb.groupby("ap_mac")["time-to-connect"].mean(),
            "capacity": sb.groupby("ap_mac").capacity.mean(),
            "coverage": sb.groupby("ap_mac").coverage.mean()})
        f = f[f.avg_users.fillna(0) >= 1]          # APs people actually use
        if f.empty:
            continue
        f[["incident_hours", "port_drop_hours", "restart_hours", "outage_hours"]] = \
            f[["incident_hours", "port_drop_hours", "restart_hours", "outage_hours"]].fillna(0)
        f["flags"] = ((f.roaming < 0.90).astype(int) + (f.time_to_connect < 0.96).astype(int) +
                      (f.capacity < 0.96).astype(int) + (f.coverage < 0.85).astype(int))
        nxt = inc[(inc.hour >= t) & (inc.hour < t + pd.Timedelta(days=horizon_days))]
        f["label"] = f.index.isin(set(nxt.ap_mac)).astype(int) if not is_now else np.nan
        f["t"] = t
        snaps.append(f)
    if not snaps:
        return pd.DataFrame(), {"note": "no snapshot days with enough data yet"}
    D = pd.concat(snaps).rename_axis("ap_mac").reset_index()
    X = ["incident_hours", "port_drop_hours", "restart_hours", "outage_hours", "avg_users",
         "roaming", "time_to_connect", "capacity", "coverage", "flags"]
    lab = D[D.label.notna()]
    tdays = sorted(lab.t.unique())
    info = {"snapshot_days": len(tdays), "lookback_days": lookback_days, "horizon_days": horizon_days}
    if len(tdays) < 2 or lab.label.sum() < 10:
        info["note"] = f"only {len(tdays)} usable day(s) / {int(lab.label.sum())} positives: model not trained yet"
        return pd.DataFrame(), info
    split = tdays[max(1, int(len(tdays) * 0.6))] if len(tdays) > 2 else tdays[-1]
    tr, te = lab[lab.t < split], lab[lab.t >= split]
    med = tr[X].median()
    mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    mdl.fit(tr[X].fillna(med), tr.label)
    s = mdl.predict_proba(te[X].fillna(med))[:, 1]
    rule = te.incident_hours.values + 0.001 * te.avg_users.fillna(0).values
    y = te.label.values

    def at_k(score):
        hits, new = [], []
        for t in te.t.unique():
            m = (te.t == t).values
            top_i = np.argsort(-score[m])[:top]
            hits.append(y[m][top_i].sum() / max(y[m].sum(), 1))
            new.append(((te[m].incident_hours.values[top_i] == 0) & (y[m][top_i] == 1)).sum())
        return float(np.mean(hits)), int(np.sum(new))

    rm, rn = at_k(rule)
    mm, mn = at_k(s)
    info.update({"train_days": len(tr.t.unique()), "test_days": len(te.t.unique()),
                 "test_positive_rate": round(float(y.mean()), 4),
                 "model_roc": round(float(roc_auc_score(y, s)), 3) if 0 < y.sum() < len(y) else None,
                 "rule_roc": round(float(roc_auc_score(y, rule)), 3) if 0 < y.sum() < len(y) else None,
                 f"model_recall_at_{top}": round(mm, 3), f"rule_recall_at_{top}": round(rm, 3),
                 "model_new_problems_caught": mn, "rule_new_problems_caught": rn,
                 "beats_rule": bool(mm >= rm and mn >= rn and (mm > rm or mn > rn))})
    mdl.fit(lab[X].fillna(lab[X].median()), lab.label)
    cur = D[D.t == D.t.max()].copy()
    cur["risk"] = mdl.predict_proba(cur[X].fillna(lab[X].median()))[:, 1]
    if not info["beats_rule"]:
        cur["risk"] = (cur.incident_hours + 0.001 * cur.avg_users.fillna(0)).rank(pct=True)
        info["used"] = "rule (model did not beat it on held-out days); risk shown as a 0-1 rank"
    else:
        info["used"] = "model"

    def why(x):
        out = []
        if x.incident_hours:
            out.append(f"{int(x.incident_hours)} incident-hours in {lookback_days}d")
        for c, th, nm in [("roaming", .90, "roaming"), ("time_to_connect", .96, "time to connect"),
                          ("capacity", .96, "capacity"), ("coverage", .85, "coverage")]:
            if pd.notna(x[c]) and x[c] < th:
                out.append(f"{nm} {x[c]:.0%}")
        return "; ".join(out) or "elevated combined risk"

    cur["why"] = cur.apply(why, axis=1)
    for col in ["site_name", "ap_name", "switch_name"]:
        cur[col] = cur.ap_mac.map(inv[col]) if col in inv else ""
    cur["new_problem"] = np.where(cur.incident_hours == 0, "yes", "")
    cur = cur.sort_values("risk", ascending=False)
    cur["risk"] = cur.risk.round(3)
    cols = ["site_name", "ap_name", "risk", "why", "new_problem", "avg_users", "incident_hours",
            "roaming", "time_to_connect", "capacity", "coverage", "switch_name", "ap_mac"]
    out = cur[cols].head(200).copy()
    for c in ["avg_users", "roaming", "time_to_connect", "capacity", "coverage"]:
        out[c] = out[c].round(3)
    return out, info
