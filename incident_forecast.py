#!/usr/bin/env python3
"""
incident_forecast.py - which APs will have an INCIDENT (port drop, restart or disconnect)
in the next 24 hours?  Tests every model side by side on held-out days.

  python3 incident_forecast.py                        # test all models on all your data
  python3 incident_forecast.py --exclude-dates 2026-11-25:2026-11-29
  python3 incident_forecast.py --predict              # also save a ranked list for the next 24h
  python3 incident_forecast.py --table analysis/ap_hour_table.csv   # quick test on an AP-hour table

Incident = AP_PORT_DOWN, AP_RESTARTED, AP_DISCONNECTED or a Mist device_down alarm.
Left out: incidents within 1 hour of a mass event in the same building (planned work,
network-wide, switch reboot, switch port group, overnight, unexplained - anything above the
single AP; run planned_events.py first). Hours without event data are unknown, not "no incident".

Models (logistic regression unless marked "Rule"):
  History                 AP's incident rate so far, hours since last incident, incidents in past 24h/72h,
                          port drops and restarts in past 24h
  Flags only              the four threshold flags: roaming < 90%, time to connect < 96%, capacity < 96%
                          (24h averages, hours with 3+ clients) and coverage < 70% with 3+ users now
  History + flags         the flag model
  History + switch        + incidents on other APs on the same switch (past 24h) and the switch's rate
  History + switch + flags
  History + switch + service levels + load   raw 24h averages instead of flags, plus client counts
Combined: the repeat-offender rule and the History + flags model each rank the APs every hour;
  "rank average" averages the two positions, "rank fusion" favors APs near the top of either list.
Results are shown for ALL APs and for APs with 1+, 2+ and 3+ users (average clients, past 24h),
followed by a summary table across the four.
"New" = distinct APs caught that had no incident in the last 14 days of data (--quiet-days). The 14 days are
counted through hours we have data for, so gaps in collection don't make an AP look quiet; APs with less than
14 days of data use whatever history exists.
Precision and recall are averaged over checkpoints every 6 hours; "new" counts distinct APs.

Needs scikit-learn and analyze.py in the same folder. No API calls.
"""
import argparse
import glob
import json
import re
import sys
import warnings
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

warnings.filterwarnings("ignore")
TZ = "America/New_York"
H = 24
WARMUP = 72
CAP = 72
INC_RE = r"AP_PORT_DOWN|AP_RESTARTED|AP_DISCONNECTED|alarm:device_down"
QUIET_DAYS = 14   # "new" = no incident in the last 14 days of OBSERVED data (gaps are skipped)

HIST = ["incident_rate_history", "hours_since_last_incident", "incidents_past_24h", "incidents_past_72h",
        "port_drops_past_24h", "restarts_past_24h"]
FLAGS = ["roaming_below_90", "ttc_below_96", "capacity_below_96", "coverage_below_70_now"]
SWITCH = ["switch_other_incidents_24h", "switch_incident_rate_history"]
SLE = ["roaming_24h", "ttc_24h", "capacity_24h", "clients_avg_24h", "clients_peak_24h"]
MODELS = {
    "History": HIST,
    "Flags only": FLAGS,
    "History + flags": HIST + FLAGS,
    "History + switch": HIST + SWITCH,
    "History + switch + flags": HIST + SWITCH + FLAGS,
    "History + switch + service levels + load": HIST + SWITCH + SLE,
}
RULES = {
    "Rule: repeat offenders (incident rate so far)": lambda d: d.incident_rate_history,
    "Rule: most recent incident first": lambda d: -d.hours_since_last_incident,
    "Rule: busiest APs (peak clients, 24h)": lambda d: d.clients_peak_24h.fillna(0),
}


COMBINE_RULE = "Rule: repeat offenders (incident rate so far)"
COMBINE_MODEL = "History + flags"
COMBINED = ["Combined: rule + History+flags (rank average)", "Combined: rule + History+flags (rank fusion)"]
USER_SCOPES = [("ALL APs", 0), ("APs WITH 1+ USERS", 1), ("APs WITH 2+ USERS", 2), ("APs WITH 3+ USERS", 3)]


def combine(hours, rule_score, model_score):
    """Rank both lists separately within each hour, then merge the rankings."""
    d = pd.DataFrame({"h": np.asarray(hours), "r": rule_score, "m": model_score})
    pr = d.groupby("h").r.rank(pct=True, method="average")
    pm = d.groupby("h").m.rank(pct=True, method="average")
    avg = ((pr + pm) / 2).values
    rr = d.groupby("h").r.rank(ascending=False, method="min")
    rm = d.groupby("h").m.rank(ascending=False, method="min")
    fusion = (1 / (60 + rr) + 1 / (60 + rm)).values
    return avg, fusion


def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def norm(m):
    return re.sub(r"[^0-9a-f]", "", str(m or "").lower())


def event_hours():
    hrs = []
    for f in glob.glob(str(an.MIST / "device_events" / "*" / "device_events_*.json")):
        m = re.search(r"_(\d{8}T\d{4})\.json$", f)
        if m:
            hrs.append(pd.Timestamp(datetime.strptime(m.group(1), "%Y%m%dT%H%M"), tz="UTC"))
    s = pd.DatetimeIndex(sorted(set(hrs)))
    return s[s >= pd.Timestamp(an.SINCE, tz="UTC")] if an.SINCE else s


def inventory():
    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    if not files:
        return pd.DataFrame(columns=["site_name", "ap_name", "switch_name", "switch_port"])
    inv = pd.read_csv(files[-1])
    inv["ap_mac"] = inv.ap_mac.map(norm)
    return inv.drop_duplicates("ap_mac").set_index("ap_mac")


def load(args):
    if args.table:
        t = pd.read_csv(args.table)
        t["hour"] = pd.to_datetime(t.hour, utc=True)
        t["ap_mac"] = t.ap_mac.map(norm)
        e = t[t.incident_types.notna()][["ap_mac", "hour", "incident_types"]].copy()
        e["type"] = e.incident_types.str.split(";")
        inc = e.explode("type")[["ap_mac", "hour", "type"]]
        cov = pd.date_range(t.hour.min(), t.hour.max(), freq="h")
        return t, inc, cov, set()
    an.SINCE = f"{datetime.now(timezone.utc) - timedelta(days=args.days):%Y-%m-%d}"
    log(f"loading data since {an.SINCE} (a few minutes)...")
    t, _ = an.load_sle([], fill=True)
    t["hour"] = pd.to_datetime(t.hour, utc=True)
    t["ap_mac"] = t.ap_mac.map(norm)
    inc, _, _ = an.load_incidents()
    inc["ap_mac"] = inc.ap_mac.map(norm)
    cov = event_hours()
    mf = an.DATA / "analysis" / "planned" / "mass_events.csv"
    mass = set()
    if mf.exists():
        m = pd.read_csv(mf)
        m["hour_utc"] = pd.to_datetime(m.hour_utc, utc=True)
        for s_, h in zip(m.site, m.hour_utc):
            for k in (-1, 0, 1):
                mass.add((s_, h + pd.Timedelta(hours=k)))
    else:
        print("NOTE: no mass_events.csv found - run planned_events.py first so building-wide events are left out.")
    return t, inc, cov, mass


def build(t, inc, cov, mass):
    inv = inventory()
    inc = inc[inc.type.astype(str).str.contains(INC_RE)].copy()
    site_of = t.groupby("ap_mac").site.last()
    inc["site"] = inc.ap_mac.map(inv["site_name"]) if "site_name" in inv and len(inv) else inc.ap_mac.map(site_of)
    inc["site"] = inc.site.fillna(inc.ap_mac.map(site_of))
    before = inc.hour.nunique() and len(inc.drop_duplicates(["ap_mac", "hour"]))
    if mass:
        inc = inc[[(s, h) not in mass for s, h in zip(inc.site, inc.hour)]]
    after = len(inc.drop_duplicates(["ap_mac", "hour"]))
    print(f"AP incident-hours: {before:,}; {before - after:,} left out as part of building/switch-wide events; "
          f"{after:,} kept.")

    hours = pd.date_range(min(t.hour.min(), cov.min()), max(t.hour.max(), cov.max()), freq="h")
    T = len(hours)
    aps = np.array(sorted(set(t.ap_mac) | set(inc.ap_mac)))
    r_of, c_of = pd.Series(range(len(aps)), index=aps), pd.Series(range(T), index=hours)
    inc = inc[inc.hour.isin(c_of.index)]

    def mat(d):
        M = np.zeros((len(aps), T), dtype=np.int8)
        d = d.drop_duplicates(["ap_mac", "hour"])
        M[r_of[d.ap_mac].values, c_of[d.hour].values] = 1
        return M

    I = mat(inc)
    P = mat(inc[inc.type.str.contains("AP_PORT_DOWN")])
    R = mat(inc[inc.type.str.contains("AP_RESTARTED")])
    seen = hours.isin(cov)

    def cs(M):
        return np.concatenate([np.zeros((M.shape[0], 1)), np.cumsum(M, 1)], 1)

    cI, cP, cR = cs(I), cs(P), cs(R)
    cc = np.concatenate([[0], np.cumsum(seen)])
    idx = np.arange(T)

    def past(c, k):                      # k hours ending with this hour
        return c[:, idx + 1] - c[:, np.maximum(idx + 1 - k, 0)]

    pastcov = (cc[idx + 1] - cc[np.maximum(idx + 1 - 24, 0)]) / np.minimum(24, idx + 1)
    observed = cc[idx + 1]
    end = np.minimum(idx + 1 + H, T)
    fut = cI[:, end] - cI[:, idx + 1]
    label_ok = (idx + H <= T - 1) & ((cc[end] - cc[idx + 1]) >= 0.8 * H)
    since = np.full(I.shape, float(CAP))
    last = np.full(len(aps), -1e9)
    for j in range(T):
        last = np.where(I[:, j] > 0, j, last)
        since[:, j] = np.minimum(j - last, CAP)
    i24, i72 = past(cI, 24), past(cI, 72)
    # incidents in the last QUIET_DAYS*24 OBSERVED hours: count back through hours with data, skipping gaps
    need = QUIET_DAYS * 24
    start = np.searchsorted(cc, cc[idx + 1] - need, side="right") - 1
    start = np.clip(start, 0, None)
    i_quiet = cI[:, idx + 1] - cI[:, start]
    rate = cI[:, idx + 1] / np.maximum(observed, 1) * 24
    sw = pd.Series(aps).map(inv["switch_name"]).fillna("unknown").values if "switch_name" in inv else np.array(["unknown"] * len(aps))
    sw_other = pd.DataFrame(i24).groupby(sw).transform("sum").values - i24
    n_sw = pd.Series(sw).map(pd.Series(sw).value_counts()).values[:, None]
    sw_rate = (pd.DataFrame(rate).groupby(sw).transform("sum").values - rate) / np.maximum(n_sw - 1, 1)
    sw_other[sw == "unknown"] = 0
    sw_rate[sw == "unknown"] = 0

    sel = np.where(seen)[0]
    n = len(sel)
    L = pd.DataFrame({"ap_mac": np.repeat(aps, n), "hour": np.tile(hours[sel], len(aps))})
    L["hour"] = pd.to_datetime(L.hour, utc=True)
    for name, M in [("incident_rate_history", rate), ("hours_since_last_incident", since), ("incidents_past_24h", i24),
                    ("incidents_past_72h", i72), ("incidents_quiet_window", i_quiet),
                    ("port_drops_past_24h", past(cP, 24)), ("restarts_past_24h", past(cR, 24)),
                    ("switch_other_incidents_24h", sw_other), ("switch_incident_rate_history", sw_rate),
                    ("future", fut)]:
        L[name] = np.asarray(M, float)[:, sel].reshape(-1)
    L["past_coverage"] = np.tile(pastcov[sel], len(aps))
    L["observed_hours"] = np.tile(observed[sel], len(aps))
    L["label_ok"] = np.tile(label_ok[sel], len(aps))
    L["label"] = (L.future > 0).astype(int)

    # service levels and clients, past 24h
    t = t[t.ap_mac.isin(r_of.index)].sort_values(["ap_mac", "hour"])
    cl = t.est_clients.fillna(0)
    busy = cl >= 3
    g = pd.DataFrame({"ap": t.ap_mac.values, "hour": t.hour.values}).set_index("hour")
    for src, dst in [("roaming", "roaming_24h"), ("time-to-connect", "ttc_24h"), ("capacity", "capacity_24h")]:
        g["v"] = t[src].where(busy).values
        rr = g.groupby("ap")["v"].rolling("24h", min_periods=1)
        m, c = rr.mean().values, g.groupby("ap")["v"].rolling("24h").count().values
        t[dst] = np.where(c >= 4, m, np.nan)
    g["v"] = cl.values
    t["clients_avg_24h"] = g.groupby("ap")["v"].rolling("24h", min_periods=1).mean().values
    t["clients_peak_24h"] = g.groupby("ap")["v"].rolling("24h", min_periods=1).max().values
    t["coverage_below_70_now"] = ((t.coverage < 0.7) & busy).astype(float)
    keep = ["ap_mac", "hour", "roaming_24h", "ttc_24h", "capacity_24h", "clients_avg_24h", "clients_peak_24h",
            "coverage_below_70_now"]
    L = L.merge(t[keep], on=["ap_mac", "hour"], how="left")
    # carry each AP's latest service-level values forward (up to 7 days), so hours without fresh
    # service-level data - e.g. when daily collection only fetched events - still have features
    L = L.sort_values(["ap_mac", "hour"])
    L[keep[2:]] = L.groupby("ap_mac")[keep[2:]].ffill(limit=168)
    L["roaming_below_90"] = (L.roaming_24h < 0.90).astype(int)
    L["ttc_below_96"] = (L.ttc_24h < 0.96).astype(int)
    L["capacity_below_96"] = (L.capacity_24h < 0.96).astype(int)
    L["coverage_below_70_now"] = L.coverage_below_70_now.fillna(0)
    L["site"] = L.ap_mac.map(inv["site_name"]) if "site_name" in inv and len(inv) else L.ap_mac.map(site_of)
    L["ap_name"] = L.ap_mac.map(inv["ap_name"]) if "ap_name" in inv and len(inv) else ""
    L["switch_name"] = L.ap_mac.map(inv["switch_name"]) if "switch_name" in inv and len(inv) else ""
    return L


KS = (10, 25, 50)


def snapshots(test, score, ks):
    """Every 6 hours, rank all APs and check the next 24 hours, for several list sizes.
    Precision/recall are averages per checkpoint; 'new' counts DISTINCT APs caught."""
    d = test.assign(score=score, new=(test.incidents_quiet_window == 0).values)
    out = {k: {"P": [], "R": [], "new": set()} for k in ks}
    all_new = set()
    for h in sorted(d.hour.unique())[::6]:
        s = d[d.hour == h]
        pos = s.label.sum()
        if pos == 0:
            continue
        all_new |= set(s[(s.label == 1) & s.new].ap_mac)
        ranked = s.sort_values("score", ascending=False)
        for k in ks:
            t = ranked.head(k)
            out[k]["P"].append(t.label.mean())
            out[k]["R"].append(t.label.sum() / pos)
            out[k]["new"] |= set(t[(t.label == 1) & t.new].ap_mac)
    res = {k: (np.mean(v["P"]) if v["P"] else np.nan, np.mean(v["R"]) if v["R"] else np.nan, len(v["new"]))
           for k, v in out.items()}
    return res, len(all_new)


def evaluate(L, top, exclude):
    lab = L[L.label_ok & (L.past_coverage >= 0.6) & (L.observed_hours >= WARMUP)].copy()
    if exclude:
        d0, d1 = exclude
        a = lab.hour.dt.tz_convert(TZ).dt.date
        b = (lab.hour + pd.Timedelta(hours=H)).dt.tz_convert(TZ).dt.date
        drop = ((a >= d0) & (a <= d1)) | ((b >= d0) & (b <= d1)) | ((a < d0) & (b > d1))
        print(f"Leaving out {lab[drop].hour.nunique()} prediction hours touching {d0:%b %d}-{d1:%b %d}.")
        lab = lab[~drop]
    times = np.sort(lab.hour.unique())
    if len(times) < 36:
        sys.exit(f"Only {len(times)} usable hours: need more gap-free data.")
    split = times[int(len(times) * 0.6)]
    tr = lab[lab.hour < split - pd.Timedelta(hours=H)]
    te = lab[lab.hour >= split]
    print(f"\nTRAIN {tr.hour.min().tz_convert(TZ):%b %d %H:00}-{tr.hour.max().tz_convert(TZ):%b %d %H:00} "
          f"({tr.hour.nunique()} h, {int(tr.label.sum()):,} positive rows) | TEST "
          f"{te.hour.min().tz_convert(TZ):%b %d %H:00}-{te.hour.max().tz_convert(TZ):%b %d %H:00} "
          f"({te.hour.nunique()} h, {te[te.label == 1].ap_mac.nunique()} APs with an incident)")
    results = {}
    scores = {}
    for name, fn in RULES.items():
        scores[name] = fn(te).values.astype(float)
    for name, cols in MODELS.items():
        med = tr[cols].median()
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        m.fit(tr[cols].fillna(med), tr.label)
        scores[name] = m.predict_proba(te[cols].fillna(med))[:, 1]
    scores[COMBINED[0]], scores[COMBINED[1]] = combine(te.hour.values, scores[COMBINE_RULE], scores[COMBINE_MODEL])
    new_all = (te.incidents_past_72h == 0).values
    ks = tuple(sorted(set(KS) | {top}))
    for scope, k in USER_SCOPES:
        mask = (te.clients_avg_24h.fillna(0) >= k).values if k else np.ones(len(te), bool)
        sub = te[mask]
        y = sub.label.values
        if y.sum() == 0 or y.sum() == len(y):
            print(f"\n{scope}: not enough positives to score.")
            continue
        print(f"\n{scope}: {len(sub):,} AP-hours, {y.mean():.2%} followed by an incident within 24h "
              f"(random-guess PR = {y.mean():.3f})")
        print("Precision = share of the list with an incident next day; recall = share of next-day incidents on the list "
              f"(both averaged over checkpoints every 6h).\nNew = distinct APs caught that had no incident in the last "
              f"{QUIET_DAYS} days of data.")
        hdr = "".join(f"{'top ' + str(k) + ' prec/rec':>16}" for k in ks)
        qh = "/".join(str(k) for k in ks)
        print(f"{'method':46}{'ROC':>6}{hdr}{'new APs ' + qh:>18}")
        rows = []
        for name, s in scores.items():
            s_ = s[mask]
            res_k, nn = snapshots(sub, s_, ks)
            roc = roc_auc_score(y, s_)
            row = {"method": name, "roc": roc, "pr": average_precision_score(y, s_), "new_total": nn}
            cells = ""
            for k in ks:
                p_, r_, n_ = res_k[k]
                row.update({f"precision_{k}": p_, f"recall_{k}": r_, f"new_{k}": n_})
                cells += f"{p_:>9.0%}/{r_:<5.0%}"
            row.update({"precision": row[f"precision_{top}"], "recall": row[f"recall_{top}"],
                        "new_caught": row[f"new_{top}"]})
            rows.append(row)
            q = "/".join(str(row[f"new_{k}"]) for k in ks)
            print(f"{name:46}{roc:6.3f}{cells}{q:>18}{'  <- backwards' if roc < 0.5 else ''}")
        print(f"  (in this group, {nn} distinct APs had an incident after {QUIET_DAYS}+ quiet days)")
        results[scope] = pd.DataFrame(rows)
        b = results[scope][~results[scope].method.str.startswith("Rule: busiest")].sort_values(["recall", "pr"], ascending=False).iloc[0]
        print(f"  best at top {top}: {b.method} (recall {b.recall:.1%}, precision {b.precision:.1%})")
        print(f"  (random-guess PR = {y.mean():.3f}; 'new caught' = incidents on APs with none in the past 3 days "
              f"that made the top {top})")
    if results:
        short = {"ALL APs": "all APs", "APs WITH 1+ USERS": "1+ users", "APs WITH 2+ USERS": "2+ users",
                 "APs WITH 3+ USERS": "3+ users"}
        names = list(next(iter(results.values())).method)
        for k in ks:
            print(f"\nSUMMARY, TOP {k}: precision / recall / new APs caught, by user filter")
            print(f"{'method':46}" + "".join(f"{short.get(sc, sc):>20}" for sc in results))
            for nm in names:
                cells = ""
                for sc, df in results.items():
                    r = df[df.method == nm].iloc[0]
                    cells += f"{r[f'precision_{k}']:>8.0%} /{r[f'recall_{k}']:>4.0%} /{int(r[f'new_{k}']):>3}"
                print(f"{nm:46}{cells}")
        print(f"\nNew APs (incident after {QUIET_DAYS}+ quiet days) available to catch: " + ", ".join(
            f"{short.get(sc, sc)} {int(df.new_total.iloc[0])}" for sc, df in results.items()))
    return results, lab, tr


def _fit(cols, lab):
    med = lab[cols].median()
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)).fit(lab[cols].fillna(med), lab.label)
    return m, med


def _score_now(cur, lab, method, model_score, rule_score):
    if method in MODELS:
        m, med = _fit(MODELS[method], lab)
        return m.predict_proba(cur[MODELS[method]].fillna(med))[:, 1]
    if method in RULES:
        return RULES[method](cur).rank(pct=True).values
    a, f = combine(cur.hour.values, rule_score, model_score)
    return a if method == COMBINED[0] else pd.Series(f).rank(pct=True).values


def _best(df, k, by="precision"):
    ok = df[(df.roc >= 0.5) & ~df.method.str.startswith("Rule: busiest")]
    keys = [f"{by}_{k}", f"recall_{k}" if by == "precision" else f"precision_{k}"]
    return ok.sort_values(keys, ascending=False).iloc[0].method


def predict(L, lab, results, top, min_users=1, users_list_min=2, short_k=10, mid_k=25):
    scope_users = f"APs WITH {users_list_min}+ USERS"
    m_short = _best(results["ALL APs"], short_k, "precision")
    m_users = _best(results.get(scope_users, results["ALL APs"]), mid_k, "recall")
    now = L.hour.max()
    cur = L[L.hour == now].copy()
    m, med = _fit(MODELS[COMBINE_MODEL], lab)
    cur["model_score"] = m.predict_proba(cur[MODELS[COMBINE_MODEL]].fillna(med))[:, 1]
    rule_score = RULES[COMBINE_RULE](cur).values.astype(float)

    def why(x):
        out = []
        n24, n72 = int(x.incidents_past_24h), int(x.incidents_past_72h)
        if n24:
            out.append(f"{n24} incident-hour{'s' if n24 != 1 else ''} in the past day")
        elif n72:
            out.append(f"{n72} incident-hour{'s' if n72 != 1 else ''} in the past 3 days")
        if x.incident_rate_history > 0:
            out.append(f"{x.incident_rate_history:.2f} incident-hours a day so far")
        for c, nm in [("roaming_below_90", "roaming < 90%"), ("ttc_below_96", "time to connect < 96%"),
                      ("capacity_below_96", "capacity < 96%"), ("coverage_below_70_now", "coverage < 70%")]:
            if x[c] >= 1:
                out.append(nm)
        return "; ".join(out) or "elevated combined risk"

    cur["why"] = cur.apply(why, axis=1)
    cur["status"] = np.where(cur.incidents_quiet_window == 0, "new",
                             np.where(cur.incidents_past_72h == 0, f"past {QUIET_DAYS} days", "past 3 days"))
    cur["clients_avg_24h"] = cur.clients_avg_24h.round(1)
    cols = ["rank", "risk", "site", "ap_name", "why", "status", "clients_avg_24h", "switch_name", "ap_mac"]

    def ranked(df, method):
        d = df.copy()
        d["risk"] = _score_now(d, lab, method, d.model_score.values,
                               RULES[COMBINE_RULE](d).values.astype(float)).round(3)
        d = d.sort_values("risk", ascending=False)
        d.insert(0, "rank", range(1, len(d) + 1))
        return d

    short = ranked(cur, m_short).head(short_k)
    users = ranked(cur[cur.clients_avg_24h.fillna(0) >= users_list_min], m_users)
    newp = cur[(cur.incidents_quiet_window == 0) & (cur.clients_avg_24h.fillna(0) >= min_users)].sort_values(
        "model_score", ascending=False).copy()
    newp.insert(0, "rank", range(1, len(newp) + 1))
    newp["risk"] = newp.model_score.round(3)
    out = an.DATA / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%dT%H%M}"
    files = {"check_today": out / f"incident_checktoday_{stamp}.csv",
             "users": out / f"incident_pred_{stamp}.csv",
             "new_problems": out / f"incident_newproblems_{stamp}.csv"}
    short[cols].to_csv(files["check_today"], index=False)
    users[cols].to_csv(files["users"], index=False)
    newp[cols].to_csv(files["new_problems"], index=False)
    summary = {"data_through_utc": str(now), "window_hours": H, "top": top,
               "check_today": {"method": m_short, "k": short_k, "scope": "ALL APs"},
               "users_list": {"method": m_users, "k": mid_k, "scope": scope_users, "min_users": users_list_min},
               "new_problems": {"method": COMBINE_MODEL, "min_users": min_users, "quiet_days": QUIET_DAYS},
               "quiet_days": QUIET_DAYS,
               "method": m_users, "new_problem_min_users": min_users,
               "files": {k: str(v) for k, v in files.items()},
               "prediction_file": str(files["users"]), "new_problem_file": str(files["new_problems"]),
               "evaluation": {sc: df.round(4).to_dict(orient="records") for sc, df in results.items()}}
    json.dump(summary, open(files["users"].with_suffix(".json"), "w"), indent=2, default=str)
    w = f"{(now + pd.Timedelta(hours=1)).tz_convert(TZ):%a %b %d %H:00} to {(now + pd.Timedelta(hours=25)).tz_convert(TZ):%a %b %d %H:00}"
    print(f"\nPREDICTIONS for {w}")
    print(f"\nCHECK TODAY (top {short_k}, all APs, method: {m_short}):")
    print(short[["rank", "risk", "site", "ap_name", "why", "status"]].to_string(index=False))
    print(f"\nAPs WITH {users_list_min}+ USERS (top {mid_k}, method: {m_users}):")
    print(users[["rank", "risk", "site", "ap_name", "why", "status"]].head(mid_k).to_string(index=False))
    print(f"\nNEW-PROBLEM WATCH ({min_users}+ users, no incident in {QUIET_DAYS} days, History + flags):")
    print(newp[["rank", "risk", "site", "ap_name", "why", "status"]].head(10).to_string(index=False))
    print(f"\nSaved {files['users'].with_suffix('.json')}")
    return files["users"]


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--days", type=int, default=60)
    pa.add_argument("--top", type=int, default=50)
    pa.add_argument("--exclude-dates", help="e.g. 2026-11-25:2026-11-29")
    pa.add_argument("--table", help="test on an ap_hour_table.csv instead of raw files (no mass-event filter)")
    pa.add_argument("--predict", action="store_true", help="also save a ranked list for the next 24h")
    pa.add_argument("--new-problem-users", type=int, default=1, help="min users for the new-problem list (default 1)")
    pa.add_argument("--users-list-min", type=int, default=2, help="min users for the 'APs people use' list (default 2)")
    pa.add_argument("--quiet-days", type=int, default=14, help="'new' = no incident in this many days of data (default 14)")
    a = pa.parse_args()
    global QUIET_DAYS
    QUIET_DAYS = a.quiet_days
    ex = None
    if a.exclude_dates:
        d0, d1 = a.exclude_dates.split(":")
        ex = (pd.Timestamp(d0).date(), pd.Timestamp(d1).date())
    t, inc, cov, mass = load(a)
    log("building features...")
    L = build(t, inc, cov, mass)
    results, lab, tr = evaluate(L, a.top, ex)
    out = an.DATA / "analysis" / "incident_forecast"
    out.mkdir(parents=True, exist_ok=True)
    for scope, df in results.items():
        df.to_csv(out / f"results_{scope.lower().replace(' ', '_').replace('+', 'plus')}.csv", index=False)
    print(f"\nSaved results to {out}")
    if a.predict and not a.table:
        predict(L, lab, results, a.top, a.new_problem_users, a.users_list_min)


if __name__ == "__main__":
    main()
