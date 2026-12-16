#!/usr/bin/env python3
"""
precursors.py - do APs or buildings show warning signs BEFORE an outage?

  python3 precursors.py
  python3 precursors.py --since 2026-11-01

Needs: planned_events.py run first (writes analysis/planned/mass_events.csv), an AP inventory,
and analyze.py in the same folder. No API calls.

Only cases with enough history are scored: at least 80% of the prior 24 hours must have event
data (80% of the prior 3 days / 7 days for the longer signals). Outages right after a gap in the
data are set aside and counted, not treated as "no warning".

PART A - ISOLATED AP OUTAGES (one AP down, not part of a mass event)
  Signals in the 24h before: port drops, restarts, any incident; outage in the past 3 days;
  24h roaming < 90%, time to connect < 96%, capacity < 96% (hours with 3+ clients, where available).
  Lift = how much more common the signal is before an outage than at ordinary times.

PART B - SINGLE-BUILDING EVENTS (mass events where only one building dropped)
  The building's signals in the 24h before, ranked against the same building's other hours
  (percentile: 50 = normal, 90+ = unusually high / bad).

Writes analysis/precursors/*.csv.
"""
import argparse
import glob
import warnings
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
TZ = "America/New_York"
OUTAGE = re.compile(r"AP_DISCONNECTED|alarm:device_down")
MIN_COVERAGE = 0.8


def event_hours():
    hrs = []
    for f in glob.glob(str(an.MIST / "device_events" / "*" / "device_events_*.json")):
        m = re.search(r"_(\d{8}T\d{4})\.json$", f)
        if m:
            hrs.append(pd.Timestamp(datetime.strptime(m.group(1), "%Y%m%dT%H%M"), tz="UTC"))
    s = pd.DatetimeIndex(sorted(set(hrs)))
    return s[s >= pd.Timestamp(an.SINCE, tz="UTC")] if an.SINCE else s


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--since")
    a = pa.parse_args()
    an.SINCE = a.since
    out = an.DATA / "analysis" / "precursors"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    mf = an.DATA / "analysis" / "planned" / "mass_events.csv"
    if not mf.exists():
        sys.exit("Run python3 planned_events.py first.")
    mass = pd.read_csv(mf)
    mass["hour_utc"] = pd.to_datetime(mass.hour_utc, utc=True)
    inv = pd.read_csv(sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))[-1])
    inv["ap_mac"] = inv.ap_mac.map(an.norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")

    print("Loading data (a few minutes)...")
    inc, _, _ = an.load_incidents()
    inc["ap_mac"] = inc.ap_mac.map(an.norm_mac)
    table, _ = an.load_sle([], fill=True)
    table["hour"] = pd.to_datetime(table.hour, utc=True)
    seen = event_hours()
    if not len(seen):
        sys.exit("No device-event files found.")

    # ---- AP x hour grid built from EVENTS (every outage counts, with or without service-level data)
    hours = pd.date_range(seen.min(), seen.max(), freq="h")
    T = len(hours)
    is_seen = hours.isin(seen)
    aps = np.array(sorted(set(inv.index) & (set(inc.ap_mac) | set(table.ap_mac.map(an.norm_mac)))))
    r_of = pd.Series(range(len(aps)), index=aps)
    c_of = pd.Series(range(T), index=hours)
    site = pd.Series(aps).map(inv["site_name"]).fillna("?").values

    def mat(mask):
        M = np.zeros((len(aps), T), dtype=np.int8)
        d = inc[mask & inc.ap_mac.isin(r_of.index) & inc.hour.isin(c_of.index)]
        M[r_of[d.ap_mac].values, c_of[d.hour].values] = 1
        return M

    PORT = mat(inc.type.str.contains("AP_PORT_DOWN"))
    REST = mat(inc.type.str.contains("AP_RESTARTED"))
    OUT = mat(inc.type.str.contains(OUTAGE))
    ANY = mat(pd.Series(True, index=inc.index))

    def cs(M):
        return np.concatenate([np.zeros((M.shape[0], 1)), np.cumsum(M, 1)], 1)

    idx = np.arange(T)
    cc = np.concatenate([[0], np.cumsum(is_seen)])

    def before(c, k):          # sum over the k hours strictly before each hour
        return c[:, idx] - c[:, np.maximum(idx - k, 0)]

    def cov(k):                # share of the k prior hours with event data
        return (cc[idx] - cc[np.maximum(idx - k, 0)]) / k

    port24, rest24, any24, out72 = before(cs(PORT), 24), before(cs(REST), 24), before(cs(ANY), 24), before(cs(OUT), 72)
    cov24, cov72, cov168 = cov(24), cov(72), cov(168)

    mass_keys = set(zip(mass.site, mass.hour_utc))
    in_mass = np.zeros((len(aps), T), dtype=bool)
    for s_, h in mass_keys:
        if h in c_of.index:
            in_mass[site == s_, c_of[h]] = True

    # ---- service levels: AP's average over the prior 24h (3+ client hours), where available
    t = table[["ap_mac", "hour", "roaming", "time-to-connect", "capacity", "est_clients"]].copy()
    t["ap_mac"] = t.ap_mac.map(an.norm_mac)
    busy = t.est_clients.fillna(0) >= 3
    t = t.sort_values(["ap_mac", "hour"])
    g = t.set_index("hour")
    sle = {}
    for c in ["roaming", "time-to-connect", "capacity"]:
        g["v"] = t[c].where(busy).values
        r = g.groupby("ap_mac")["v"].rolling("24h", closed="left", min_periods=4).mean()
        sle[c] = r
    S = pd.DataFrame(sle).reset_index()
    S = S[S.ap_mac.isin(r_of.index) & S.hour.isin(c_of.index)]
    SLE = {c: np.full((len(aps), T), np.nan) for c in sle}
    for c in sle:
        SLE[c][r_of[S.ap_mac].values, c_of[S.hour].values] = S[c].values

    # ---- PART A
    base = is_seen[None, :] & np.ones((len(aps), 1), bool)
    iso_all = (OUT == 1) & base & ~in_mass
    ok24 = (cov24 >= MIN_COVERAGE)[None, :]
    ok72 = (cov72 >= MIN_COVERAGE)[None, :]
    cases = iso_all & ok24
    ctrl = (OUT == 0) & base & ok24
    n_all, n_used = int(iso_all.sum()), int(cases.sum())
    print(f"\nPART A. ISOLATED AP OUTAGES: {n_all} outage-hours in total; {n_used} on "
          f"{len(set(np.where(cases)[0]))} APs had enough prior data and are scored "
          f"({n_all - n_used} set aside: less than {MIN_COVERAGE:.0%} of the prior 24h collected).")
    signals = {
        "port drop in past 24h": (port24 > 0, ok24),
        "restart in past 24h": (rest24 > 0, ok24),
        "any incident in past 24h": (any24 > 0, ok24),
        "outage in past 3 days": (out72 > 0, ok72),
        "roaming < 90% (24h avg)": (SLE["roaming"] < 0.90, ~np.isnan(SLE["roaming"])),
        "time to connect < 96% (24h avg)": (SLE["time-to-connect"] < 0.96, ~np.isnan(SLE["time-to-connect"])),
        "capacity < 96% (24h avg)": (SLE["capacity"] < 0.96, ~np.isnan(SLE["capacity"])),
    }
    rows = []
    for name, (sig, valid) in signals.items():
        vc, vk = cases & valid, ctrl & valid
        nb = int(vc.sum())
        b_ = sig[vc].mean() if nb else np.nan
        o_ = sig[vk].mean() if vk.sum() else np.nan
        rows.append((name, nb, b_, o_, b_ / o_ if o_ else np.nan))
    A = pd.DataFrame(rows, columns=["signal", "outages_scored", "share_before_outages", "share_ordinary_hours", "lift"])
    print(A.to_string(index=False, formatters={"share_before_outages": "{:.0%}".format,
                                               "share_ordinary_hours": "{:.1%}".format,
                                               "lift": lambda v: "n/a" if pd.isna(v) else f"{v:.1f}x"}))
    ap_sig = (port24 > 0) | (rest24 > 0) | (any24 > 0) | ((out72 > 0) & ok72)
    print(f"  AP-incident warning (port drop, restart, incident or recent outage): before "
          f"{ap_sig[cases].mean():.0%} of scored isolated outages vs {ap_sig[ctrl].mean():.1%} of ordinary AP-hours")
    A.to_csv(out / "a_isolated_outages.csv", index=False)
    rr, cc_ = np.where(cases)
    L = pd.DataFrame({"boston": hours[cc_].tz_convert(TZ).strftime("%a %b %d %H:00"), "site": site[rr],
                      "ap_name": pd.Series(aps[rr]).map(inv["ap_name"]).values,
                      "warning_before": ap_sig[rr, cc_]})
    L.assign(_t=hours[cc_]).sort_values("_t").drop(columns="_t").to_csv(out / "a_isolated_outage_list.csv", index=False)

    # ---- PART B
    E1 = mass[mass.buildings_same_hour == 1].sort_values("hour_utc").drop_duplicates("event_id")
    bmass = np.zeros(T)
    rows, skipped = [], []
    sites_u = sorted(set(E1.site))
    for s_ in sites_u:
        m_rows = site == s_
        n = max(int(m_rows.sum()), 1)
        b_port = port24[m_rows].sum(0) / n
        b_rest = rest24[m_rows].sum(0) / n
        b_any = any24[m_rows].sum(0) / n
        hrs_mass = sorted(h for x, h in mass_keys if x == s_ and h in c_of.index)
        mm = np.zeros(T)
        mm[[c_of[h] for h in hrs_mass]] = 1
        b_out7 = np.concatenate([[0], np.cumsum(mm)])
        b_out7 = b_out7[idx] - b_out7[np.maximum(idx - 168, 0)]
        sle_b = {c: np.nanmean(np.where(np.isnan(SLE[c][m_rows]), np.nan, SLE[c][m_rows]), axis=0)
                 if m_rows.any() else np.full(T, np.nan) for c in SLE}
        near = np.zeros(T, bool)
        for h in hrs_mass:
            j = c_of[h]
            near[max(j - 24, 0):min(j + 25, T)] = True
        baseline = is_seen & (cov24 >= MIN_COVERAGE) & ~near
        series = {"port drops per AP (24h)": (b_port, 1, cov24), "restarts per AP (24h)": (b_rest, 1, cov24),
                  "incident-hours per AP (24h)": (b_any, 1, cov24),
                  "building outages (past 7d)": (b_out7, 1, cov168),
                  "roaming (24h avg)": (sle_b["roaming"], -1, cov24),
                  "time to connect (24h avg)": (sle_b["time-to-connect"], -1, cov24),
                  "capacity (24h avg)": (sle_b["capacity"], -1, cov24)}
        for e in E1[E1.site == s_].itertuples():
            if e.hour_utc not in c_of.index:
                continue
            j = c_of[e.hour_utc]
            start = pd.Timestamp(e.hour_utc).tz_convert(TZ).strftime("%a %b %d %H:00")
            if cov24[j] < MIN_COVERAGE:
                skipped.append(f"{start} {s_} (only {cov24[j]:.0%} of the prior 24h collected)")
                continue
            r = {"_t": e.hour_utc, "start": start, "building": s_, "label": e.label}
            for name, (ser, direction, cv) in series.items():
                v = ser[j]
                bs = ser[baseline & ~np.isnan(ser)]
                if np.isnan(v) or len(bs) < 24 or cv[j] < MIN_COVERAGE:
                    r[name] = np.nan
                    continue
                worse = (bs < v).mean() if direction > 0 else (bs > v).mean()
                r[name] = round((worse + 0.5 * (bs == v).mean()) * 100)
            rows.append(r)
    B = pd.DataFrame(rows)
    print(f"\nPART B. SINGLE-BUILDING EVENTS: {len(E1)} in total; {len(B)} had enough prior data and are scored.")
    for s_ in skipped:
        print(f"  set aside: {s_}")
    print("Percentile of the 24h BEFORE each event vs the same building's other hours "
          "(50 = normal; 90+ = unusually bad; blank = not enough data)")
    if len(B):
        B = B.sort_values("_t").drop(columns="_t")
        cols = [c for c in B.columns if c not in ("start", "building", "label")]
        print(B.to_string(index=False))
        print("\n  Median percentile / share of scored events at 80th+ percentile:")
        for k in cols:
            v = B[k].dropna()
            print(f"    {k:30} {v.median() if len(v) else float('nan'):5.0f}   "
                  f"{(v >= 80).mean() if len(v) else 0:.0%}   ({len(v)} events)")
        B.to_csv(out / "b_single_building_events.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
