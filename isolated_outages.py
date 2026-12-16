#!/usr/bin/env python3
"""
isolated_outages.py - look at every isolated AP outage one by one, test our flags on them,
and search for other warning signs.

  python3 isolated_outages.py
  python3 isolated_outages.py --since 2026-11-01

Needs: planned_events.py run first, an AP inventory, analyze.py in the same folder. No API calls.

Isolated outage = AP_DISCONNECTED / device_down for one AP, not inside a mass event.
Scored only when >= 80% of the prior 24h has event data (others are listed but marked).

1. THRESHOLD FLAGS, three ways (so APs with few users still get a fair test):
     24h averages over hours with 3+ clients (the original flags)
     24h averages over hours with 1+ client
     7-day averages over hours with 1+ client
2. EVERY AP EVENT TYPE: share of outages with that event in the prior 24h vs ordinary AP-hours.
3. OTHER CONTEXT: client drop vs the AP's own week, port type, residence hall, time of day.
4. PER-OUTAGE TABLE: each outage with its building, switch, port and the signals that fired.

Writes analysis/isolated/*.csv.
"""
import argparse
import glob
import re
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
TZ = "America/New_York"
OUTAGE_TYPES = {"AP_DISCONNECTED"}
SKIP_TYPES = {"MINIS_TEST_STARTED", "CONNECTIVITY_TEST", "AP_DISCONNECTED", "AP_CONNECTED"}
MIN_COV = 0.8
MIN_CASES = 3


def ts(v):
    v = pd.to_numeric(v, errors="coerce")
    return pd.to_datetime(v.where(v < 1e11, v / 1000), unit="s", utc=True)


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
    pa.add_argument("--first-only", action="store_true",
                    help="score only each AP's FIRST isolated outage (can we warn before an AP fails for the first time?)")
    a = pa.parse_args()
    an.SINCE = a.since
    out = an.DATA / "analysis" / "isolated"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 80)

    mf = an.DATA / "analysis" / "planned" / "mass_events.csv"
    if not mf.exists():
        sys.exit("Run python3 planned_events.py first.")
    mass = pd.read_csv(mf)
    mass["hour_utc"] = pd.to_datetime(mass.hour_utc, utc=True)
    inv = pd.read_csv(sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))[-1])
    inv["ap_mac"] = inv.ap_mac.map(an.norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")

    print("Reading every AP device event (a few minutes)...")
    rows = []
    for batch in an.load_json_files("device_events"):
        for e in batch or []:
            if e.get("device_type") not in (None, "ap"):
                continue
            t = str(e.get("type") or "")
            if t in SKIP_TYPES and t not in OUTAGE_TYPES:
                continue
            rows.append((an.norm_mac(e.get("mac")), e.get("timestamp"), t))
    for batch in an.load_json_files("alarms"):
        for al in batch or []:
            if al.get("type") == "device_down":
                for m in al.get("aps") or al.get("macs") or []:
                    rows.append((an.norm_mac(m), al.get("timestamp"), "AP_DISCONNECTED"))
    ev = pd.DataFrame(rows, columns=["ap_mac", "ts", "type"])
    ev["hour"] = ts(ev.ts).dt.floor("h")
    ev = ev.dropna(subset=["hour"]).drop_duplicates(["ap_mac", "hour", "type"])
    print(f"  {len(ev):,} AP event-hours, {ev.type.nunique()} event types")

    seen = event_hours()
    hours = pd.date_range(seen.min(), seen.max(), freq="h")
    T = len(hours)
    is_seen = hours.isin(seen)
    aps = np.array(sorted(set(inv.index) & set(ev.ap_mac)))
    r_of, c_of = pd.Series(range(len(aps)), index=aps), pd.Series(range(T), index=hours)
    ev = ev[ev.ap_mac.isin(r_of.index) & ev.hour.isin(c_of.index)]
    site = pd.Series(aps).map(inv["site_name"]).fillna("?").values

    idx = np.arange(T)
    cc = np.concatenate([[0], np.cumsum(is_seen)])
    cov24 = (cc[idx] - cc[np.maximum(idx - 24, 0)]) / 24
    ok = (cov24 >= MIN_COV)

    def mat(d):
        M = np.zeros((len(aps), T), dtype=np.int8)
        M[r_of[d.ap_mac].values, c_of[d.hour].values] = 1
        return M

    def before24(M):
        c = np.concatenate([np.zeros((M.shape[0], 1)), np.cumsum(M, 1)], 1)
        return c[:, idx] - c[:, np.maximum(idx - 24, 0)]

    OUT = mat(ev[ev.type.isin(OUTAGE_TYPES)])
    in_mass = np.zeros_like(OUT, dtype=bool)
    for s_, h in set(zip(mass.site, mass.hour_utc)):
        if h in c_of.index:
            in_mass[site == s_, c_of[h]] = True
    iso_all = (OUT == 1) & is_seen[None, :] & ~in_mass
    if a.first_only:
        first = np.zeros_like(iso_all)
        for r_ in np.where(iso_all.any(1))[0]:
            first[r_, np.argmax(iso_all[r_])] = True
        print(f"FIRST-ONLY MODE: keeping each AP's first isolated outage ({int(first.sum())} of {int(iso_all.sum())}).")
        iso_all = first
        out = out / "first_only"
        out.mkdir(parents=True, exist_ok=True)
    cases = iso_all & ok[None, :]
    ctrl = (OUT == 0) & is_seen[None, :] & ok[None, :]
    print(f"\n{int(iso_all.sum())} isolated outage-hours; {int(cases.sum())} on "
          f"{len(set(np.where(cases)[0]))} APs have enough prior data and are scored.")

    def lift(sig, valid=None):
        vc, vk = (cases & valid, ctrl & valid) if valid is not None else (cases, ctrl)
        n = int(vc.sum())
        b, o = (sig[vc].mean() if n else np.nan), (sig[vk].mean() if vk.sum() else np.nan)
        return n, b, o, (b / o if o else np.nan)

    # ---- service levels, three ways
    t, _ = an.load_sle([], fill=True)
    t["hour"] = pd.to_datetime(t.hour, utc=True)
    t["ap_mac"] = t.ap_mac.map(an.norm_mac)
    t = t[t.ap_mac.isin(r_of.index) & t.hour.isin(c_of.index)].sort_values(["ap_mac", "hour"])
    cl = t.est_clients.fillna(0)
    g = t.set_index("hour")
    grids = {}
    for name, minc, win in [("3+ clients, 24h", 3, "24h"), ("1+ client, 24h", 1, "24h"), ("1+ client, 7 days", 1, "168h")]:
        for m in ["roaming", "time-to-connect", "capacity", "coverage"]:
            g["v"] = t[m].where(cl >= minc).values
            r = g.groupby("ap_mac")["v"].rolling(win, closed="left", min_periods=2).mean().reset_index()
            G = np.full((len(aps), T), np.nan)
            G[r_of[r.ap_mac].values, c_of[r.hour].values] = r["v"].values
            grids[(name, m)] = G
    g["v"] = cl.values
    for win in ["24h", "168h"]:
        r = g.groupby("ap_mac")["v"].rolling(win, closed="left", min_periods=1).mean().reset_index()
        G = np.zeros((len(aps), T))
        G[r_of[r.ap_mac].values, c_of[r.hour].values] = r["v"].values
        grids[("clients", win)] = G
    g["v"] = ((t["coverage"] < 0.7) & (cl >= 3)).astype(float).values
    r = g.groupby("ap_mac")["v"].rolling("24h", closed="left", min_periods=1).max().reset_index()
    COV70 = np.full((len(aps), T), np.nan)
    COV70[r_of[r.ap_mac].values, c_of[r.hour].values] = r["v"].values

    print("\n1. THRESHOLD FLAGS, tested three ways (n = outages that had data for that version)")
    rows = []
    thr = {"roaming": 0.90, "time-to-connect": 0.96, "capacity": 0.96}
    for ver in ["3+ clients, 24h", "1+ client, 24h", "1+ client, 7 days"]:
        for m, th in thr.items():
            G = grids[(ver, m)]
            n, b, o, l = lift(G < th, ~np.isnan(G))
            rows.append((f"{m} < {th:.0%}", ver, n, b, o, l))
    n, b, o, l = lift(COV70 >= 1, ~np.isnan(COV70))
    rows.append(("coverage < 70% with 3+ users", "any hour, past 24h", n, b, o, l))
    F = pd.DataFrame(rows, columns=["flag", "version", "n", "before_outages", "ordinary", "lift"])
    print(F.to_string(index=False, formatters={"before_outages": "{:.0%}".format, "ordinary": "{:.1%}".format,
                                               "lift": lambda v: "n/a" if pd.isna(v) else f"{v:.1f}x"}))
    F.to_csv(out / "1_threshold_flags.csv", index=False)

    # ---- every event type
    print(f"\n2. EVERY AP EVENT TYPE in the 24h before (types seen before at least {MIN_CASES} scored outages)")
    rows, B24 = [], {}
    for typ, d in ev[~ev.type.isin(OUTAGE_TYPES)].groupby("type"):
        S = before24(mat(d)) > 0
        n_c = int(S[cases].sum())
        B24[typ] = S
        if n_c < MIN_CASES:
            continue
        b, o = S[cases].mean(), S[ctrl].mean()
        rows.append((typ, n_c, b, o, b / o if o else np.nan))
    S24 = pd.DataFrame(rows, columns=["event_type", "outages_with_it", "before_outages", "ordinary", "lift"]) \
        .sort_values("lift", ascending=False)
    print(S24.to_string(index=False, formatters={"before_outages": "{:.0%}".format, "ordinary": "{:.2%}".format,
                                                 "lift": "{:.1f}x".format}))
    S24.to_csv(out / "2_event_type_lift.csv", index=False)

    # ---- other context
    print("\n3. OTHER CONTEXT")
    c24, c168 = grids[("clients", "24h")], grids[("clients", "168h")]
    drop = (c168 >= 1) & (c24 < 0.25 * c168)
    for name, sig, valid in [
            ("clients in past 24h < 25% of the AP's weekly average", drop, c168 >= 1),
            ("no clients at all in past 24h", c24 == 0, None),
            ("multi-gig (mge) switch port", np.repeat(pd.Series(aps).map(inv.get("switch_port", pd.Series(dtype=str)))
                                                      .fillna("").str.startswith("mge").values[:, None], T, 1), None),
            ("residence hall", np.repeat(pd.Series(site).str.contains("_Res").values[:, None], T, 1), None),
            ("overnight hour (10pm-7am)", np.repeat(np.asarray((hours.tz_convert(TZ).hour >= 22) |
                                                               (hours.tz_convert(TZ).hour < 7))[None, :], len(aps), 0), None),
            ("weekend", np.repeat(np.asarray(hours.tz_convert(TZ).dayofweek >= 5)[None, :], len(aps), 0), None)]:
        n, b, o, l = lift(sig, valid)
        print(f"  {name:55} {b:5.0%} before outages vs {o:6.1%} ordinary   lift {l:4.1f}x   (n={n})")

    # ---- per-outage table
    rr, cj = np.where(iso_all)
    sig_names = {"port drop": B24.get("AP_PORT_DOWN"), "restart": B24.get("AP_RESTARTED")}
    top_types = list(S24[S24.lift >= 3].event_type.head(8))
    P = []
    for r_, j in zip(rr, cj):
        fired = [k for k, S in sig_names.items() if S is not None and S[r_, j]]
        fired += [ty for ty in top_types if ty not in ("AP_PORT_DOWN", "AP_RESTARTED") and B24[ty][r_, j]]
        for m, th in thr.items():
            v = grids[("1+ client, 7 days", m)][r_, j]
            if not np.isnan(v) and v < th:
                fired.append(f"{m} 7d {v:.0%}")
        P.append({"boston_time": hours[j].tz_convert(TZ).strftime("%a %b %d %H:00"), "_t": hours[j],
                  "building": site[r_], "ap_name": inv["ap_name"].get(aps[r_], aps[r_]),
                  "switch": inv["switch_name"].get(aps[r_], "") if "switch_name" in inv else "",
                  "port": inv["switch_port"].get(aps[r_], "") if "switch_port" in inv else "",
                  "prior_24h_collected": f"{cov24[j]:.0%}",
                  "clients_24h_avg": round(c24[r_, j], 1), "clients_week_avg": round(c168[r_, j], 1),
                  "signals_before": ", ".join(fired) or "none"})
    P = pd.DataFrame(P).sort_values("_t").drop(columns="_t")
    P.to_csv(out / "4_each_outage.csv", index=False)
    print(f"\n4. EACH ISOLATED OUTAGE ({len(P)}; 'prior_24h_collected' under 80% = not scored above)")
    print(P.to_string(index=False))
    print(f"\n  Outages with no signal at all: {(P.signals_before == 'none').sum()} of {len(P)}")
    print(f"  Most common buildings: " + ", ".join(f"{k} ({v})" for k, v in Counter(P.building).most_common(5)))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
