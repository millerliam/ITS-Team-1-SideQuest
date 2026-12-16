#!/usr/bin/env python3
"""
ap_counts.py - how many APs we looked at, and how many had an incident in a week.

  python3 ap_counts.py
  python3 ap_counts.py --min-coverage 0.7     # count weeks with at least 70% of hours collected

Prints:
  1. APs in the Mist inventory, APs with service-level data (and buildings), APs with any incident
  2. Weekly range: across every 7-day window with enough data collected (default 80% of hours),
     the fewest and most APs that had at least one incident - all incidents, and AP-level only
     (building/switch-wide events left out, as in the model; needs planned_events.py run first)
  3. Week by week (Monday-Sunday): hours collected and APs with an incident, to show the gaps

Incident = AP port drop, restart, disconnect or Mist device-down alarm. No API calls.
"""
import argparse
import glob
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402

TZ = "America/New_York"
INC_RE = r"AP_PORT_DOWN|AP_RESTARTED|AP_DISCONNECTED|alarm:device_down"


def event_hours():
    hrs = []
    for f in glob.glob(str(an.MIST / "device_events" / "*" / "device_events_*.json")):
        m = re.search(r"_(\d{8}T\d{4})\.json$", f)
        if m:
            hrs.append(pd.Timestamp(datetime.strptime(m.group(1), "%Y%m%dT%H%M"), tz="UTC"))
    return pd.DatetimeIndex(sorted(set(hrs)))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--min-coverage", type=float, default=0.8,
                    help="share of a week's hours that must have data for it to count (default 0.8)")
    a = pa.parse_args()
    an.SINCE = None

    # ---- 1. totals
    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    inv = pd.read_csv(files[-1]) if files else pd.DataFrame(columns=["ap_mac", "site_name"])
    inv["ap_mac"] = inv.ap_mac.map(an.norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")
    print("Reading data (a minute or two)...")
    sle_aps, sle_sites = set(), set()
    for d in an.load_json_files("sle"):
        sle_sites.add(d.get("site_name"))
        for m in (d.get("metrics") or {}).values():
            for ap in (m.get("impacted-aps") or {}).get("aps") or []:
                sle_aps.add(an.norm_mac(ap.get("ap_mac")))
    inc, _, _ = an.load_incidents()
    inc["ap_mac"] = inc.ap_mac.map(an.norm_mac)
    inc = inc[inc.type.astype(str).str.contains(INC_RE)].drop_duplicates(["ap_mac", "hour", "type"])

    print("\n1. TOTALS")
    print(f"  APs in the Mist inventory (whole network):        {len(inv):,}")
    print(f"  APs with service-level data (analyzed in detail): {len(sle_aps):,} in {len(sle_sites)} buildings")
    print(f"  APs with at least one incident (all data):        {inc.ap_mac.nunique():,}")

    # ---- AP-level incidents (building/switch-wide events left out)
    mf = an.DATA / "analysis" / "planned" / "mass_events.csv"
    if mf.exists() and "site_name" in inv:
        m = pd.read_csv(mf)
        m["hour_utc"] = pd.to_datetime(m.hour_utc, utc=True)
        keys = {(s, h + pd.Timedelta(hours=k)) for s, h in zip(m.site, m.hour_utc) for k in (-1, 0, 1)}
        site = inc.ap_mac.map(inv["site_name"])
        ap_level = inc[[(s, h) not in keys for s, h in zip(site, inc.hour)]]
        print(f"  APs with an AP-level incident (all data):         {ap_level.ap_mac.nunique():,}  "
              "(building/switch-wide events left out)")
    else:
        ap_level = None
        print("  (run planned_events.py first to also count AP-level incidents only)")

    # ---- 2. weekly range over 7-day windows with enough data
    seen = event_hours()
    if not len(seen):
        sys.exit("No event data found.")
    days = pd.date_range(seen.min().tz_convert(TZ).normalize(), seen.max().tz_convert(TZ).normalize(), freq="D")
    seen_local = pd.Series(1, index=seen.tz_convert(TZ))
    inc["day"] = inc.hour.dt.tz_convert(TZ).dt.normalize()
    if ap_level is not None:
        ap_level = ap_level.assign(day=ap_level.hour.dt.tz_convert(TZ).dt.normalize())
    rows = []
    for d0 in days:
        d1 = d0 + pd.Timedelta(days=7)
        cov = seen_local[(seen_local.index >= d0) & (seen_local.index < d1)].sum() / 168
        w = inc[(inc.day >= d0) & (inc.day < d1)]
        r = {"start": d0, "coverage": cov, "aps_any": w.ap_mac.nunique()}
        if ap_level is not None:
            wl = ap_level[(ap_level.day >= d0) & (ap_level.day < d1)]
            r["aps_ap_level"] = wl.ap_mac.nunique()
        rows.append(r)
    W = pd.DataFrame(rows)
    ok = W[W.coverage >= a.min_coverage]
    print(f"\n2. WEEKLY RANGE (7-day windows with at least {a.min_coverage:.0%} of hours collected)")
    if ok.empty:
        print("  No 7-day window has enough data. Try --min-coverage 0.5, or collect more days.")
    else:
        def span(col, label):
            lo, hi = ok.loc[ok[col].idxmin()], ok.loc[ok[col].idxmax()]
            print(f"  {label}: {int(lo[col]):,} to {int(hi[col]):,} APs per week "
                  f"(fewest: week from {lo.start:%b %d}; most: week from {hi.start:%b %d})")
        span("aps_any", "APs with any incident          ")
        if ap_level is not None:
            span("aps_ap_level", "APs with an AP-level incident  ")
        print(f"  Based on {len(ok)} qualifying 7-day window(s), starting "
              + ", ".join(f"{s:%b %d}" for s in ok.start) + ".")
        if len(ok) < 4:
            print("  Few windows qualify because the data is scattered: treat this as a rough range.")

    # ---- 3. week by week
    inc["week"] = inc.day - pd.to_timedelta(inc.day.dt.dayofweek, unit="D")
    weeks = pd.date_range(days.min() - pd.Timedelta(days=days.min().dayofweek), days.max(), freq="7D")
    print("\n3. WEEK BY WEEK (Monday to Sunday)")
    print(f"  {'week of':<10}{'hours collected':>17}{'APs, any incident':>20}" +
          (f"{'APs, AP-level':>16}" if ap_level is not None else ""))
    for wk in weeks:
        cov = seen_local[(seen_local.index >= wk) & (seen_local.index < wk + pd.Timedelta(days=7))].sum()
        n_any = inc[inc.week == wk].ap_mac.nunique()
        line = f"  {wk:%b %d}    {cov:>6} of 168 ({cov / 168:>4.0%}){n_any:>14,}"
        if ap_level is not None:
            al = ap_level[(ap_level.day >= wk) & (ap_level.day < wk + pd.Timedelta(days=7))]
            line += f"{al.ap_mac.nunique():>16,}"
        print(line)
    print("\n  Weeks with little data collected undercount; only well-covered weeks count toward the range.")


if __name__ == "__main__":
    main()
