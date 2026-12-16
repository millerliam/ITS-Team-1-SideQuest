#!/usr/bin/env python3
"""
outage_impact.py - what happens to coverage, time to connect, etc. AROUND an AP outage.

A down AP has no clients, so Mist records no SLE for it while it is down. The impact
lands on the other APs on the same floor (clients move to farther, busier APs) and on
the building as a whole. This script measures that.

  python3 outage_impact.py --sites "Snell,ISEC,Curry,Marino"
  python3 outage_impact.py --min-minutes 5      # only outages of 5+ minutes (default 2)

Outages = AP_DISCONNECTED -> AP_CONNECTED pairs and device_down -> device_reconnected
alarms. "Floor" uses each AP's map from the latest inventory file; without an
inventory the whole building is used instead.

Note: AP_DISCONNECTED means the AP lost contact with the Mist cloud. Some APs keep
serving clients while disconnected, so outages with no effect on neighbors may be
cloud-only disconnects.
"""
import argparse
import glob

import pandas as pd

import analyze as an

TZ = an.TZ
METRICS = ["coverage", "capacity", "time-to-connect", "failed-to-connect", "roaming"]


def load_long(filt):
    rows = []
    for d in an.load_json_files("sle"):
        site = d.get("site_name") or ""
        if filt and not any(w in site.lower() for w in filt):
            continue
        hour = pd.to_datetime(d["start"], unit="s", utc=True)
        for metric, e in (d.get("metrics") or {}).items():
            if metric not in METRICS:
                continue
            for ap in (e.get("impacted-aps") or {}).get("aps") or []:
                rows.append((site, hour, an.norm_mac(ap.get("ap_mac")), ap.get("name"),
                             metric, ap.get("degraded") or 0, ap.get("total") or 0))
    df = pd.DataFrame(rows, columns=["site", "hour", "ap_mac", "ap_name", "metric",
                                     "degraded", "total"])
    if df.empty:
        raise SystemExit("No SLE data found.")
    return df.drop_duplicates(["ap_mac", "hour", "metric"], keep="last")


def load_areas(df):
    """ap_mac -> area id (floor map if known, else the site)."""
    site_of = df.groupby("ap_mac")["site"].last()
    area = site_of.copy()
    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    floors = 0
    if files:
        inv = pd.concat(pd.read_csv(f) for f in files)
        inv["ap_mac"] = inv["ap_mac"].map(an.norm_mac)
        inv = inv.dropna(subset=["map_id"]).drop_duplicates("ap_mac", keep="last")
        m = inv.set_index("ap_mac")["map_id"]
        known = area.index.intersection(m.index)
        area.loc[known] = site_of.loc[known] + " | floor " + m.loc[known].astype(str).str[:8]
        floors = len(known)
    return area, site_of, floors


def load_outages(macs, min_minutes):
    ev = []
    for batch in an.load_json_files("device_events"):
        for e in batch or []:
            t = e.get("type")
            if t in ("AP_DISCONNECTED", "AP_CONNECTED"):
                mac = an.norm_mac(e.get("mac"))
                if mac in macs:
                    ev.append((mac, e.get("timestamp"), "down" if t == "AP_DISCONNECTED" else "up", "event"))
    for batch in an.load_json_files("alarms"):
        for a in batch or []:
            t = a.get("type")
            if t in ("device_down", "device_reconnected"):
                for m in a.get("aps") or a.get("macs") or []:
                    mac = an.norm_mac(m)
                    if mac in macs:
                        ev.append((mac, a.get("timestamp"), "down" if t == "device_down" else "up", "alarm"))
    ev = pd.DataFrame(ev, columns=["ap_mac", "ts", "kind", "source"])
    if ev.empty:
        return ev
    ts = pd.to_numeric(ev["ts"], errors="coerce")
    ev["time"] = pd.to_datetime(ts.where(ts < 1e11, ts / 1000), unit="s", utc=True)
    ev = ev.dropna(subset=["time"]).sort_values("time")

    out = []
    for mac, g in ev.groupby("ap_mac"):
        start = None
        for _, r in g.iterrows():
            if r.kind == "down" and start is None:
                start = r.time
            elif r.kind == "up" and start is not None:
                out.append((mac, start, r.time))
                start = None
    o = pd.DataFrame(out, columns=["ap_mac", "start", "end"])
    o["minutes"] = (o.end - o.start).dt.total_seconds() / 60
    o = o[o.minutes >= min_minutes]
    # merge overlapping event/alarm records of the same outage
    o = o.sort_values(["ap_mac", "start"])
    merged = []
    for mac, g in o.groupby("ap_mac"):
        cur = None
        for _, r in g.iterrows():
            if cur and r.start <= cur[2]:
                cur[2] = max(cur[2], r.end)
            else:
                if cur:
                    merged.append(cur)
                cur = [mac, r.start, r.end]
        if cur:
            merged.append(cur)
    o = pd.DataFrame(merged, columns=["ap_mac", "start", "end"])
    o["minutes"] = ((o.end - o.start).dt.total_seconds() / 60).round(1)
    return o.reset_index(drop=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--sites")
    pa.add_argument("--min-minutes", type=float, default=2)
    args = pa.parse_args()
    filt = [w.strip().lower() for w in (args.sites or "").split(",") if w.strip()]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    df = load_long(filt)
    area, site_of, floors = load_areas(df)
    df["area"] = df.ap_mac.map(area)
    names = df.dropna(subset=["ap_name"]).groupby("ap_mac")["ap_name"].last()
    print(f"{df.ap_mac.nunique()} APs in {df.site.nunique()} sites; floor known for {floors} APs "
          f"({df.area.nunique()} areas).")
    if not floors:
        print("No inventory found, so 'floor' = whole building. "
              "Run: python3 mist_collect.py inventory --sites ...")

    out = load_outages(set(df.ap_mac), args.min_minutes)
    if out.empty:
        raise SystemExit(f"No outages of {args.min_minutes}+ minutes found.")
    out["site"] = out.ap_mac.map(site_of)
    out["area"] = out.ap_mac.map(area)
    out["ap_name"] = out.ap_mac.map(names)
    print(f"{len(out)} outages of {args.min_minutes:g}+ minutes on {out.ap_mac.nunique()} APs "
          f"(median {out.minutes.median():.0f} min, longest {out.minutes.max():.0f} min).")

    # Sums per area/hour/metric and per AP/hour/metric, so we can drop the down AP
    area_sum = df.groupby(["area", "hour", "metric"])[["degraded", "total"]].sum()
    ap_val = df.set_index(["ap_mac", "hour", "metric"])[["degraded", "total"]]
    site_sum = df.groupby(["site", "hour", "metric"])[["degraded", "total"]].sum()

    def sle(s):
        return (1 - s.degraded / s.total).where(s.total > 0)

    # Normal = median SLE for that area (or site) at that hour of day, on hours with no outage
    out_hours = set()
    for _, r in out.iterrows():
        for h in pd.date_range(r.start.floor("h"), r.end.floor("h"), freq="h"):
            out_hours.add((r.area, h))
            out_hours.add((r.site, h))

    def baseline(sums, key):
        s = sle(sums).rename("sle").reset_index()
        s["hod"] = s.hour.dt.tz_convert(TZ).dt.hour
        s = s[[(k, h) not in out_hours for k, h in zip(s[key], s.hour)]]
        return s.groupby([key, "metric", "hod"])["sle"].median()

    base_area = baseline(area_sum, "area")
    base_site = baseline(site_sum, "site")

    def reference(sums, key, base):
        """Average gap from 'normal' in hours with no outage, the noise level to compare against."""
        s = sle(sums).rename("sle").reset_index()
        s["hod"] = s.hour.dt.tz_convert(TZ).dt.hour
        s = s[[(k, h) not in out_hours for k, h in zip(s[key], s.hour)]]
        b = base.reindex(pd.MultiIndex.from_frame(s[[key, "metric", "hod"]])).values
        s["gap"] = s["sle"].values - b
        return s.groupby("metric")["gap"].mean()

    refs = {"floor": reference(area_sum, "area", base_area),
            "building": reference(site_sum, "site", base_site)}

    recs = []
    for i, r in out.iterrows():
        h0, h1 = r.start.floor("h"), r.end.floor("h")
        for k in range(-2, int((h1 - h0) / pd.Timedelta(hours=1)) + 3):
            h = h0 + pd.Timedelta(hours=k)
            phase = "before" if h < h0 else ("during" if h <= h1 else "after")
            label = f"{k:+d}h" if phase == "before" else (
                "during" if phase == "during" else f"+{int((h - h1) / pd.Timedelta(hours=1))}h after")
            hod = h.tz_convert(TZ).hour
            for m in METRICS:
                rec = {"outage": i, "phase": label, "metric": m}
                if (r.area, h, m) in area_sum.index:
                    s = area_sum.loc[(r.area, h, m)]
                    deg, tot = s.degraded, s.total
                    if (r.ap_mac, h, m) in ap_val.index:   # leave the down AP out
                        a = ap_val.loc[(r.ap_mac, h, m)]
                        deg, tot = deg - a.degraded, tot - a.total
                    b = base_area.get((r.area, m, hod))
                    if tot > 0 and b is not None:
                        rec["floor"] = (1 - deg / tot) - b
                if (r.site, h, m) in site_sum.index:
                    s = site_sum.loc[(r.site, h, m)]
                    b = base_site.get((r.site, m, hod))
                    if s.total > 0 and b is not None:
                        rec["building"] = (1 - s.degraded / s.total) - b
                recs.append(rec)
    R = pd.DataFrame(recs)
    order = ["-2h", "-1h", "during", "+1h after", "+2h after"]

    for col, title in [("floor", "OTHER APs ON THE SAME FLOOR" if floors else "OTHER APs IN THE BUILDING"),
                       ("building", "WHOLE BUILDING")]:
        if col not in R:
            continue
        t = R.pivot_table(index="phase", columns="metric", values=col, aggfunc="mean") * 100
        t = t.reindex([o for o in order if o in t.index])[[m for m in METRICS if m in t.columns]]
        t.loc["(typical hour, no outage)"] = (refs[col] * 100).reindex(t.columns)
        print(f"\n{title}: SLE vs normal for that hour of day, percentage points (negative = worse)")
        print(t.round(1).to_string())

    # Per-outage table
    during = R[R.phase == "during"].pivot_table(index="outage", columns="metric",
                                                values="floor" if "floor" in R else "building",
                                                aggfunc="mean") * 100
    show = out.join(during.round(1))
    show["start"] = show.start.dt.tz_convert(TZ).dt.strftime("%a %m-%d %H:%M")
    cols = ["site", "ap_name", "start", "minutes"] + [m for m in ["coverage", "time-to-connect",
                                                                  "roaming", "capacity"] if m in show]
    print(f"\nLongest outages, with the {'floor' if floors else 'building'}'s change during each "
          f"(points vs normal):")
    print(show.sort_values("minutes", ascending=False)[cols].head(15).to_string(index=False))

    an.OUT.mkdir(parents=True, exist_ok=True)
    show.to_csv(an.OUT / "outages.csv", index=False)
    R.to_csv(an.OUT / "outage_impact_long.csv", index=False)
    print(f"\nSaved {an.OUT / 'outages.csv'}")


if __name__ == "__main__":
    main()
