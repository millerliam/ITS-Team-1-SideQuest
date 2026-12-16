#!/usr/bin/env python3
"""
deep_dive.py - look closer at port flaps and RADIUS timeouts using data already collected.

  python3 deep_dive.py                     # all collected sites
  python3 deep_dive.py --sites "Snell"     # only matching sites
  python3 deep_dive.py --top 10            # how many APs to detail (default 8)

Part A  Port flaps: which port, how long each outage lasts, time of day, and which
        APs go down at the same moment (a strong sign of a shared switch or power).
Part B  RADIUS timeouts: where and when, and whether time to connect is worse then.

Safe to run while mist_collect.py is still collecting.
"""
import argparse
import re
from collections import Counter
from itertools import combinations

import pandas as pd

import analyze as an

TZ = an.TZ


def load_events(macs):
    rows = []
    for batch in an.load_json_files("device_events"):
        for e in batch or []:
            mac = an.norm_mac(e.get("mac") or e.get("ap"))
            if mac not in macs:
                continue
            text = str(e.get("text") or "")
            port = e.get("port_id") or e.get("port")
            if not port:
                m = re.search(r"\b(eth\d+|lan\d+|module\d+)\b", text, re.I)
                port = m.group(1).lower() if m else ""
            rows.append({"ap_mac": mac, "type": str(e.get("type")),
                         "ts": e.get("timestamp"), "port": port, "text": text[:120]})
    ev = pd.DataFrame(rows, columns=["ap_mac", "type", "ts", "port", "text"])
    if ev.empty:
        return ev
    ts = pd.to_numeric(ev["ts"], errors="coerce")
    ts = ts.where(ts < 1e11, ts / 1000)
    ev["time"] = pd.to_datetime(ts, unit="s", utc=True)
    ev = ev.dropna(subset=["time"]).drop_duplicates(["ap_mac", "type", "ts", "port"])
    return ev.sort_values("time")


def bar(n, scale):
    return "#" * max(1 if n else 0, round(n * scale))


def part_a(ev, names, sites, top_n):
    print("\n" + "=" * 70 + "\nPART A. PORT FLAPS\n" + "=" * 70)
    downs = ev[ev.type == "AP_PORT_DOWN"].copy()
    ups = ev[ev.type == "AP_PORT_UP"]
    if downs.empty:
        print("No AP_PORT_DOWN events for these APs.")
        return

    # Outage length: each DOWN paired with the next UP on the same AP (and port, if known)
    durs = []
    for (mac, port), d in downs.groupby(["ap_mac", "port"]):
        u = ups[(ups.ap_mac == mac) & ((ups.port == port) | (port == ""))]["time"].sort_values()
        for t in d["time"]:
            nxt = u[u >= t]
            durs.append((mac, port, t, (nxt.iloc[0] - t).total_seconds() if len(nxt) else None))
    dur = pd.DataFrame(durs, columns=["ap_mac", "port", "time", "down_seconds"])

    per_ap = dur.groupby("ap_mac").agg(
        flaps=("time", "size"),
        ports=("port", lambda s: ",".join(sorted({p for p in s if p})) or "?"),
        median_down_s=("down_seconds", "median"),
        max_down_s=("down_seconds", "max"),
        first=("time", "min"), last=("time", "max"))
    per_ap.insert(0, "site", per_ap.index.map(sites))
    per_ap.insert(1, "ap_name", per_ap.index.map(names))
    per_ap = per_ap.sort_values("flaps", ascending=False)
    top = per_ap.head(top_n)

    print(f"\n{len(dur)} port-down events on {len(per_ap)} APs. Top {len(top)}:")
    show = top.copy()
    show["median_down_s"] = show["median_down_s"].round(0)
    show["max_down_s"] = show["max_down_s"].round(0)
    show["first"] = show["first"].dt.tz_convert(TZ).dt.strftime("%a %m-%d %H:%M")
    show["last"] = show["last"].dt.tz_convert(TZ).dt.strftime("%a %m-%d %H:%M")
    print(show.to_string(index=False))
    print("\n  ports: which AP port went down ('?' = not stated in the event).")
    print("  median_down_s: typical outage length in seconds.")

    sample = ev[(ev.type == "AP_PORT_DOWN") & (ev.ap_mac == top.index[0])]["text"].head(3)
    if len(sample) and sample.str.len().sum():
        print(f"\n  Example event text for {top.iloc[0].ap_name}:")
        for t in sample:
            print(f"    {t}")

    # Time of day (Boston) for the top APs
    td = dur[dur.ap_mac.isin(top.index)].copy()
    hours = td["time"].dt.tz_convert(TZ).dt.hour.value_counts().reindex(range(24), fill_value=0)
    local = td["time"].dt.tz_convert(TZ)
    days = local.dt.normalize().value_counts().sort_index()
    days.index = days.index.strftime("%a %m-%d")
    scale = 40 / max(hours.max(), 1)
    print(f"\nWhen the top {len(top)} APs flap, by hour of day (Boston time):")
    for h, n in hours.items():
        print(f"  {h:02d}:00 {n:4d} {bar(n, scale)}")
    scale = 40 / max(days.max(), 1)
    print("\nBy day:")
    for d, n in days.items():
        print(f"  {d} {n:4d} {bar(n, scale)}")

    # Simultaneous flaps: different APs going down within 2 minutes of each other
    d2 = dur.sort_values("time")[["ap_mac", "time"]].reset_index(drop=True)
    pairs = Counter()
    group_sizes = []
    i = 0
    while i < len(d2):
        j = i
        while j + 1 < len(d2) and d2.time[j + 1] - d2.time[i] <= pd.Timedelta(minutes=2):
            j += 1
        aps = sorted(set(d2.ap_mac[i:j + 1]))
        if len(aps) >= 2:
            group_sizes.append(len(aps))
            for a, b in combinations(aps, 2):
                pairs[(a, b)] += 1
        i = j + 1
    print(f"\nAPs going down together (within 2 minutes): {len(group_sizes)} moments "
          f"where 2+ APs dropped at once" +
          (f", up to {max(group_sizes)} APs at a time." if group_sizes else "."))
    if pairs:
        print("Pairs that dropped together most often:")
        for (a, b), n in pairs.most_common(12):
            print(f"  {n:4d}x  {names.get(a, a):22} + {names.get(b, b):22} ({sites.get(a, '')})")
        print("  APs that repeatedly drop together very likely share a switch, cable path or power.")


def part_b(ev, table, sites):
    print("\n" + "=" * 70 + "\nPART B. RADIUS TIMEOUTS\n" + "=" * 70)
    rt = ev[ev.type == "AP_RADIUS_SERVER_HARD_TIMEOUT"].copy()
    if rt.empty:
        print("No RADIUS timeouts for these APs.")
        return
    rt["site"] = rt.ap_mac.map(sites)
    rt["hour"] = rt["time"].dt.floor("h")
    print(f"\n{len(rt)} RADIUS hard timeouts on {rt.ap_mac.nunique()} APs.")
    print("\nBy site:")
    print(rt.groupby("site").agg(timeouts=("ts", "size"), aps=("ap_mac", "nunique"))
          .sort_values("timeouts", ascending=False).to_string())

    hours = rt["time"].dt.tz_convert(TZ).dt.hour.value_counts().reindex(range(24), fill_value=0)
    scale = 40 / max(hours.max(), 1)
    print("\nBy hour of day (Boston time):")
    for h, n in hours.items():
        print(f"  {h:02d}:00 {n:5d} {bar(n, scale)}")

    srv = rt["text"].str.extract(r"(\d{1,3}(?:\.\d{1,3}){3})")[0].value_counts()
    if len(srv):
        print("\nServer addresses mentioned in the events:")
        for s, n in srv.head(5).items():
            print(f"  {n:6d}  {s}")

    # Time to connect: AP-hours with a timeout vs the same AP's other hours
    if "time-to-connect" in table:
        t = table[["ap_mac", "hour", "time-to-connect", "failed-to-connect"]].copy() \
            if "failed-to-connect" in table else table[["ap_mac", "hour", "time-to-connect"]].copy()
        hit = rt.groupby(["ap_mac", "hour"]).size().rename("timeouts")
        t = t.merge(hit, left_on=["ap_mac", "hour"], right_index=True, how="left")
        t["timeouts"] = t["timeouts"].fillna(0)
        t = t[t.ap_mac.isin(rt.ap_mac.unique())]
        cols = [c for c in ["time-to-connect", "failed-to-connect"] if c in t]
        with_t = t[t.timeouts > 0][cols].mean() * 100
        without = t[t.timeouts == 0][cols].mean() * 100
        print("\nOn APs that ever had a timeout, average SLE (%):")
        print(f"  {'':28}" + "".join(f"{c:>20}" for c in cols))
        print(f"  {'hours WITH a RADIUS timeout':28}" + "".join(f"{v:20.1f}" for v in with_t))
        print(f"  {'hours without':28}" + "".join(f"{v:20.1f}" for v in without))
        print("  A clearly lower 'WITH' row means the timeouts are hurting logins.")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--sites")
    pa.add_argument("--top", type=int, default=8)
    args = pa.parse_args()
    filt = [w.strip().lower() for w in (args.sites or "").split(",") if w.strip()]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    table, _ = an.load_sle(filt)
    names = table.dropna(subset=["ap_name"]).groupby("ap_mac")["ap_name"].last().to_dict()
    sites = table.groupby("ap_mac")["site"].last().to_dict()
    print(f"Loaded {len(names)} APs in {table.site.nunique()} sites, "
          f"{table.hour.nunique()} hours of SLE data.")

    ev = load_events(set(sites))
    if ev.empty:
        raise SystemExit("No device events found for these APs.")
    part_a(ev, names, sites, args.top)
    part_b(ev, table, sites)


if __name__ == "__main__":
    main()
