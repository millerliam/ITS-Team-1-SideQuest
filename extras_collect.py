#!/usr/bin/env python3
"""
extras_collect.py - small, cheap Mist pulls that fill gaps in the analysis.

  python3 extras_collect.py audit --days 30     # admin audit log: who changed what, when
  python3 extras_collect.py ports               # switch port stats (errors, PoE, speed, up/down)
  python3 extras_collect.py switches            # switch inventory + uptime, per building
  python3 extras_collect.py all --days 30       # all three

Cost: audit is a few calls per page of 1,000 entries; ports is a few calls for the whole
org; switches is one call per building (~150). Each command prints how many calls it used.
Run 'ports' today and again tomorrow: comparing the counters shows which ports gained errors.

Saves raw JSON plus a CSV summary under $DATA_DIR/mist/extras/.
Uses the same config as mist_collect.py (source config.sh first).
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import mist_collect as mc

OUT = mc.DATA / "extras"


def save(kind, obj, rows=None):
    now = datetime.now(timezone.utc)
    d = OUT / kind
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{kind}_{now:%Y%m%dT%H%M}.json"
    p.write_text(json.dumps(obj))
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(p.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return p


def flat(d, keep):
    return {k: (json.dumps(d[k]) if isinstance(d.get(k), (dict, list)) else d.get(k)) for k in keep if k in d}


def cmd_audit(m, org, days):
    end = int(time.time())
    start = end - days * 86400
    out, page = [], 1
    while True:
        try:
            r = m.get(f"{mc.API}/orgs/{org}/logs", {"start": start, "end": end, "limit": 1000, "page": page})
        except Exception as ex:
            print(f"audit log failed: {ex}")
            break
        batch = r.get("results", r if isinstance(r, list) else [])
        out += batch
        if len(batch) < 1000:
            break
        page += 1
    rows = [flat(x, ["timestamp", "admin_name", "message", "site_id", "src_ip", "id"]) for x in out]
    for x in rows:
        if x.get("timestamp"):
            x["time_utc"] = datetime.fromtimestamp(float(x["timestamp"]), timezone.utc).isoformat()
    p = save("audit", out, rows)
    print(f"audit: {len(out):,} admin actions over {days} days -> {p}  (API calls so far: {m.calls})")


def cmd_ports(m, org):
    try:
        res = m.search_all(f"{mc.API}/orgs/{org}/stats/ports/search", {})
    except Exception as ex:
        print(f"port stats failed ({ex}). Your switches may not be managed by Mist; SolarWinds is the fallback.")
        return
    keep = ["mac", "port_id", "port_mac", "device_type", "site_id", "up", "speed", "full_duplex",
            "rx_errors", "tx_errors", "rx_bytes", "tx_bytes", "rx_pkts", "tx_pkts", "poe_on", "poe_mode",
            "power_draw", "neighbor_mac", "neighbor_system_name", "neighbor_port_desc", "last_flapped", "mac_count"]
    rows = [flat(x, keep) for x in res]
    p = save("ports", res, rows)
    errs = sum(1 for r in rows if (r.get("rx_errors") or 0) or (r.get("tx_errors") or 0))
    print(f"ports: {len(rows):,} switch ports, {errs:,} with nonzero error counters -> {p}  (API calls so far: {m.calls})")


def cmd_switches(m, org, sites):
    out, rows = [], []
    for s in sites:
        try:
            st = m.get_all_pages(f"{mc.API}/sites/{s['id']}/stats/devices", {"type": "switch"})
        except Exception as ex:
            print(f"  {s.get('name')}: failed ({ex})")
            continue
        for sw in st if isinstance(st, list) else []:
            sw["site_name"] = s.get("name")
            out.append(sw)
            rows.append(flat(sw, ["site_name", "site_id", "name", "hostname", "mac", "model", "version",
                                  "status", "uptime", "last_seen", "ip", "num_clients"]))
    p = save("switches", out, rows)
    print(f"switches: {len(rows):,} switches across {len(sites)} buildings -> {p}  (API calls so far: {m.calls})")


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("what", choices=["audit", "ports", "switches", "all"])
    pa.add_argument("--days", type=int, default=30, help="audit: days of history (default 30)")
    pa.add_argument("--sites", help="switches: building-name fragments, default all")
    a = pa.parse_args()
    m = mc.Mist()
    org = m.org_id()
    if a.what in ("audit", "all"):
        cmd_audit(m, org, a.days)
    if a.what in ("ports", "all"):
        cmd_ports(m, org)
    if a.what in ("switches", "all"):
        cmd_switches(m, org, m.sites(org, a.sites))
    print(f"Total API calls: {m.calls}")


if __name__ == "__main__":
    main()
