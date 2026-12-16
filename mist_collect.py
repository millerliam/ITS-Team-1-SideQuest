#!/usr/bin/env python3
"""
mist_collect.py - pull Juniper Mist data for incident and SLE analysis.

Commands
  discover    sanity check: org, sites, and which SLE metrics are enabled
  inventory   AP list: name, model, firmware, LLDP switch + port        (run daily)
  snapshot    current client count per AP and per band                  (run every 15 min)
  hourly      per-AP SLE, site SLE summaries, alarms, device events     (run hourly)
              --hours N backfills the last N hours, one hour at a time

Options
  --sites "Snell,Curry"   only sites whose name contains one of these (case-insensitive)

Config comes from environment variables (see config.example.sh).
SLE, alarm and event responses are saved as raw JSON so nothing is lost
if we decide to parse them differently later.
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API = "/api/v1"
MIST_HOST = os.environ.get("MIST_HOST", "api.mist.com")
TOKEN = os.environ.get("MIST_TOKEN")
ORG_ID = os.environ.get("MIST_ORG_ID")
DATA = Path(os.environ.get("DATA_DIR", "data")) / "mist"

# Wireless SLE metrics we collect (Mist enables many wired/WAN/call metrics too,
# which would blow the API rate limit). Override with MIST_METRICS="a,b,c".
WIRELESS_METRICS = [m.strip() for m in os.environ.get(
    "MIST_METRICS",
    "time-to-connect,failed-to-connect,coverage,roaming,throughput,"
    "capacity,ap-availability,ap-health").split(",") if m.strip()]
FALLBACK_METRICS = WIRELESS_METRICS


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class Mist:
    def __init__(self):
        if not TOKEN:
            sys.exit("MIST_TOKEN is not set. See config.example.sh.")
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Token {TOKEN}",
                               "Accept": "application/json"})
        self.base = f"https://{MIST_HOST}"
        self.calls = 0

    def get(self, path, params=None):
        if path.startswith("http"):
            url = path
        else:
            url = self.base + (path if path.startswith("/") else "/" + path)
        for attempt in range(8):
            self.calls += 1
            try:
                r = self.s.get(url, params=params, timeout=120)
            except requests.RequestException as ex:  # Wi-Fi blip, VPN drop, timeout
                wait = min(30 * 2 ** attempt, 600)
                log(f"network error ({ex.__class__.__name__}), retrying in {wait}s")
                time.sleep(wait)
                continue
            if r.status_code == 429:  # rate limited
                wait = int(r.headers.get("Retry-After", 60))
                log(f"rate limited, sleeping {wait}s")
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                time.sleep(5 * 2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"gave up after retries: {url}")

    def get_all_pages(self, path, params=None, limit=1000):
        """List endpoints page with ?limit=&page=."""
        params = dict(params or {}, limit=limit)
        out, page = [], 1
        while True:
            params["page"] = page
            batch = self.get(path, params)
            if not isinstance(batch, list):
                return batch
            out.extend(batch)
            if len(batch) < limit:
                return out
            page += 1

    def search_all(self, path, params):
        """Search endpoints return {'results': [...], 'next': '/api/v1/...'}."""
        data = self.get(path, dict(params, limit=1000))
        out = list(data.get("results", []))
        while data.get("next"):
            data = self.get(data["next"])
            out.extend(data.get("results", []))
        return out

    def org_id(self):
        if ORG_ID:
            return ORG_ID
        me = self.get(f"{API}/self")
        orgs = {p["org_id"] for p in me.get("privileges", []) if p.get("org_id")}
        if len(orgs) != 1:
            sys.exit(f"Token sees {len(orgs)} orgs; set MIST_ORG_ID to one of: {orgs}")
        return orgs.pop()

    def sites(self, org, name_filter=None):
        sites = self.get_all_pages(f"{API}/orgs/{org}/sites")
        sites = [s for s in sites if "template" not in s.get("name", "").lower()]
        if name_filter:
            wanted = [w.strip().lower() for w in name_filter.split(",") if w.strip()]
            sites = [s for s in sites
                     if any(w in s.get("name", "").lower() for w in wanted)]
        return sites


# ---------- helpers ----------

def json_path(kind, name, when):
    return DATA / kind / f"{when:%Y-%m-%d}" / f"{name}_{when:%Y%m%dT%H%M}.json"


def save_json(kind, name, obj, when):
    p = json_path(kind, name, when)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(p)  # only appears once fully written
    return p


def append_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def ap_stats(m, site_id):
    return m.get_all_pages(f"{API}/sites/{site_id}/stats/devices", {"type": "ap"})


_metric_cache = {}


def enabled_metrics(m, site_id):
    if site_id in _metric_cache:
        return _metric_cache[site_id]
    try:
        resp = m.get(f"{API}/sites/{site_id}/sle/site/{site_id}/metrics")
        names = (resp.get("enabled") or resp.get("supported") or []) \
            if isinstance(resp, dict) else resp
        names = [n for n in names if n in WIRELESS_METRICS] or FALLBACK_METRICS
    except Exception as ex:
        log(f"  couldn't list SLE metrics for site {site_id} ({ex}); using fallback list")
        names = FALLBACK_METRICS
    _metric_cache[site_id] = names
    return names


# ---------- commands ----------

def cmd_discover(m, org, sites):
    log(f"org: {org}")
    log(f"sites matched: {len(sites)}")
    for s in sorted(sites, key=lambda x: x.get("name", "").lower()):
        print(f"  {s.get('name')}")
    if sites:
        s = sites[0]
        aps = ap_stats(m, s["id"])
        log(f"first site '{s.get('name')}': {len(aps)} APs, "
            f"{sum(a.get('num_clients') or 0 for a in aps)} clients right now")
        log(f"SLE metrics enabled there: {enabled_metrics(m, s['id'])}")
    log(f"API calls used: {m.calls}")


def cmd_inventory(m, org, sites):
    now = datetime.now(timezone.utc)
    rows = []
    for site in sites:
        try:
            aps = ap_stats(m, site["id"])
        except Exception as ex:
            log(f"inventory failed for {site.get('name')}: {ex}")
            continue
        for ap in aps:
            lldp = ap.get("lldp_stat") or {}
            rows.append({
                "date": f"{now:%Y-%m-%d}",
                "site_id": site["id"], "site_name": site.get("name"),
                "ap_id": ap.get("id"), "ap_mac": ap.get("mac"),
                "ap_name": ap.get("name"), "model": ap.get("model"),
                "firmware": ap.get("version"), "map_id": ap.get("map_id"),
                "ip": ap.get("ip"), "status": ap.get("status"),
                "switch_name": lldp.get("system_name"),
                "switch_port": lldp.get("port_id"),
                "switch_mgmt_ip": lldp.get("mgmt_addr"),
            })
    out = DATA / "inventory" / f"aps_{now:%Y-%m-%d}.csv"
    if out.exists():
        out.unlink()
    append_csv(out, rows)
    log(f"inventory: {len(rows)} APs -> {out}  (API calls: {m.calls})")


def cmd_snapshot(m, org, sites):
    now = datetime.now(timezone.utc)
    rows = []
    for site in sites:
        try:
            aps = ap_stats(m, site["id"])
        except Exception as ex:
            log(f"snapshot failed for {site.get('name')}: {ex}")
            continue
        for ap in aps:
            radios = ap.get("radio_stat") or {}
            rows.append({
                "ts_utc": now.isoformat(timespec="seconds"),
                "site_id": site["id"], "site_name": site.get("name"),
                "ap_id": ap.get("id"), "ap_mac": ap.get("mac"),
                "ap_name": ap.get("name"), "status": ap.get("status"),
                "num_clients": ap.get("num_clients"),
                "clients_24": (radios.get("band_24") or {}).get("num_clients"),
                "clients_5": (radios.get("band_5") or {}).get("num_clients"),
                "clients_6": (radios.get("band_6") or {}).get("num_clients"),
            })
    out = DATA / "snapshots" / f"clients_{now:%Y-%m-%d}.csv"
    append_csv(out, rows)
    log(f"snapshot: {len(rows)} APs -> {out}  (API calls: {m.calls})")


def collect_window(m, org, sites, start, end, refresh=False, parts=("summary", "impacted-aps")):
    s, e = int(start.timestamp()), int(end.timestamp())
    skipped = 0
    for site in sites:
        sid = site["id"]
        if not refresh and json_path("sle", f"site_{sid}", start).exists():
            skipped += 1
            continue
        out = {"site_id": sid, "site_name": site.get("name"),
               "start": s, "end": e, "metrics": {}}
        for metric in enabled_metrics(m, sid):
            base = f"{API}/sites/{sid}/sle/site/{sid}/metric/{metric}"
            entry = {}
            for part in parts:
                try:
                    entry[part] = m.get(f"{base}/{part}", {"start": s, "end": e})
                except Exception as ex:
                    entry[part] = {"error": str(ex)}
            out["metrics"][metric] = entry
        save_json("sle", f"site_{sid}", out, start)

    if not refresh and json_path("device_events", "device_events", start).exists():
        log(f"window {start:%Y-%m-%d %H:%M} UTC done: {len(sites) - skipped} sites fetched, "
            f"{skipped} already had (API calls so far: {m.calls})")
        return

    try:
        alarms = m.search_all(f"{API}/orgs/{org}/alarms/search", {"start": s, "end": e})
        save_json("alarms", "alarms", alarms, start)
    except Exception as ex:
        log(f"alarms failed: {ex}")

    try:
        events = m.search_all(f"{API}/orgs/{org}/devices/events/search",
                              {"start": s, "end": e})
    except Exception as ex:
        log(f"org device events failed ({ex}); trying per site")
        events = []
        for site in sites:
            try:
                events += m.search_all(f"{API}/sites/{site['id']}/devices/events/search",
                                       {"start": s, "end": e})
            except Exception as ex2:
                log(f"  events failed for {site.get('name')}: {ex2}")
    save_json("device_events", "device_events", events, start)
    log(f"window {start:%Y-%m-%d %H:%M} UTC done: {len(sites) - skipped} sites fetched, "
        f"{skipped} already had, {len(events)} device events (API calls so far: {m.calls})")


def cmd_hourly(m, org, sites, hours, refresh=False, parts=("summary", "impacted-aps")):
    top = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    t0 = time.time()
    for n, i in enumerate(range(hours, 0, -1), 1):
        start = top - timedelta(hours=i)
        collect_window(m, org, sites, start, start + timedelta(hours=1), refresh, parts)
        if hours > 1:
            left = (time.time() - t0) / n * (hours - n) / 60
            log(f"  progress {n}/{hours} hours, about {left:.0f} min left")
    log("ALL DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["discover", "inventory", "snapshot", "hourly"])
    ap.add_argument("--sites", help="comma-separated site-name substrings to include")
    ap.add_argument("--hours", type=int, default=1, help="hourly: how many past hours")
    ap.add_argument("--refresh", action="store_true",
                    help="hourly: re-fetch hours that were already saved")
    ap.add_argument("--no-summary", action="store_true",
                    help="hourly: skip site-level SLE summaries (halves API calls; "
                         "analyze.py only needs the per-AP data)")
    args = ap.parse_args()

    m = Mist()
    org = m.org_id()
    sites = m.sites(org, args.sites)
    if not sites:
        sys.exit("No sites matched.")

    if args.command == "discover":
        cmd_discover(m, org, sites)
    elif args.command == "inventory":
        cmd_inventory(m, org, sites)
    elif args.command == "snapshot":
        cmd_snapshot(m, org, sites)
    elif args.command == "hourly":
        cmd_hourly(m, org, sites, args.hours, args.refresh,
                   ("impacted-aps",) if args.no_summary else ("summary", "impacted-aps"))


if __name__ == "__main__":
    main()
