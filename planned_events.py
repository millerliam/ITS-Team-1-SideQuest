#!/usr/bin/env python3
"""
planned_events.py - label mass AP outages as planned work, network-wide events, or unexplained.

  python3 planned_events.py                 # all data on disk
  python3 planned_events.py --since 2026-11-01

A MASS EVENT is an hour when 10+ APs in one building (or 5+ on one switch) had an
outage (AP_DISCONNECTED or Mist device_down alarm).

For each mass event we look at every OTHER device event in the same building within
2 hours (before or after) for signs of planned work:
  - configuration changed by a person (CONFIG_CHANGED_BY_USER, commit_user, config_diff)
  - firmware upgrades (switch or AP, including Mist-pushed AP upgrades)
  - switch or gateway restarts (recorded separately)
Labels (first match wins):
  planned (admin change) - a person changed switch/AP config, or firmware was upgraded, nearby
  network-wide           - 3+ buildings had mass outages in the same hour (upstream or cloud-connection
                           event, not individual AP failures)
  switch rebooted        - a switch restarted nearby, no admin change (planned or failure: kept)
  switch port group      - 3-4 APs on one switch dropped together (shared ports/power/patch panel: kept)
  overnight, no evidence - 10pm to 7am Boston time, nothing found (probably planned)
  unexplained            - daytime, nothing found (candidate real failure: kept)
AP_RESTARTED / AP_CONFIGURED are NOT evidence: every AP does these when it comes back.

Back-to-back hours in the same building are merged into one event and labeled by the
strongest evidence in any of its hours.

Writes $DATA_DIR/analysis/planned/mass_events.csv (one row per event-hour),
mass_events_merged.csv (one row per event) and
planned_hours.csv, which outage_forecast.py --exclude-planned reads.
These are educated guesses from the data, not the change calendar: confirm when possible.
"""
import argparse
import glob
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402

TZ = "America/New_York"
OUTAGE_TYPES = {"AP_DISCONNECTED"}
OUTAGE_ALARMS = {"device_down"}
# Evidence of planned work: a person changed config, or firmware was upgraded.
ADMIN_TYPE = re.compile(r"CONFIG_CHANGED_BY_USER|UPGRADE|FIRMWARE|COMMIT", re.I)
# A switch rebooted: could be planned or a failure, so it gets its own label and is kept.
SWITCH_REBOOT = re.compile(r"^(SW|GW)_.*(RESTART|REBOOT)", re.I)
# What any AP does when it comes back after going down - NOT evidence of planned work.
IGNORE_TYPE = re.compile(r"^AP_(DISCONNECTED|CONNECTED|PORT_DOWN|PORT_UP|RRM_ACTION|CONFIG_CHANGED_BY_RRM|"
                         r"RESTARTED|CONFIGURED|RECONFIGURED)$|^SW_CONFIGURED$|ME_CONFIG_GENERATED|"
                         r"MINIS_TEST|CONNECTIVITY_TEST|RADIUS", re.I)
NETWORK_WIDE_BUILDINGS = 3
WINDOW_H = 2
SITE_MIN, SWITCH_MIN = 10, 5
GROUP_MIN = 3   # 3-4 APs down together on one switch = a switch port group


def ts(v):
    v = pd.to_numeric(v, errors="coerce")
    return pd.to_datetime(v.where(v < 1e11, v / 1000), unit="s", utc=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--since", help="YYYY-MM-DD; default = everything on disk")
    a = pa.parse_args()
    an.SINCE = a.since
    out = an.DATA / "analysis" / "planned"
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(an.MIST / "inventory" / "aps_*.csv")))
    if not files:
        sys.exit("No inventory file. Run: python3 mist_collect.py inventory")
    inv = pd.read_csv(files[-1])
    inv["ap_mac"] = inv["ap_mac"].map(an.norm_mac)
    inv = inv.drop_duplicates("ap_mac").set_index("ap_mac")

    print("Reading device events...")
    ap_out, other = [], []
    for batch in an.load_json_files("device_events"):
        for e in batch or []:
            t = str(e.get("type") or "")
            if t in OUTAGE_TYPES:
                ap_out.append((an.norm_mac(e.get("mac")), e.get("timestamp")))
            else:
                if e.get("config_diff") or e.get("commit_user"):
                    kind = "admin"                       # a person's change always counts
                elif IGNORE_TYPE.search(t):
                    continue
                elif ADMIN_TYPE.search(t):
                    kind = "admin"
                elif SWITCH_REBOOT.search(t):
                    kind = "switch_reboot"
                else:
                    continue
                other.append((e.get("site_id"), e.get("timestamp"), t, kind, e.get("commit_user") or ""))
    for batch in an.load_json_files("alarms"):
        for al in batch or []:
            if al.get("type") in OUTAGE_ALARMS:
                for m in al.get("aps") or al.get("macs") or []:
                    ap_out.append((an.norm_mac(m), al.get("timestamp")))

    o = pd.DataFrame(ap_out, columns=["ap_mac", "ts"]).dropna()
    o["time"] = ts(o["ts"])
    o["hour"] = o["time"].dt.floor("h")
    o = o.drop_duplicates(["ap_mac", "hour"])
    o["site_id"] = o.ap_mac.map(inv["site_id"])
    o["site"] = o.ap_mac.map(inv["site_name"])
    o["switch"] = o.ap_mac.map(inv["switch_name"])
    o = o.dropna(subset=["site_id"])

    ev = pd.DataFrame(other, columns=["site_id", "ts", "type", "kind", "user"]).dropna(subset=["site_id"])
    ev["time"] = ts(ev["ts"])
    print(f"  {len(o):,} AP outage-hours; {(ev.kind == 'admin').sum():,} admin-change/upgrade events; "
          f"{(ev.kind == 'switch_reboot').sum():,} switch reboots")
    if len(ev):
        print("  event types used as evidence:",
              ", ".join(f"{t} ({n})" for t, n in Counter(ev.type).most_common(8)))

    by_site = o.groupby(["site_id", "site", "hour"]).ap_mac.nunique().rename("aps").reset_index()
    by_sw = o.dropna(subset=["switch"]).groupby(["site_id", "site", "switch", "hour"]).ap_mac.nunique()
    sw_hits = by_sw[by_sw >= SWITCH_MIN].reset_index()[["site_id", "site", "hour"]].drop_duplicates()
    mass = pd.concat([by_site[by_site.aps >= SITE_MIN][["site_id", "site", "hour"]], sw_hits]).drop_duplicates()
    mass = mass.merge(by_site, on=["site_id", "site", "hour"], how="left")
    mass["port_group"] = False
    small = by_sw[(by_sw >= GROUP_MIN) & (by_sw < SWITCH_MIN)].reset_index()
    small = small.merge(mass[["site_id", "hour"]], on=["site_id", "hour"], how="left", indicator=True)
    small = small[small._merge == "left_only"].drop(columns="_merge")
    if len(small):
        small = small.groupby(["site_id", "site", "hour"]).agg(aps=("ap_mac", "sum"), switch=("switch", "first")).reset_index()
        small["port_group"] = True
        mass = pd.concat([mass, small[["site_id", "site", "hour", "aps", "port_group"]]], ignore_index=True)
    if mass.empty:
        print("No mass events found.")
        return

    buildings_per_hour = mass[~mass.port_group].groupby("hour").site.nunique()
    rows = []
    for r in mass.itertuples():
        near = ev[(ev.site_id == r.site_id) & (ev.time >= r.hour - pd.Timedelta(hours=WINDOW_H)) &
                  (ev.time < r.hour + pd.Timedelta(hours=1 + WINDOW_H))]
        local = r.hour.tz_convert(TZ)
        overnight = local.hour >= 22 or local.hour < 7
        admin = near[near.kind == "admin"]
        reboot = near[near.kind == "switch_reboot"]
        n_bldg = int(buildings_per_hour.get(r.hour, 1))
        if len(admin):
            label = "planned (admin change)"
        elif r.port_group:
            label = "switch port group"
        elif n_bldg >= NETWORK_WIDE_BUILDINGS:
            label = "network-wide"
        elif len(reboot):
            label = "switch rebooted"
        elif overnight:
            label = "overnight, no evidence"
        else:
            label = "unexplained"
        users = sorted({u for u in near.user if u})
        rows.append({"site": r.site, "site_id": r.site_id, "hour_utc": r.hour, "boston_time": local.strftime("%a %b %d %H:00"),
                     "aps_down": int(r.aps), "buildings_same_hour": n_bldg, "label": label,
                     "evidence_events": len(near),
                     "evidence_types": ", ".join(f"{t} ({n})" for t, n in Counter(near.type).most_common(4)),
                     "config_users": ", ".join(users)})
    M = pd.DataFrame(rows).sort_values(["site_id", "hour_utc"]).reset_index(drop=True)

    # Merge back-to-back hours in the same building into one event, labeled by its strongest evidence.
    priority = {"planned (admin change)": 0, "network-wide": 1, "switch rebooted": 2,
                "switch port group": 2.5, "overnight, no evidence": 3, "unexplained": 4}
    new_event = (M.site_id != M.site_id.shift()) | (M.hour_utc - M.hour_utc.shift() > pd.Timedelta(hours=1))
    M["event_id"] = new_event.cumsum()
    M["hour_label"] = M["label"]
    best = M.groupby("event_id")["label"].agg(lambda s: min(s, key=priority.get))
    M["label"] = M.event_id.map(best)
    M = M.sort_values("hour_utc").reset_index(drop=True)
    M.to_csv(out / "mass_events.csv", index=False)
    E = M.groupby("event_id").agg(start=("boston_time", "first"), site=("site", "first"), hours=("hour_utc", "size"),
                                  max_aps=("aps_down", "max"), label=("label", "first"),
                                  evidence=("evidence_types", lambda s: "; ".join(x for x in s if x)[:70]))
    E = E.loc[M.drop_duplicates("event_id").event_id]
    E.to_csv(out / "mass_events_merged.csv", index=False)
    M[["site", "site_id", "hour_utc", "label"]].to_csv(out / "planned_hours.csv", index=False)

    tot = o.ap_mac.count()
    in_mass = o.merge(M[["site_id", "hour_utc", "label"]], left_on=["site_id", "hour"],
                      right_on=["site_id", "hour_utc"], how="left")
    print(f"\n{len(E)} mass events ({len(M)} event-hours) covering {in_mass.label.notna().sum():,} of {tot:,} AP outage-hours "
          f"({in_mass.label.notna().mean():.0%}).")
    print("\nAP outage-hours by label:")
    print(in_mass.label.fillna("isolated (not a mass event)").value_counts().to_string())
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print("\nMass events (back-to-back hours in the same building merged):")
    print(E.to_string(index=False))
    print("\nEvents by label:")
    print(E.label.value_counts().to_string())
    print(f"\nSaved {out / 'mass_events.csv'}")
    print("Next: python3 outage_forecast.py evaluate --exclude-planned")


if __name__ == "__main__":
    main()
