#!/usr/bin/env python3
"""
sw_collect.py - pull SolarWinds (Orion) events and alert history.

  python sw_collect.py            # yesterday + today so far
  python sw_collect.py --days 30  # backfill the last 30 days

Writes one CSV per day per query under $DATA_DIR/solarwinds/.
NOTE: check whether your Orion server stores these timestamps in UTC or local
time before joining with Mist data (Mist is UTC).
"""
import argparse
import csv
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import urllib3
from orionsdk import SwisClient

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DATA = Path(os.environ.get("DATA_DIR", "data")) / "solarwinds"

QUERIES = {
    # Node/interface up-down, reboots, threshold events, etc.
    "events": """
        SELECT e.EventID, e.EventTime, e.EventType, et.Name AS EventTypeName,
               e.Message, e.NetObjectType, e.NetObjectID,
               e.NetworkNode AS NodeID, n.Caption AS NodeName, n.IP_Address
        FROM Orion.Events e
        LEFT JOIN Orion.EventTypes et ON e.EventType = et.EventType
        LEFT JOIN Orion.Nodes n ON e.NetworkNode = n.NodeID
        WHERE e.EventTime >= @start AND e.EventTime < @end
    """,
    # Alerts that fired / reset, with the alert's name and what it fired on.
    "alerts": """
        SELECT ah.AlertHistoryID, ah.TimeStamp, ah.EventType, ah.Message,
               ao.EntityCaption, ao.EntityType, ao.RelatedNodeCaption,
               ac.Name AS AlertName, ac.Severity
        FROM Orion.AlertHistory ah
        JOIN Orion.AlertObjects ao ON ah.AlertObjectID = ao.AlertObjectID
        JOIN Orion.AlertConfigurations ac ON ao.AlertID = ac.AlertID
        WHERE ah.TimeStamp >= @start AND ah.TimeStamp < @end
    """,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1)
    args = ap.parse_args()

    host, user, pw = (os.environ.get(k) for k in ("SW_HOST", "SW_USER", "SW_PASS"))
    if not all([host, user, pw]):
        sys.exit("Set SW_HOST, SW_USER and SW_PASS. See config.example.sh.")
    verify = os.environ.get("SW_VERIFY_TLS", "false").lower() == "true"
    swis = SwisClient(host, user, pw, verify=verify)

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    for i in range(args.days, -1, -1):
        start = today - timedelta(days=i)
        end = start + timedelta(days=1)
        for name, q in QUERIES.items():
            try:
                rows = swis.query(q, start=start.strftime("%Y-%m-%dT%H:%M:%S"),
                                  end=end.strftime("%Y-%m-%dT%H:%M:%S"))["results"]
            except Exception as ex:
                print(f"{name} {start:%Y-%m-%d} failed: {ex}")
                continue
            out = DATA / name / f"{name}_{start:%Y-%m-%d}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", newline="") as f:
                if rows:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
            print(f"{name} {start:%Y-%m-%d}: {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
