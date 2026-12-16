# Wi-Fi Health Pipeline (Juniper Mist)

Collects hourly Wi-Fi health data from Juniper Mist, finds unstable access points (APs) and
switches, raises alerts, and builds a machine-learning-ready dataset. Built Nov 2026 by
Lia Miller (Northeastern ITS). Everything runs from one command: `pipeline.py`.

## What it does

| Step | Command | What it produces |
| --- | --- | --- |
| Collect | `python3 pipeline.py collect` | Raw hourly Mist data for every building. Fetches only what's missing in the last 7 days, so it repairs gaps on its own. Refreshes the AP inventory once a day. |
| Report | `python3 pipeline.py report` | `reports/<date>/weekly_report.xlsx`: alerts, switches ranked by incidents, problem APs, moments when a whole switch dropped, all APs. Also `summary.md` and CSVs. |
| Features | `python3 pipeline.py features` | `ml/ap_hour_features.csv.gz`: one row per AP per hour with features and a label, plus `ml/baseline_scores.json` with scores for simple alert rules. |
| All | `python3 pipeline.py run` | Collect, then report, then features. This is what the daily schedule runs. |
| Status | `python3 pipeline.py status` | What data is on disk, latest report, whether a run is going. |

## Setup on a new machine (about 15 minutes)

1. **Python 3.9+.** On a Mac, `python3 --version`; accept the developer-tools install if asked.
2. **Copy this folder** somewhere permanent, e.g. `~/netdata`, and open a terminal there.
3. **Install libraries:**
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install requests pandas openpyxl
   ```
4. **Credentials:** `cp config.example.sh config.sh`, then fill in:
   - `MIST_TOKEN`: a read-only Mist API token (Organization > Settings > API Token, Observer role).
   - `MIST_HOST`: `api.ac2.mist.com` (Northeastern's Mist cloud).
   - `MIST_ORG_ID`: `65a8fd1a-bdd1-4bc2-8253-534031211499`.
   - `DATA_DIR`: where data is stored, e.g. `$HOME/netdata`.
   Never commit or share `config.sh`.
5. **Test:**
   ```
   source config.sh
   python3 mist_collect.py discover
   python3 pipeline.py status
   ```

## Run it every day

The machine must be on and awake at the scheduled time. An always-on server or VM is best.
Run `crontab -e` and add (adjust the path):

```
0 6 * * * cd $HOME/netdata && . .venv/bin/activate && . ./config.sh && python3 pipeline.py run >> logs/pipeline.log 2>&1
```

Create the log folder once with `mkdir -p logs`. If a run is missed, the next one fills the gap
automatically (up to 7 days back). A lock file stops two runs from overlapping.

## Configuration: `pipeline_config.json`

| Setting | Default | Meaning |
| --- | --- | --- |
| `sites` | `"ALL"` | `"ALL"`, or a list of building-name fragments, e.g. `["Snell", "ISEC"]`. |
| `metrics` | 8 wireless SLEs | Mist service-level metrics to collect. |
| `collect_summaries` | `false` | Also save building-level SLE summaries. Doubles API calls. |
| `collect_lookback_hours` | `168` | How far back collect checks for missing hours. |
| `incident_event_pattern` | disconnect, restart, port down... | Which Mist AP event types count as incidents (regular expression). |
| `report_days` | `7` | Days covered by the report. |
| `crowded_quantile` | `0.8` | APs above this percentile of peak load count as crowded (0.8 = top 20%). |
| `alerts.ap_incidents_24h` | `3` | Alert when an AP has this many incidents in 24 hours. |
| `alerts.switch_wide_min_aps` | `3` | A switch-wide event is this many APs on one switch with incidents in the same hour. |
| `alerts.switch_incidents_per_week` | `50` | Alert when a switch's APs exceed this many incidents per week. |
| `webhook_url` | empty | Optional Slack/Teams incoming-webhook URL to post the summary when there are alerts. |
| `feature_days` | `28` | Days of history in the ML table. |
| `label_horizon_hours` | `24` | ML label: did the AP have an incident in the next N hours. |

## Where things are saved

```
$DATA_DIR/
  mist/sle/<date>/site_<id>_<hour>.json     raw per-AP service levels, one file per building-hour
  mist/device_events/<date>/...json         all Mist device events, org-wide, one file per hour
  mist/alarms/<date>/...json                all Mist alarms, org-wide, one file per hour
  mist/inventory/aps_<date>.csv             every AP: model, firmware, floor, switch and port
  reports/<date>/                           weekly_report.xlsx, summary.md, alerts.csv, switches.csv, aps.csv
  ml/                                       ap_hour_features.csv.gz, baseline_scores.json
  analysis/                                 output of the ad-hoc scripts below
```

File and folder dates are UTC. Raw files are kept as Mist returned them, so they can be
re-processed later. Back up `mist/` occasionally: Mist only keeps recent history.

## Definitions

- **Incident:** a Mist AP event matching `incident_event_pattern` (by default AP_PORT_DOWN,
  AP_RESTARTED, AP_DISCONNECTED) or a Mist alarm tied to the AP.
- **Service level (SLE):** Mist's share of client time or attempts that met target, 0-100%, per AP per hour.
  Mist only lists APs with some degradation; an active AP missing from a metric is counted as 100%.
- **Load:** client-minutes per AP-hour (from coverage). Estimated clients = client-minutes / 60.
- **Switch:** the switch and port each AP reports through LLDP, from the daily inventory.

## Handoff for the machine-learning work

`ml/ap_hour_features.csv.gz` has one row per AP per hour:

| Column(s) | Meaning |
| --- | --- |
| `site`, `ap_mac`, `ap_name`, `hour` | Identity and time (UTC) |
| `coverage` ... `ap-health` | Service levels for that hour, 0-1 |
| `user_minutes`, `est_clients` | Load |
| `incident_count` | Incidents in this hour |
| `inc_past_6h`, `inc_past_24h`, `inc_past_168h` | AP's incidents in the trailing window, including this hour |
| `switch_other_inc_24h` | Incidents on other APs on the same switch in the past 24 hours |
| `hour_of_day`, `day_of_week` | Boston local time |
| `switch_name`, `model`, `firmware`, `map_id` | From inventory |
| `label_incident_next_24h` | 1 if the AP has an incident in the next 24 hours; empty for the most recent hours |

`ml/baseline_scores.json` scores three simple rules (e.g. "had an incident in the past 24 hours")
on precision and recall. **Any model needs to beat these to be worth deploying.** Split train and
test by time (train on earlier weeks, test on later), not randomly, or results will look better than
they are. Incidents are rare (well under 1% of AP-hours), so judge models on precision and recall,
not accuracy.

## ML pipeline (daily outage prediction): `ml_pipeline.py`

One command runs the whole machine-learning cycle; schedule it daily.

```
python3 ml_pipeline.py run          # collect, label, score yesterday, retrain, predict, report
python3 ml_pipeline.py run --no-collect
python3 ml_pipeline.py status       # champion method, track record, latest report
```

| Step | What happens | Script |
| --- | --- | --- |
| 1. Collect | Last 48h of device events and alarms for the whole org (cheap: fetched via one small building) | mist_collect.py |
| 2. Label | Mass outages labeled planned (admin change), network-wide, switch rebooted, overnight, unexplained | planned_events.py |
| 3. Score | Every earlier prediction whose 24h window has passed is checked against what happened; appended to `ml/metrics_history.csv` | outage_forecast.py score |
| 4. Train | Trained models compete with simple rules on held-out recent days; the best becomes the champion. ML replaces the rules automatically once it wins. | outage_forecast.py |
| 5. Predict | Ranked outage-risk list for the next 24h, plus a watch list of APs with a port drop, restart or incident in the past day | outage_forecast.py, ml_pipeline.py |
| 6. Review lists | AP review tracker, switch port groups, building groups, poor user experience, data health (see below) | pipeline_modules.py |
| 7. Report | `ml/daily/<date>/daily_report.xlsx` (a tab per list), `summary.md` and CSVs; `ml/registry.json` records the champion, features, scores and list sizes | ml_pipeline.py |

### The daily lists

| List | What it flags | Suggested action |
| --- | --- | --- |
| Outage risk (24h) | APs ranked by risk of an unplanned outage in the next 24 hours | Watch the top of the list |
| AP review | APs that keep failing (2+ isolated outage-hours on 2+ days, or 3+ in a week), flap (3+ hours with port drops) or restart (2+ hours). Status is tracked across days in `ml/review_tracker.csv`: new, ongoing, returned, cleared | Check cable, patch panel, PoE and switch port; replace the AP if the port is clean |
| Watch list | APs with a port drop, restart or incident in the past 24 hours (preceded about half of isolated outages, mostly repeat failures) | Keep an eye on them |
| Switch port groups | 3+ APs on one switch dropping in the same hour; recurring switches marked | Check the switch's port group, power supply and patch panel |
| Building groups | Buildings that repeatedly go down together in network-wide events | Check the shared upstream path (distribution switch, router, fiber, power) |
| Poor experience | APs with 3+ users for 10+ hours this week but roaming < 90%, time to connect < 96%, capacity < 96% or coverage < 85% | RF review: channel, power, placement |
| Data health | Gaps in collection, stale data, old inventory | Re-run collection |

All thresholds are in `ml_config.json` under `rules`.

Settings live in `ml_config.json` (created on first run): lookback, which building to fetch events through,
whether to exclude planned events, date ranges to leave out (e.g. holidays), list size.

Daily schedule (machine must be awake; an always-on server is best):

```
0 7 * * * cd $HOME/netdata && . .venv/bin/activate && . ./config.sh && python3 ml_pipeline.py run >> logs/ml_pipeline.log 2>&1
```

What it predicts: unplanned AP outages (AP_DISCONNECTED or device_down) in the next 24 hours, after removing
mass events that look planned or network-wide. Planned/unplanned labels are inferred from the data (admin
config changes, upgrades, switch reboots, timing); confirm against the change calendar when possible.

Known limits (Dec 2026): about two weeks of usable data, so simple rules usually win and trained models are
often rejected; that should change as history grows. Building-level outages showed no warning in AP-level
data; switch-side data (SolarWinds or Mist switch port stats via extras_collect.py) is the next feature source.

## Other tools in this folder

| Script | Use |
| --- | --- |
| `mist_collect.py` | The collector the pipeline uses. Also `discover` (list buildings) and manual backfills. |
| `analyze.py` | Ad-hoc analysis: SLE change during incidents, crowded-AP ranking. |
| `deep_dive.py` | Port flaps (duration, timing, APs dropping together) and RADIUS timeouts. |
| `outage_impact.py` | Effect of AP outages on neighboring APs and the building. |
| `field_names.py` | Spreadsheet of every data field with a description and examples. |
| `sw_collect.py` | SolarWinds events/alerts. Needs a non-SSO, read-only API account (not yet available). |

## Known limits

- **Rate limit:** Mist allows about 5,000 API calls per hour per token. Daily collection for all
  buildings (about 150) uses roughly 30,000 calls (about 6 hours). A full 7-day backfill from scratch takes about 40 hours.
- **AP_DISCONNECTED** means the AP lost contact with the Mist cloud; some APs keep serving clients.
- **Short port flaps** (a few seconds) rarely show up in hourly service levels. They signal unstable
  wiring rather than confirmed user impact.
- **Wired-side data** (switch port errors, power) isn't included until SolarWinds API access exists.

## Maintenance

- **Token expired or revoked:** collect fails with 401 errors. Create a new Observer token and update `config.sh`.
- **Change buildings or thresholds:** edit `pipeline_config.json`; no code changes needed.
- **Check health:** `python3 pipeline.py status` and `tail logs/pipeline.log`.

## Roadmap

1. Run daily on an always-on server.
2. Add SolarWinds switch-port data once a service account exists.
3. Train a model on several weeks of `ap_hour_features` and compare it with the baselines.
4. Send alerts to the team's channel via `webhook_url`.
