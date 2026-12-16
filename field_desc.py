"""Plain-English descriptions for field_names.py."""
import os
import re

METRIC = {
    "coverage": "Coverage: share of client time with good signal strength",
    "capacity": "Capacity: share of client time with enough available airtime (not congested)",
    "time-to-connect": "Time to connect: share of connections that completed quickly (association, login, IP address)",
    "failed-to-connect": "Failed to connect: share of connection attempts that succeeded",
    "roaming": "Roaming: share of moves between APs that were fast and smooth",
    "throughput": "Throughput: share of client time with good expected speed",
    "ap-availability": "AP availability: share of time the AP was up and reachable",
    "ap-health": "AP health: share of time the AP had no hardware or software problems",
}

# Fields from Mist's raw data, by source
MIST = {
    ("sle", "ap_mac"): "MAC address of the access point (its unique hardware ID)",
    ("sle", "name"): "Name of the access point, as set in Mist",
    ("sle", "total"): "Total measured for this AP in the hour: client-minutes for most metrics, attempts for connection metrics",
    ("sle", "degraded"): "How much of 'total' was below Mist's target. Service level = 1 - degraded / total",
    ("sle", "duration"): "Length of the measurement window in minutes",
    ('device_events', 'alarm_class'): 'Severity class of a switch hardware alarm, e.g. Major or Minor',
    ('device_events', 'alarm_type'): 'Kind of switch hardware alarm, e.g. chassis or fiber (optic)',
    ('device_events', 'apfw'): 'Firmware version the AP was running when the event happened',
    ('device_events', 'bandwidth'): 'Radio channel width in MHz after a change (20, 40, 80 or 160)',
    ('device_events', 'chassis_mac'): 'MAC address of the switch chassis (the whole switch or switch stack) involved',
    ('device_events', 'commit_method'): 'How a switch configuration change was made: cli = typed on the switch command line, other = Mist or another tool',
    ('device_events', 'commit_user'): 'Username of the person or system account that made the switch configuration change',
    ('device_events', 'config_diff'): 'Lines changed in the switch configuration: + added, - removed',
    ('device_events', 'dst_ip'): 'Destination IP address of the traffic involved',
    ('device_events', 'dst_mac'): 'Destination MAC address of the traffic involved',
    ('device_events', 'ext_ip'): 'External (public) IP address the device used to reach the Mist cloud',
    ('device_events', 'first_seen'): 'When the condition was first seen, as Unix time with fractions of a second',
    ('device_events', 'has_pcap'): 'True if Mist captured packets for this event, so a packet capture is available',
    ('device_events', 'new_server'): 'RADIUS server (IP:port) the AP switched TO. Port 1812 = login checks, 1813 = accounting',
    ('device_events', 'old_server'): 'RADIUS server (IP:port) the AP switched FROM. Port 1812 = login checks, 1813 = accounting',
    ('device_events', 'pcap_url'): "Link to download the packet capture. Contains a temporary access token, so don't share it",
    ('device_events', 'power'): 'Radio transmit power (dBm) after the change',
    ('device_events', 'pre_bandwidth'): 'Radio channel width in MHz before the change',
    ('device_events', 'pre_channel'): 'Wi-Fi channel before the change',
    ('device_events', 'pre_power'): 'Radio transmit power (dBm) before the change',
    ('device_events', 'protocol_name'): "Type of control traffic a switch's protection flagged or rate-limited, e.g. DHCP or virtual chassis",
    ('device_events', 'src_ip'): 'Source IP address of the traffic involved',
    ('device_events', 'src_mac'): 'Source MAC address of the traffic involved',
    ('device_events', 'ssid'): 'Wi-Fi network name involved, e.g. NUwave or NUwave-guest',
    ('device_events', 'type_code'): "Mist's numeric code for the event type",
    ('device_events', 'usage'): 'Number Mist attaches to some radio events, most likely channel utilization (%). Check the by-type file to see which events carry it',
    ('device_events', 'vlan_id'): 'VLAN number involved',
    ('device_events', 'wlan_id'): "Mist's ID for the Wi-Fi network (WLAN) configuration involved",
    ('alarms', 'connected_switch_macs'): 'MAC addresses of the switches the affected devices are plugged into',
    ('alarms', 'entity_macs'): 'MAC addresses of the devices the alarm affects',
    ('alarms', 'impacted_entities'): 'List of affected devices, each with its type, MAC address and name',
    ('alarms', 'impacted_entity_count'): 'Number of devices the alarm affects',
    ('alarms', 'port_ids'): 'Switch ports involved. ge = 1 Gbps, mge = multi-gig; ge-3/0/18 = stack member 3, port 18',
    ('alarms', 'reasons'): "Why the alarm fired, usually the switch's own log message",
    ('alarms', 'switches'): 'MAC addresses of the switches the alarm is about',
}

GENERIC_MIST = {
    "type": "Kind of event or alarm, e.g. AP_PORT_DOWN or device_down",
    "mac": "MAC address of the device the event is about",
    "ap": "MAC address of the access point involved",
    "timestamp": "When it happened, as Unix time (seconds since 1 Jan 1970, UTC)",
    "text": "Mist's human-readable description of the event",
    "device_type": "Kind of device: ap, switch or gateway",
    "site_id": "Mist's ID for the building/site",
    "org_id": "Mist's ID for the Northeastern organization",
    "model": "Hardware model of the device",
    "version": "Firmware version running on the device",
    "port_id": "Network port involved, e.g. eth0 (main uplink) or eth1",
    "port": "Network port involved",
    "band": "Wi-Fi band involved: 24 = 2.4 GHz, 5 = 5 GHz, 6 = 6 GHz",
    "channel": "Wi-Fi channel involved",
    "reason": "Reason code or text Mist gives for the event",
    "audit_id": "ID of the admin change that caused this event, if any",
    "id": "Unique ID of this alarm",
    "group": "Alarm category, e.g. infrastructure or security",
    "severity": "How serious Mist rates the alarm: info, warn or critical",
    "last_seen": "Last time this alarm condition was seen (Unix time)",
    "count": "How many times this alarm condition occurred",
    "aps": "MAC addresses of the access points the alarm is about",
    "macs": "MAC addresses of the devices the alarm is about",
    "hostnames": "Names of the devices the alarm is about",
    "acked": "Whether an admin acknowledged the alarm",
    "ack_admin_name": "Admin who acknowledged the alarm",
    "ack_admin_id": "ID of the admin who acknowledged the alarm",
    "acked_time": "When the alarm was acknowledged (Unix time)",
    "note": "Note an admin added to the alarm",
    "status": "Current state, e.g. connected/disconnected or open/resolved",
    "resolved_time": "When the alarm was resolved (Unix time)",
    "admin_name": "Admin involved in the change",
    "radius_server": "RADIUS (login) server involved",
    "server": "Server involved",
    "ip": "IP address of the device",
}

# Columns in the files our scripts write
OURS = {
    "site": "Building (Mist site) name",
    "site_name": "Building (Mist site) name",
    "site_id": "Mist's ID for the building/site",
    "ap_mac": "MAC address of the access point (its unique hardware ID)",
    "ap_name": "Name of the access point, as set in Mist",
    "ap_id": "Mist's internal ID for the access point",
    "hour": "Start of the hour this row covers (UTC)",
    "user_minutes": "Client-minutes on this AP in the hour (from coverage 'total'); a measure of load",
    "est_clients": "Estimated average number of clients on the AP that hour (user_minutes / 60)",
    "incident_count": "Number of incidents on this AP during the hour",
    "incident_types": "Which incident types happened that hour",
    "in_incident": "True if the AP had at least one incident that hour",
    "type": "Incident type, or the reference row for hours with no incident",
    "ap_hours": "Number of AP-hours behind this row's averages",
    "hours from incident start": "Hours before (-) or after (+) the incident began",
    "peak_clients_p95": "AP's busy-hour load: 95th percentile of its hourly estimated clients",
    "client_hours": "Total client-hours on the AP over the period",
    "incidents": "Total incidents on the AP over the period",
    "incident_hours": "Number of hours the AP had at least one incident",
    "top_incident_type": "The AP's most common incident type",
    "incidents_per_week": "Incidents per week of data",
    "incidents_per_1000_client_hours": "Incidents per 1,000 client-hours, so busy APs aren't flagged just for being busy",
    "crowded": "True if the AP is in the top 20% by peak load",
    "date": "Date the inventory was taken",
    "model": "Hardware model of the access point",
    "firmware": "Firmware version on the access point",
    "map_id": "Mist floor map the AP is placed on (identifies the floor)",
    "ip": "IP address of the access point",
    "status": "Whether the AP was connected or disconnected when the inventory was taken",
    "switch_name": "Switch the AP is plugged into (from LLDP)",
    "switch_port": "Switch port the AP is plugged into (from LLDP)",
    "switch_mgmt_ip": "Management IP address of that switch",
    "start": "When the outage began (UTC)",
    "end": "When the AP came back (UTC)",
    "minutes": "Outage length in minutes",
    "area": "Floor (or building, if floor unknown) used as the AP's neighborhood",
    "outage": "Row number of the outage in outages.csv",
    "phase": "Time relative to the outage: before, during or after",
    "metric": "Which service level the row is about",
    "floor": "Change in the other floor APs' service level vs normal for that hour (fraction; x100 = points)",
    "building": "Change in the whole building's service level vs normal for that hour (fraction; x100 = points)",
    "source": "Which data source the field comes from",
    "field": "Field name",
    "types": "Data type(s) seen in the field",
    "present_pct": "Percent of records that contain the field",
    "examples": "Example values",
    "type_count": "How many records of this type were scanned",
}


def describe(source, field):
    kind = os.path.basename(source)
    if field in METRIC:
        if kind.startswith("ap_hour_table"):
            return METRIC[field] + ". Value 0-1 for this AP and hour (1 = perfect)"
        if kind.startswith("outages"):
            return METRIC[field] + ". Change on the floor during the outage, points vs normal (negative = worse)"
        if kind.startswith("q1"):
            return METRIC[field] + ". Change vs the AP's normal, in percentage points (negative = worse)"
        return METRIC[field]
    m = re.match(r"busy_(.+)", field)
    if m and m.group(1) in METRIC:
        return METRIC[m.group(1)] + ". AP's average during its busiest hours, in %"
    if source in ("sle", "device_events", "alarms"):
        return MIST.get((source, field)) or GENERIC_MIST.get(field) or \
            "NOT DESCRIBED YET - send this field name to Claude"
    return OURS.get(field) or GENERIC_MIST.get(field) or \
        "NOT DESCRIBED YET - send this field name to Claude"
