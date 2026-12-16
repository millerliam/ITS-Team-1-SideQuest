"""
campus_calendar.py - when students are away (breaks), so the pipeline can flag and leave out those days.

Defaults come from Northeastern's 2026-2027 university-wide academic calendar (registrar.northeastern.edu):
fall break starts Nov 25 (classes resume Nov 30); fall finals end Dec 20; spring classes start Jan 13;
spring break starts Mar 8 (classes resume Mar 15); spring finals end May 2; summer classes start May 12.

Edit or extend the list in ml_config.json under "campus_breaks" (dates are Boston dates, inclusive).
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd

TZ = "America/New_York"
HERE = Path(__file__).resolve().parent

DEFAULT_BREAKS = [
    {"name": "Fall break", "start": "2026-11-25", "end": "2026-11-29"},
    {"name": "Winter break", "start": "2026-12-21", "end": "2027-01-12"},
    {"name": "Spring break", "start": "2027-03-08", "end": "2027-03-14"},
    {"name": "Break between spring and summer terms", "start": "2027-05-03", "end": "2027-05-11"},
]


def load_breaks(config_path=None):
    p = Path(config_path) if config_path else HERE / "ml_config.json"
    if p.exists():
        try:
            c = json.load(open(p))
            if c.get("campus_breaks"):
                return c["campus_breaks"]
        except Exception:
            pass
    return DEFAULT_BREAKS


def _d(x):
    return pd.Timestamp(x).date()


def break_name(when, breaks=None):
    """Name of the break covering this moment (Boston date), or '' if classes are in session."""
    breaks = breaks if breaks is not None else load_breaks()
    t = pd.Timestamp(when)
    d = (t.tz_convert(TZ) if t.tzinfo is not None else t).date()
    for b in breaks:
        if _d(b["start"]) <= d <= _d(b["end"]):
            return b["name"]
    return ""


def ranges(breaks=None):
    """Breaks as 'YYYY-MM-DD:YYYY-MM-DD' strings (for --exclude-dates)."""
    return [f"{b['start']}:{b['end']}" for b in (breaks if breaks is not None else load_breaks())]


def overlapping(start, end, breaks=None):
    """Breaks that overlap the period start..end (Boston dates)."""
    s, e = _d(start), _d(end)
    return [b for b in (breaks if breaks is not None else load_breaks()) if _d(b["start"]) <= e and _d(b["end"]) >= s]
