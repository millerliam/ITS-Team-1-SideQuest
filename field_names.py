#!/usr/bin/env python3
"""
field_names.py - every field in the collected data, with example values, saved to Excel.

  python3 field_names.py

Writes analysis/field_names.xlsx with columns: Source, Field, Description, Example 1-3.
Needs field_desc.py in the same folder.
"""
import csv
import glob
import json

import pandas as pd

from field_desc import describe

N_EXAMPLES = 3
rows = []


def short(v):
    s = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
    return s if len(s) <= 80 else s[:77] + "..."


SECRET_FIELDS = {"pcap_url"}   # values contain access tokens


def add(source, examples):
    for field in sorted(examples):
        ex = examples[field] + [""] * N_EXAMPLES
        if field in SECRET_FIELDS:
            ex = ["(removed: contains an access token)" if e else "" for e in ex]
        rows.append({"Source": source, "Field": field, "Description": describe(source, field),
                     **{f"Example {i + 1}": ex[i] for i in range(N_EXAMPLES)}})


def from_json(kind, getter):
    examples = {}
    for f in sorted(glob.glob(f"mist/{kind}/*/*.json"))[-24:]:
        for rec in getter(json.load(open(f))):
            for k, v in rec.items():
                ex = examples.setdefault(k, [])
                if v not in (None, "", [], {}) and len(ex) < N_EXAMPLES and short(v) not in ex:
                    ex.append(short(v))
    add(kind, examples)


def from_csv(path):
    examples = {}
    with open(path, newline="") as fh:
        for i, rec in enumerate(csv.DictReader(fh)):
            for k, v in rec.items():
                ex = examples.setdefault(k, [])
                if v and len(ex) < N_EXAMPLES and short(v) not in ex:
                    ex.append(short(v))
            if i > 5000:
                break
    add(path, examples)


from_json("sle", lambda d: [ap for m in d["metrics"].values()
                            for ap in (m.get("impacted-aps") or {}).get("aps", [])])
from_json("device_events", lambda d: d)
from_json("alarms", lambda d: d)
for f in sorted(glob.glob("mist/inventory/*.csv"))[-1:] + sorted(glob.glob("analysis/*.csv")):
    from_csv(f)

df = pd.DataFrame(rows)
with pd.ExcelWriter("analysis/field_names.xlsx", engine="openpyxl") as xw:
    df.to_excel(xw, index=False, sheet_name="Fields")
    ws = xw.sheets["Fields"]
    for col, width in zip("ABCDEF", [28, 30, 70, 30, 30, 30]):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "C2"
missing = df[df.Description.str.startswith("NOT DESCRIBED")]
print(f"Saved {len(df)} fields with descriptions and examples to analysis/field_names.xlsx")
if len(missing):
    print("Fields without a description yet (send these to Claude):")
    for _, r in missing.iterrows():
        print(f"  {r.Source}: {r.Field}")
