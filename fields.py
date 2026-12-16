#!/usr/bin/env python3
"""
fields.py - list every field in the collected data (a data dictionary).

  python3 fields.py              # samples 48 hourly files per source (fast)
  python3 fields.py --all        # scans every file (slower)

For each source it reports every field, its type(s), how often it is present,
and a few example values. Device events and alarms also get a breakdown of
which fields appear for each event/alarm type.

Writes $DATA_DIR/analysis/data_dictionary.csv (and _by_type.csv) - open in Excel.
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", "data"))
MIST = DATA / "mist"
OUT = DATA / "analysis"
MAX_LIST = 50          # look at up to this many items of any list
MAX_EXAMPLES = 3


def tname(v):
    if v is None:
        return "null"
    return {bool: "bool", int: "int", float: "float", str: "text"}.get(type(v), type(v).__name__)


class Catalog:
    def __init__(self):
        self.records = 0
        self.present = Counter()             # field -> records containing it
        self.types = defaultdict(Counter)    # field -> type counts
        self.examples = defaultdict(list)    # field -> example values

    def add_record(self, obj, special=None):
        self.records += 1
        seen = set()
        self._walk(obj, "", seen, special or {})
        for f in seen:
            self.present[f] += 1

    def _walk(self, v, path, seen, special):
        if isinstance(v, dict):
            if not v:
                self._leaf(path, "empty object", None, seen)
            for k, x in v.items():
                key = special.get(path, k)    # e.g. metrics.<metric> instead of each name
                self._walk(x, f"{path}.{key}" if path else key, seen, special)
        elif isinstance(v, list):
            p = path + "[]"
            if not v:
                self._leaf(p, "empty list", None, seen)
            for x in v[:MAX_LIST]:
                self._walk(x, p, seen, special)
        else:
            self._leaf(path, tname(v), v, seen)

    def _leaf(self, path, t, v, seen):
        seen.add(path)
        self.types[path][t] += 1
        ex = self.examples[path]
        if v is not None and len(ex) < MAX_EXAMPLES:
            s = str(v)[:40]
            if s not in ex:
                ex.append(s)

    def rows(self, source):
        for f in sorted(self.present):
            yield {"source": source, "field": f,
                   "types": ", ".join(t for t, _ in self.types[f].most_common()),
                   "present_pct": round(100 * self.present[f] / max(self.records, 1), 1),
                   "examples": " | ".join(self.examples[f])}


def pick(files, n, all_files):
    files = sorted(files)
    if all_files or len(files) <= n:
        return files
    step = len(files) / n
    return [files[int(i * step)] for i in range(n)]


def scan_json(kind, n, all_files):
    files = glob.glob(str(MIST / kind / "*" / "*.json"))
    used = pick(files, n, all_files)
    cat, by_type, type_counts = Catalog(), defaultdict(Catalog), Counter()
    metrics = Counter()
    for f in used:
        try:
            data = json.load(open(f))
        except Exception:
            continue
        if kind == "sle":
            metrics.update((data.get("metrics") or {}).keys())
            cat.add_record(data, special={"metrics": "<metric>"})
        else:
            for rec in data or []:
                cat.add_record(rec)
                t = str(rec.get("type"))
                type_counts[t] += 1
                by_type[t].add_record(rec)
    return cat, by_type, type_counts, metrics, len(files), len(used)


def scan_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    cols = rows[0].keys() if rows else []
    for c in cols:
        vals = [r[c] for r in rows if r[c] not in ("", None)]
        kinds = Counter()
        for v in vals[:2000]:
            try:
                float(v)
                kinds["number"] += 1
            except ValueError:
                kinds["text"] += 1
        ex = []
        for v in vals:
            if v[:40] not in ex:
                ex.append(v[:40])
            if len(ex) == MAX_EXAMPLES:
                break
        out.append({"source": f"{path.parent.name}/{path.name}", "field": c,
                    "types": ", ".join(k for k, _ in kinds.most_common()) or "empty",
                    "present_pct": round(100 * len(vals) / max(len(rows), 1), 1),
                    "examples": " | ".join(ex)})
    return out, len(rows)


def print_rows(rows, width=60):
    for r in rows:
        print(f"  {r['field'][:width]:{width}} {r['types'][:16]:16} {r['present_pct']:6.1f}%  {r['examples'][:70]}")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--all", action="store_true", help="scan every file instead of a sample")
    pa.add_argument("--sample", type=int, default=48, help="files per source when sampling")
    args = pa.parse_args()

    all_rows, type_rows = [], []
    header = f"  {'field':60} {'type':16} {'present':>7}  examples"

    for kind, label in [("sle", "SLE (one record = one building-hour file)"),
                        ("device_events", "DEVICE EVENTS (one record = one event)"),
                        ("alarms", "ALARMS (one record = one alarm)")]:
        cat, by_type, tc, metrics, n_files, n_used = scan_json(kind, args.sample, args.all)
        print("\n" + "=" * 100 + f"\n{label}\n  {n_used} of {n_files} files scanned, "
              f"{cat.records} records\n" + "=" * 100)
        if not cat.records:
            print("  (no data)")
            continue
        if metrics:
            print("  metrics found (<metric> below is one of these): " + ", ".join(sorted(metrics)))
        rows = list(cat.rows(kind))
        all_rows += rows
        print(header)
        print_rows(rows)
        if tc:
            print(f"\n  {len(tc)} {kind.replace('_', ' ')} types; fields per type saved to the _by_type CSV.")
            for t, n in tc.most_common(15):
                c = by_type[t]
                extra = sorted(f for f in c.present
                               if c.present[f] / c.records > 0.5
                               and cat.present[f] / cat.records < 0.5)
                print(f"    {n:7d}  {t:42} " + (("type-specific: " + ", ".join(extra))[:110]
                                                 if extra else ""))
            for t, c in by_type.items():
                for r in c.rows(kind):
                    r["type"] = t
                    r["type_count"] = tc[t]
                    type_rows.append(r)

    for path in sorted(glob.glob(str(MIST / "inventory" / "*.csv")))[-1:] + \
            sorted(glob.glob(str(OUT / "*.csv"))):
        p = Path(path)
        if p.name.startswith("data_dictionary"):
            continue
        rows, n = scan_csv(p)
        all_rows += rows
        print("\n" + "=" * 100 + f"\n{p.parent.name}/{p.name}  ({n} rows)\n" + "=" * 100)
        print(header)
        print_rows(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows, cols in [
            ("data_dictionary.csv", all_rows, ["source", "field", "types", "present_pct", "examples"]),
            ("data_dictionary_by_type.csv", type_rows,
             ["source", "type", "type_count", "field", "types", "present_pct", "examples"])]:
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print(f"\nSaved {OUT / 'data_dictionary.csv'} and {OUT / 'data_dictionary_by_type.csv'}")


if __name__ == "__main__":
    main()
