#!/usr/bin/env python3
"""
dashboard.py - build the daily Wi-Fi health report (one HTML file) and an AI brief.

  python3 dashboard.py                 # build from the newest ml/daily/<date>/ folder
  python3 dashboard.py --day 2026-12-04

ml_pipeline.py calls this automatically. Output:
  ml/daily/<date>/dashboard.html   that day's report
  ml/daily/<date>/ai_brief.md      the same report as plain text, ready to paste into an AI assistant
  ml/dashboard.html                always the latest (bookmark this one)
Open in any browser. Uses the Barlow web font when online and standard fonts offline.
"""
import argparse
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import campus_calendar as cal  # noqa: E402

ML = an.DATA / "ml"
TZ = "America/New_York"

FONT = ("<link rel='preconnect' href='https://fonts.googleapis.com'><link rel='preconnect' href='https://fonts.gstatic.com' "
        "crossorigin><link href='https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&"
        "family=Barlow+Semi+Condensed:wght@500;600;700&display=swap' rel='stylesheet'>")

CSS = """
:root{--paper:#fff;--ink:#1e252b;--mute:#5e6a72;--line:#dce1e4;--zebra:#f4f6f7;--blue:#2f5c85;--bluewash:#eaf0f6;
--red:#c8102e;--orange:#b4641b;--orangewash:#fbf1e6;--green:#3d7a4f;--rail:#f7f8f9}
@media (prefers-color-scheme:dark){:root{--paper:#181d21;--ink:#e6eaed;--mute:#9aa7b0;--line:#323b42;--zebra:#1f262b;
--blue:#8db6dd;--bluewash:#22303d;--red:#ff7286;--orange:#f2a65a;--orangewash:#33281c;--green:#8fcf9f;--rail:#1c2226}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font-family:'Barlow',"Helvetica Neue",Arial,sans-serif;font-size:16px;
line-height:1.5;font-variant-numeric:tabular-nums}
.cond{font-family:'Barlow Semi Condensed','Arial Narrow',"Helvetica Neue",Arial,sans-serif}
a{color:var(--blue)}:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.wrap{display:grid;grid-template-columns:250px minmax(0,1fr);min-height:100vh}
aside{background:var(--rail);border-right:1px solid var(--line);padding:28px 22px}
.rail{position:sticky;top:24px}
.brand{font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:700;font-size:19px;letter-spacing:.01em}
.day{margin:22px 0 2px;color:var(--mute);font-size:15px}
.big{font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:700;font-size:36px;line-height:1.05;letter-spacing:-.01em;white-space:nowrap}
.thru{color:var(--mute);font-size:13.5px;margin-top:8px}
.brk{margin:18px 0 0;padding:10px 12px;background:var(--orangewash);border-left:3px solid var(--orange);font-size:13.5px}
.brk b{display:block;color:var(--orange)}
.toc{list-style:none;margin:26px 0 0;padding:0;border-top:1px solid var(--line)}
.toc li{border-bottom:1px solid var(--line)}
.toc a{display:flex;justify-content:space-between;gap:10px;padding:9px 0;color:var(--ink);text-decoration:none;font-size:15px}
.toc a:hover{color:var(--blue)}.toc .c{font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:700}
.toc .c.r{color:var(--red)}.toc .c.o{color:var(--orange)}
.ai{margin-top:24px}
button.copy{font:inherit;font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:600;font-size:15px;width:100%;
padding:9px 12px;background:var(--blue);color:var(--paper);border:0;cursor:pointer;text-align:left}
button.copy:hover{filter:brightness(1.1)}
.ai p{color:var(--mute);font-size:12.5px;margin:8px 0 0}
main{padding:34px 40px 72px;max-width:1180px;min-width:0}
.intro{font-size:20px;line-height:1.45;max-width:34em;margin:0 0 30px}
.intro b{font-weight:600}.intro .r{color:var(--red)}.intro .o{color:var(--orange)}
.warn{font-size:14px;color:var(--orange);margin:-14px 0 26px;max-width:62em}
section{margin:0 0 52px;scroll-margin-top:16px}
h2{font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:600;font-size:28px;line-height:1.15;margin:0}
h2:after{content:"";display:block;width:44px;height:3px;margin-top:8px;background:var(--blue)}
section.urgent h2:after{background:var(--red)}section.watch h2:after{background:var(--orange)}
h3{font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:600;font-size:20px;margin:30px 0 2px}
.desc{color:var(--mute);font-size:15px;max-width:44em;margin:10px 0 14px}
.score{font-size:14.5px;max-width:52em;margin:0 0 12px;padding:9px 12px;background:var(--bluewash)}
.tools{display:flex;justify-content:flex-end;margin:0 0 6px}
input.f{font:inherit;font-size:14px;padding:5px 8px;border:1px solid var(--line);background:var(--paper);color:var(--ink);width:210px}
.tbl{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14.5px}
th{font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:600;font-size:14.5px;text-align:left;
padding:7px 9px;border-bottom:2px solid var(--ink);white-space:nowrap;cursor:pointer;user-select:none}
th.num,td.num{text-align:right}
td{padding:7px 9px;vertical-align:top}tbody tr:nth-child(even) td{background:var(--zebra)}
td.key{font-weight:600;white-space:nowrap}td.nw{white-space:nowrap}td.wide{min-width:250px}
.st{font-weight:600;white-space:nowrap}.st.r{color:var(--red)}.st.o{color:var(--orange)}.st.g{color:var(--green)}
button.ask{font:inherit;font-size:13px;padding:2px 8px;border:1px solid var(--blue);background:transparent;color:var(--blue);
cursor:pointer;white-space:nowrap}button.ask:hover{background:var(--bluewash)}
.empty{color:var(--mute);margin:12px 0}
details{border-top:1px solid var(--line);padding:12px 0}details:last-of-type{border-bottom:1px solid var(--line)}
summary{cursor:pointer;font-family:'Barlow Semi Condensed','Arial Narrow',sans-serif;font-weight:600;font-size:18px}
summary .c{color:var(--mute);font-weight:500}details[open] summary{margin-bottom:10px}
.foot{color:var(--mute);font-size:13.5px;margin-top:44px}
@media (max-width:860px){.wrap{display:block}aside{border-right:0;border-bottom:1px solid var(--line)}.rail{position:static}
main{padding:24px 16px 56px}.big{font-size:36px}.intro{font-size:18px}input.f{width:100%}}
@media print{aside .ai,.tools,button.ask{display:none}.wrap{display:block}aside{border:0}}
"""

JS = """
function done(b){const o=b.textContent;b.textContent='Copied';setTimeout(()=>b.textContent=o,1600)}
function fallback(t,b){const a=document.createElement('textarea');a.value=t;a.style.position='fixed';a.style.opacity='0';
 document.body.appendChild(a);a.select();try{document.execCommand('copy');done(b)}catch(e){window.prompt('Copy this text:',t)}a.remove()}
function copyText(t,b){if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).then(()=>done(b),()=>fallback(t,b))}
 else fallback(t,b)}
document.querySelectorAll('button[data-p]').forEach(b=>b.addEventListener('click',()=>copyText(b.dataset.p,b)));
const ca=document.getElementById('copyall');if(ca)ca.addEventListener('click',()=>copyText(document.getElementById('brief').value,ca));
document.querySelectorAll('input.f').forEach(i=>i.addEventListener('input',()=>{const q=i.value.toLowerCase();
 document.querySelectorAll('#'+i.dataset.t+' tbody tr').forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'})}));
document.querySelectorAll('th').forEach(th=>{th.tabIndex=0;const go=()=>{const tb=th.closest('table').querySelector('tbody'),
 i=[...th.parentNode.children].indexOf(th),asc=th.dataset.a!=='1';th.dataset.a=asc?'1':'0';
 [...tb.rows].sort((a,b)=>{const x=a.cells[i].dataset.v??a.cells[i].textContent,y=b.cells[i].dataset.v??b.cells[i].textContent;
 const nx=parseFloat(x),ny=parseFloat(y);return(isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny)*(asc?1:-1)}).forEach(r=>tb.appendChild(r))};
 th.addEventListener('click',go);th.addEventListener('keydown',e=>{if(e.key==='Enter')go()})});
"""

KEY = {"ap_name", "switch_name"}
WIDE = {"suggested_check", "why", "reasons", "below_threshold", "when", "buildings", "aps_involved"}
NOWRAP = {"switch_port", "last", "first", "last_event", "on_review_list_since", "rank"}
STATUS = {"new": "r", "returned": "r", "ongoing": "o", "cleared": "g", "past 3 days": ""}
METHOD = {
    "Rule: repeat offenders (incident rate so far)": "the repeat-offender rule",
    "Rule: most recent incident first": "most recent incident first",
    "History": "the history model", "Flags only": "the service-level flags alone",
    "History + flags": "the history-plus-flags model", "History + switch": "the history-plus-switch model",
    "History + switch + flags": "the history, switch and flags model",
    "History + switch + service levels + load": "the history, switch, service-level and load model",
    "Combined: rule + History+flags (rank average)": "the combined ranking (repeat-offender rule plus the flags model)",
    "Combined: rule + History+flags (rank fusion)": "the combined ranking (repeat-offender rule plus the flags model)",
}
INTRO = ("I'm a network engineer at Northeastern University. Our Wi-Fi runs on Juniper Mist access points (APs) "
         "connected to campus switches. ")


def esc(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return html.escape(str(v))


def val(r, c, default=""):
    v = r.get(c, default)
    return default if v is None or (isinstance(v, float) and pd.isna(v)) else v


def plural(n, one, many=None):
    return f"{n:,} {one if n == 1 else (many or one + 's')}"


def prompt_urgent(r, days):
    return (INTRO + f"One AP keeps failing: {val(r, 'ap_name')} in {val(r, 'site_name')}, on switch {val(r, 'switch_name', 'unknown')} "
            f"port {val(r, 'switch_port', 'unknown')}. In the last {days} days it had {val(r, 'outages')} separate outages "
            f"({val(r, 'outage_hours')} hours down), {val(r, 'port_drop_hours', 0)} hours with port drops and "
            f"{val(r, 'restart_hours', 0)} hours with restarts. It averages about {val(r, 'avg_users', 0)} users. Last outage: "
            f"{val(r, 'last')}. What are the most likely causes, in order? Give me a short step-by-step checklist to find "
            "the cause, and what result would point to each one.")


def prompt_risk(r):
    return (INTRO + f"Our model flagged AP {val(r, 'ap_name')} in {val(r, 'site')} (switch {val(r, 'switch_name', 'unknown')}) "
            "as likely to have a port drop, restart or disconnect in the next 24 hours. The reasons: "
            f"{val(r, 'why')}. Its last incident: {val(r, 'status')}. It averages about {val(r, 'clients_avg_24h', 0)} users. "
            "What should I check proactively, and what would tell me it's a cabling, switch-port, power or AP problem?")


def prompt_poor(r):
    return (INTRO + f"AP {val(r, 'ap_name')} in {val(r, 'site')} serves about {val(r, 'avg_users', 0)} users but has poor "
            f"service this week: {val(r, 'below_threshold')}. It rarely goes down, so this is likely RF or configuration, "
            "not hardware. What are the likely causes (channel, transmit power, placement, interference, client mix), and "
            "what should I look at in the Mist dashboard to narrow it down?")


def table(df, tid, cols, pct=(), limit=200, empty="Nothing flagged today.", ask=None):
    if df is None or len(df) == 0:
        return f'<p class="empty">{esc(empty)}</p>'
    cols = [(c, n) for c, n in cols if c in df.columns]
    num = {c for c, _ in cols if pd.api.types.is_numeric_dtype(df[c]) and c != "rank"}
    h = [f'<div class="tools"><input class="f" placeholder="Filter this table" aria-label="Filter table" data-t="{tid}"></div>',
         f'<div class="tbl"><table id="{tid}"><thead><tr>']
    h += [f'<th class="{"num" if c in num else ""}">{esc(n)}</th>' for c, n in cols]
    h += ["<th>AI</th>"] if ask else []
    h.append("</tr></thead><tbody>")
    for _, r in df.head(limit).iterrows():
        h.append("<tr>")
        for c, _ in cols:
            v = r[c]
            if c in pct and pd.notna(v):
                h.append(f'<td class="num" data-v="{v}">{float(v):.0%}</td>')
            elif c in ("avg_users", "avg_users_7d", "clients_avg_24h") and pd.notna(v):
                h.append(f'<td class="num" data-v="{v}">{float(v):.1f}</td>')
            elif c == "status" and pd.notna(v):
                s = str(v)
                k = STATUS.get(s, "o" if s.startswith("past ") else "")
                h.append(f'<td><span class="st {k}">{esc(s)}</span></td>')
            else:
                cls = "num" if c in num else ("key" if c in KEY else ("nw" if c in NOWRAP else ("wide" if c in WIDE else "")))
                h.append(f'<td class="{cls}">{esc(v)}</td>')
        if ask:
            h.append(f'<td><button class="ask" type="button" data-p="{esc(ask(r))}">Ask AI</button></td>')
        h.append("</tr>")
    h.append("</tbody></table></div>")
    if len(df) > limit:
        h.append(f'<p class="desc">Showing {limit} of {len(df):,}. The full list is in this day\'s CSV.</p>')
    return "".join(h)


def read(day, name):
    p = day / f"{name}.csv"
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 1 else pd.DataFrame()


def lines(df, fmt, n):
    return [fmt(r) for _, r in df.head(n).iterrows()] if len(df) else ["- none"]


def build(day):
    day = Path(day)
    reg = json.load(open(ML / "registry.json")) if (ML / "registry.json").exists() else {}
    mi = json.load(open(day / "model_info.json")) if (day / "model_info.json").exists() else {}
    ev = mi.get("evaluation") if isinstance(mi.get("evaluation"), dict) else {}
    s = reg.get("settings", {})
    rules = s.get("rules", {})
    breaks = s.get("campus_breaks") or cal.load_breaks()
    urgent, bgroups, poor = read(day, "urgent_checks"), read(day, "building_groups"), read(day, "poor_experience")
    risk, groups, watch = read(day, "incident_risk"), read(day, "switch_groups"), read(day, "watch_list")
    newprob, check = read(day, "new_problems"), read(day, "check_today")
    review, health = read(day, "ap_review"), read(day, "data_health")
    warnings = json.load(open(day / "warnings.json")) if (day / "warnings.json").exists() else []
    udays, umin = s.get("urgent_days", 14), s.get("urgent_min_outages", 3)
    qd = mi.get("quiet_days", 14)
    d = datetime.strptime(day.name, "%Y-%m-%d")
    dt = mi.get("data_through_utc") or reg.get("data_through_utc")
    tthru = pd.Timestamp(dt).tz_convert(TZ) if dt else None
    through = f"{tthru:%A} at {tthru:%-I %p}" if tthru is not None else "unknown"

    def metric(scope, method):
        for r in ev.get(scope, []):
            if r["method"] == method:
                return r
        return {}

    ct, ul = mi.get("check_today", {}), mi.get("users_list", {})
    ck = ct.get("k", 10)
    cprec = metric("ALL APs", ct.get("method", "")).get(f"precision_{ck}") if ct else None

    # campus break notice: today, or a break inside the past week of data
    brk_today = cal.break_name(pd.Timestamp(d), breaks)
    recent = cal.overlapping(pd.Timestamp(d) - pd.Timedelta(days=7), pd.Timestamp(d), breaks)
    if brk_today:
        b = next(x for x in breaks if x["name"] == brk_today)
        brk_html = (f"<div class='brk'><b>{esc(brk_today)}</b>Students are away until {pd.Timestamp(b['end']):%b %-d}. "
                    "Expect fewer users and more planned work. Break days are left out of model scores.</div>")
        brk_txt = f"Campus is on {brk_today} (students away until {pd.Timestamp(b['end']):%b %-d}): fewer users, more planned work."
    elif recent:
        b = recent[-1]
        brk_html = (f"<div class='brk'><b>{esc(b['name'])} this past week</b>{pd.Timestamp(b['start']):%b %-d} to "
                    f"{pd.Timestamp(b['end']):%b %-d}. Some lists reflect an emptier campus.</div>")
        brk_txt = f"{b['name']} ({b['start']} to {b['end']}) falls in the past week: some lists reflect an emptier campus."
    else:
        brk_html, brk_txt = "", "Classes are in session."

    nu, nb, npo = len(urgent), len(bgroups), len(poor)
    p1 = (f"<b class='r'>{plural(nu, 'AP')}</b> {'needs' if nu == 1 else 'need'} a hands-on check" if nu
          else "No AP needs a hands-on check")
    p2 = (f"<b class='o'>{plural(nb, 'group')} of buildings</b> {'keeps' if nb == 1 else 'keep'} going down together" if nb
          else "no buildings are repeatedly going down together")
    p3 = (f"<b>{plural(npo, 'AP')}</b> {'is' if npo == 1 else 'are'} giving users poor Wi-Fi" if npo
          else "every busy AP met its service-level targets")
    intro = f"{p1}, {p2}, and {p3}."
    if cprec is not None:
        intro += f" On days the model hadn't seen, {cprec:.0%} of the check-today list had an incident the next day."

    # ---------------- AI brief (plain text)
    B = [f"# Wi-Fi health report, {d:%A %B %-d, %Y}", "",
         INTRO + "Below is today's report from our monitoring pipeline. Use only this data, and say when something is uncertain.",
         "", f"Data through {through} (Boston time). {brk_txt}", "",
         "How to read it: an incident is an AP port drop, restart or disconnect. Building- and switch-wide events are left "
         "out of the AP lists. 'Users' is the average number of connected clients. Service levels are Mist scores from 0-100%.",
         "", f"## Hands-on checks ({nu}): APs with {umin}+ separate outages in {udays} days"]
    B += lines(urgent, lambda r: f"- {r.ap_name} ({r.site_name}), switch {val(r, 'switch_name', '?')} port "
                                 f"{val(r, 'switch_port', '?')}: {r.outages} outages, {val(r, 'port_drop_hours', 0)} port-drop "
                                 f"hours, {val(r, 'restart_hours', 0)} restart hours, ~{val(r, 'avg_users', 0)} users", 25)
    B += ["", f"## Buildings that keep going down together ({nb})"]
    B += lines(bgroups, lambda r: f"- {r.buildings}: {r.times_down_together} times ({r.when})", 10)
    if ct:
        B += ["", f"## Check today (top {ck}, ranked by {METHOD.get(ct['method'], ct['method'])}; "
                  f"{(cprec or 0):.0%} had an incident the next day in testing)"]
        B += lines(check, lambda r: f"- {r.ap_name} ({r.site}): {r.why} [last incident: {r.status}]", ck)
    if ul:
        B += ["", f"## APs people use, {ul.get('min_users', 2)}+ users (top {ul.get('k', 25)})"]
        B += lines(risk, lambda r: f"- {r.ap_name} ({r.site}): {r.why} [last incident: {r.status}]", ul.get("k", 25))
    B += ["", f"## New problems to watch (no incidents in {qd} days, flagged by service levels)"]
    B += lines(newprob, lambda r: f"- {r.ap_name} ({r.site}): {r.why}", 10)
    B += ["", f"## Poor user experience ({npo})"]
    B += lines(poor, lambda r: f"- {r.ap_name} ({r.site}): {r.below_threshold}, ~{val(r, 'avg_users', 0):.0f} users", 15)
    if warnings:
        B += ["", "## Data caveats"] + [f"- {w}" for w in warnings]
    B += ["", "## Questions to start with",
          "1. Which of these should I check first today, and why?",
          "2. For the hands-on checks, what are the likely physical causes, and in what order should I check them?",
          "3. Do any APs share a switch or building in a way that suggests one root cause?",
          "4. Draft a short ticket for the wired team covering the top three issues."]
    brief = "\n".join(B)
    (day / "ai_brief.md").write_text(brief)

    # ---------------- page
    toc = [("urgent", "Hands-on checks", nu, "r" if nu else ""), ("buildings", "Buildings failing together", nb, "o" if nb else ""),
           ("experience", "Poor user experience", npo, ""), ("risk", "Incident risk", len(check) or "", ""),
           ("more", "Everything else", "", "")]
    H = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Wi-Fi health, {d:%b %-d}</title>{FONT}<style>{CSS}</style></head><body><div class='wrap'>",
         "<aside><div class='rail'>",
         "<div class='brand'>Wi-Fi health</div>",
         f"<div class='day'>{d:%A}</div><div class='big'>{d:%B %-d}</div><div class='thru'>{d:%Y}. Data through {esc(through)}, "
         "Boston time.</div>", brk_html,
         "<ul class='toc'>" + "".join(f"<li><a href='#{a}'><span>{esc(t)}</span><span class='c {k}'>{esc(n)}</span></a></li>"
                                      for a, t, n, k in toc) + "</ul>",
         "<div class='ai'><button class='copy' id='copyall' type='button'>Copy today's report for AI</button>"
         f"<p>Paste it into an AI assistant your university approves for internal data, or <a href='ai_brief.md' "
         "download='ai_brief.md'>download it as text</a>. Each AP below also has an Ask AI button.</p></div>",
         f"<textarea id='brief' hidden>{esc(brief)}</textarea>",
         "</div></aside><main>",
         f"<p class='intro'>{intro}</p>"]
    H += [f"<p class='warn'>{esc(w)}</p>" for w in warnings]

    H.append(f"<section id='urgent' class='urgent'><h2>Hands-on checks</h2><p class='desc'>APs with {umin} or more separate "
             f"outages in the last {udays} days, not counting building- or network-wide events. Most failed after port drops "
             "or restarts, so start with the cable, patch panel, PoE and switch port, then the AP itself.</p>")
    H.append(table(urgent, "t_urgent", [("ap_name", "AP"), ("site_name", "Building"), ("outages", "Outages"),
                                         ("outage_hours", "Hours down"), ("last", "Last outage"), ("port_drop_hours", "Port drops"),
                                         ("restart_hours", "Restarts"), ("avg_users", "Users"), ("switch_name", "Switch"),
                                         ("switch_port", "Port")],
                   empty=f"No AP had {umin} or more outages in the last {udays} days.", ask=lambda r: prompt_urgent(r, udays)))
    H.append("</section>")

    H.append("<section id='buildings' class='watch'><h2>Buildings failing together</h2><p class='desc'>Groups of buildings that "
             "went down in the same hour more than once. Repeated joint failures point to something they share upstream: a "
             "distribution switch, router, fiber path or power feed.</p>")
    H.append(table(bgroups, "t_bld", [("buildings", "Buildings"), ("size", "Buildings in group"),
                                      ("times_down_together", "Times down together"), ("when", "Most recent")],
                   empty="No group of buildings has gone down together more than once."))
    H.append("</section>")

    th = (f"roaming under {rules.get('experience_roaming', .9):.0%}, time to connect under "
          f"{rules.get('experience_time_to_connect', .96):.0%}, capacity under {rules.get('experience_capacity', .96):.0%} "
          f"or coverage under {rules.get('experience_coverage', .85):.0%}")
    H.append(f"<section id='experience'><h2>Poor user experience</h2><p class='desc'>APs that had 3 or more users for at least "
             f"{rules.get('experience_min_busy_hours', 10)} hours this week, with {th}. They rarely go down, so outage alerts "
             "miss them, but people get the worst Wi-Fi here. They need an RF review: channel, power, placement.</p>")
    H.append(table(poor, "t_poor", [("ap_name", "AP"), ("site", "Building"), ("below_threshold", "Below threshold"),
                                    ("avg_users", "Users"), ("busy_hours", "Busy hours"), ("roaming", "Roaming"),
                                    ("time_to_connect", "Time to connect"), ("capacity", "Capacity"), ("coverage", "Coverage")],
                   pct=("roaming", "time_to_connect", "capacity", "coverage"),
                   empty="Every busy AP met the service-level thresholds this week.", ask=prompt_poor))
    H.append("</section>")

    H.append("<section id='risk'><h2>Incident risk, next 24 hours</h2><p class='desc'>Which APs are likely to have a port drop, "
             "restart or disconnect in the next 24 hours. Building- and switch-wide events and campus breaks are left out. Every "
             "run tests each method on days it hasn't seen, and each list uses the one that scored best for it.</p>")
    cols4 = [("rank", "Rank"), ("ap_name", "AP"), ("site", "Building"), ("why", "Why it's here"),
             ("status", "Last incident"), ("clients_avg_24h", "Users"), ("switch_name", "Switch")]

    def scorecard(scope, method, k):
        r, rule = metric(scope, method), metric(scope, "Rule: repeat offenders (incident rate so far)")
        if not r:
            return ""
        t = (f"Ranked by {esc(METHOD.get(method, method))}. In testing, {r.get(f'precision_{k}', 0):.0%} of a top-{k} list like "
             f"this had an incident the next day, and it caught {r.get(f'recall_{k}', 0):.0%} of all next-day incidents")
        if method != "Rule: repeat offenders (incident rate so far)" and rule:
            t += f" (repeat-offender rule: {rule.get(f'precision_{k}', 0):.0%} and {rule.get(f'recall_{k}', 0):.0%})"
        return f"<p class='score'>{t}.</p>"

    if ct:
        H.append(f"<h3>Check today: the top {ck}</h3><p class='desc'>The shortest, most reliable list, across all APs.</p>"
                 + scorecard("ALL APs", ct["method"], ck) + table(check, "t_check", cols4, limit=ck, ask=prompt_risk))
    if ul:
        k2 = ul.get("k", 25)
        H.append(f"<h3>APs people use: the top {k2}</h3><p class='desc'>Only APs averaging {ul.get('min_users', 2)} or more users, "
                 "where an incident affects someone.</p>" + scorecard(ul["scope"], ul["method"], k2)
                 + table(risk, "t_risk", cols4, limit=k2, ask=prompt_risk))
    if not ct and not ul:
        H.append(f"<p class='empty'>{esc(mi.get('note', 'No incident forecast today.'))}</p>")
    H.append(f"<h3>New problems to watch</h3><p class='desc'>APs with {mi.get('new_problem_min_users', 1)} or more users and no "
             f"incidents in the last {qd} days of data, ranked by the history-plus-flags model. Their history looks clean, but "
             "their service levels suggest trouble. Fewer of these turn into incidents, but nobody is watching them yet.</p>")
    H.append(table(newprob, "t_new", cols4, limit=25, empty="No quiet AP stands out today.", ask=prompt_risk))
    if ev:
        H.append("<details><summary>How every method scored</summary><p class='desc'>Precision is the share of a list that had "
                 "an incident the next day; recall is the share of all next-day incidents the list caught. Both are averaged "
                 "over checks every 6 hours. New counts distinct APs caught after a quiet period.</p>")
        for sc, rows in ev.items():
            H.append(f"<h3>{esc(sc[0] + sc[1:].lower())}</h3>" + table(
                pd.DataFrame(rows), "t_ev_" + re.sub(r"\W", "", sc),
                [("method", "Method"), ("precision_10", "Precision, top 10"), ("recall_10", "Recall, top 10"),
                 ("precision_25", "Precision, top 25"), ("recall_25", "Recall, top 25"), ("precision_50", "Precision, top 50"),
                 ("recall_50", "Recall, top 50"), ("new_50", "New, top 50"), ("roc", "ROC")],
                pct=("precision_10", "recall_10", "precision_25", "recall_25", "precision_50", "recall_50")))
        H.append("</details>")
    H.append("</section>")

    H.append("<section id='more'><h2>Everything else</h2>")
    for title, df, tid, cols in [
        ("Switches with several APs dropping at once", groups, "t_grp",
         [("switch_name", "Switch"), ("building", "Building"), ("events", "Events"), ("recurring", "Repeats"),
          ("max_aps", "Most APs at once"), ("ports", "Ports"), ("last_event", "Last event"), ("labels", "Type")]),
        ("APs on the review list", review, "t_rev",
         [("status", "Status"), ("ap_name", "AP"), ("site_name", "Building"), ("reasons", "Why"),
          ("suggested_check", "Check"), ("avg_users_7d", "Users"), ("days_on_list", "Days on list")]),
        ("APs with trouble in the past 24 hours", watch, "t_watch",
         [("ap_name", "AP"), ("site_name", "Building"), ("port_drops", "Port drops"), ("restarts", "Restarts"),
          ("outages", "Outages"), ("switch_name", "Switch"), ("switch_port", "Port")]),
        ("Data collection", health, "t_health", [("check", "Check"), ("value", "Value"), ("ok", "Status")])]:
        H.append(f"<details><summary>{esc(title)} <span class='c'>{len(df)}</span></summary>{table(df, tid, cols, limit=100)}</details>")
    H.append("</section>")
    prev = sorted(p.parent.name for p in (ML / "daily").glob("*/dashboard.html") if p.parent.name != day.name)[-7:]
    foot = ("Earlier reports: " + ", ".join(f"<a href='../{x}/dashboard.html'>{datetime.strptime(x, '%Y-%m-%d'):%b %-d}</a>"
                                             for x in prev) + ". ") if prev else ""
    H.append(f"<p class='foot'>{foot}Settings, thresholds and campus breaks are in ml_config.json.</p>")
    H.append(f"</main></div><script>{JS}</script></body></html>")
    page = "".join(H)
    (day / "dashboard.html").write_text(page)
    latest = page.replace("href='../", "href='daily/").replace("href='ai_brief.md'", f"href='daily/{day.name}/ai_brief.md'")
    (ML / "dashboard.html").write_text(latest)
    return day / "dashboard.html"


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--day")
    a = pa.parse_args()
    days = sorted((ML / "daily").glob("*"))
    if not days:
        sys.exit("No ml/daily folders yet: run ml_pipeline.py first.")
    day = ML / "daily" / a.day if a.day else days[-1]
    print(f"Report: {build(day)}\nAI brief: {Path(day) / 'ai_brief.md'}\nLatest: {ML / 'dashboard.html'}")


if __name__ == "__main__":
    main()
