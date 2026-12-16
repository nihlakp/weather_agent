#!/usr/bin/env python3
"""
Weather Agent
=============
Fetches real-time weather from Open-Meteo (no API key), asks the Groq API for
travel recommendations, builds a concise table-based report, and emails it via
Gmail SMTP on a schedule. Single file, Python standard library only.

Quick start
-----------
1. Edit the Settings block below (location, schedule times), or change them
   from the console menu while the app is running.
2. Provide secrets via environment variables (recommended):
       GROQ_API_KEY        Groq API key
       GMAIL_ADDRESS       Gmail address used to send
       GMAIL_APP_PASSWORD  Gmail App Password (Google Account > Security >
                           2-Step Verification > App passwords)
       EMAIL_TO            Recipient (defaults to GMAIL_ADDRESS)
   Missing secrets are requested at runtime (hidden input, kept in memory only).
3. Run:
       python app.py              interactive console menu
       python app.py --now        print a report
       python app.py --send       print a report and email it
       python app.py --schedule   run the scheduler (Ctrl+C to stop)
       python app.py --check      test Open-Meteo, Groq and Gmail connectivity
       python app.py --test       run the built-in self-tests (offline)
"""

import argparse
import getpass
import json
import os
import re
import smtplib
import ssl
import sys
import textwrap
import threading
import time
import traceback
import unittest
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.message import EmailMessage
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

# ============================================================================
# CONFIGURATION
# ============================================================================

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
USER_AGENT = "weather-agent/1.0 (python-urllib)"
RETRY_DELAY_SECONDS = 300      # scheduler: wait before retrying a failed run
MAX_JOB_ATTEMPTS = 3           # scheduler: attempts per scheduled run


@dataclass
class Settings:
    # --- Location (predefined coordinates) ---
    location_name: str = "Chennai, India"
    latitude: float = 13.0827
    longitude: float = 80.2707
    temp_unit: str = "celsius"          # celsius | fahrenheit
    wind_unit: str = "kmh"              # kmh | mph | ms | kn

    # --- Schedule: 24-hour HH:MM, in the local time of the machine running this ---
    schedule_times: list = field(default_factory=lambda: ["07:30", "17:30"])

    # --- Groq ---
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")

    # --- Gmail SMTP ---
    gmail_address: str = os.getenv("GMAIL_ADDRESS", "")
    gmail_app_password: str = os.getenv("GMAIL_APP_PASSWORD", "")
    email_to: str = os.getenv("EMAIL_TO", "")

    # internal flag: Groq key already requested this session
    groq_prompted: bool = False

    @property
    def recipient(self):
        return self.email_to or self.gmail_address

    @property
    def t_unit(self):
        return {"celsius": "C", "fahrenheit": "F"}.get(self.temp_unit, "C")

    @property
    def w_unit(self):
        return {"kmh": "km/h", "mph": "mph", "ms": "m/s", "kn": "kn"}.get(self.wind_unit, "km/h")


WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


class AgentError(Exception):
    """Expected, user-presentable failure (network, config, bad response)."""


# ============================================================================
# UTILITIES
# ============================================================================

def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def at(seq, index, default=None):
    if isinstance(seq, list) and 0 <= index < len(seq) and seq[index] is not None:
        return seq[index]
    return default


def describe_code(code):
    try:
        return WEATHER_CODES.get(int(code), "Unknown (%s)" % code)
    except (TypeError, ValueError):
        return "Unknown"


def to_c(value, s):
    return (value - 32.0) * 5.0 / 9.0 if s.temp_unit == "fahrenheit" else value


def to_kmh(value, s):
    return value * {"kmh": 1.0, "mph": 1.609344, "ms": 3.6, "kn": 1.852}.get(s.wind_unit, 1.0)


def clean_text(value):
    """Normalise model text to plain ASCII: no emojis, smart quotes or symbols."""
    t = str(value)
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u2013", "-"), ("\u2014", "-"), ("\u00b0C", " C"), ("\u00b0F", " F"),
                 ("\u00b0", " ")):
        t = t.replace(a, b)
    t = t.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", t).strip()


def http_json(url, data=None, headers=None, timeout=20, retries=3):
    """GET (or POST when data is given) and return parsed JSON, with retries."""
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    hdrs.update(headers or {})
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    host = urllib.parse.urlparse(url).netloc
    last = AgentError("Request failed")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=hdrs,
                                         method="POST" if body is not None else "GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            last = AgentError("HTTP %s from %s: %s" % (e.code, host, detail))
            if e.code < 500 and e.code != 429:
                raise last
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            last = AgentError("Network or parse error contacting %s: %s" % (host, e))
        if attempt < retries:
            time.sleep(2 ** attempt)
    raise last


# ============================================================================
# WEATHER DATA (Open-Meteo)
# ============================================================================

def fetch_weather(s):
    params = {
        "latitude": s.latitude,
        "longitude": s.longitude,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,"
                   "weather_code,cloud_cover,wind_speed_10m,wind_gusts_10m,is_day",
        "hourly": "temperature_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,wind_speed_10m_max,uv_index_max,sunrise,sunset",
        "temperature_unit": s.temp_unit,
        "wind_speed_unit": s.wind_unit,
        "timezone": "auto",
        "forecast_days": 2,
    }
    data = http_json(OPEN_METEO_URL + "?" + urllib.parse.urlencode(params))
    if not isinstance(data, dict):
        raise AgentError("Open-Meteo returned an invalid response.")
    if data.get("error"):
        raise AgentError("Open-Meteo error: %s" % data.get("reason", "unknown"))
    for key in ("current", "hourly", "daily"):
        if not isinstance(data.get(key), dict):
            raise AgentError("Open-Meteo response is missing '%s' data." % key)
    if not data["current"].get("time") or not data["hourly"].get("time") or not data["daily"].get("time"):
        raise AgentError("Open-Meteo response is missing time information.")
    return data


def hourly_rows(data, count=12):
    """The next `count` hourly forecast rows, starting at the next full hour."""
    h = data["hourly"]
    times = h["time"]
    cur = data["current"]["time"]
    cur_date = cur[:10]
    start = next((i for i, t in enumerate(times) if t > cur), None)
    if start is None:
        raise AgentError("No upcoming hourly forecast available.")
    rows = []
    for i in range(start, min(start + count, len(times))):
        t = times[i]
        label = t[11:16] if t[:10] == cur_date else t[11:16] + " (+1d)"
        code = at(h.get("weather_code"), i, 0)
        rows.append({
            "time": label,
            "temperature": round(num(at(h.get("temperature_2m"), i)), 1),
            "rain_chance_pct": round(num(at(h.get("precipitation_probability"), i))),
            "precip_mm": round(num(at(h.get("precipitation"), i)), 1),
            "wind": round(num(at(h.get("wind_speed_10m"), i)), 1),
            "code": code,
            "condition": describe_code(code),
        })
    return rows


def build_summary(data, s):
    cur, d = data["current"], data["daily"]
    code_now = cur.get("weather_code", 0)
    code_today = at(d.get("weather_code"), 0, 0)
    return {
        "location": s.location_name,
        "local_time": cur["time"],
        "units": {"temperature": s.t_unit, "wind": s.w_unit, "precipitation": "mm"},
        "current": {
            "condition": describe_code(code_now),
            "code": code_now,
            "temperature": round(num(cur.get("temperature_2m")), 1),
            "feels_like": round(num(cur.get("apparent_temperature")), 1),
            "humidity_pct": round(num(cur.get("relative_humidity_2m"))),
            "cloud_cover_pct": round(num(cur.get("cloud_cover"))),
            "precipitation_mm": round(num(cur.get("precipitation")), 1),
            "wind_speed": round(num(cur.get("wind_speed_10m")), 1),
            "wind_gusts": round(num(cur.get("wind_gusts_10m")), 1),
        },
        "today": {
            "condition": describe_code(code_today),
            "code": code_today,
            "temp_max": round(num(at(d.get("temperature_2m_max"), 0)), 1),
            "temp_min": round(num(at(d.get("temperature_2m_min"), 0)), 1),
            "precip_total_mm": round(num(at(d.get("precipitation_sum"), 0)), 1),
            "precip_probability_max_pct": round(num(at(d.get("precipitation_probability_max"), 0))),
            "wind_speed_max": round(num(at(d.get("wind_speed_10m_max"), 0)), 1),
            "uv_index_max": round(num(at(d.get("uv_index_max"), 0)), 1),
            "sunrise": str(at(d.get("sunrise"), 0, ""))[11:16],
            "sunset": str(at(d.get("sunset"), 0, ""))[11:16],
        },
        "next_12_hours": hourly_rows(data, 12),
    }


# ============================================================================
# ANALYSIS (Groq, with rule-based fallback)
# ============================================================================

ANALYSIS_TEXT_KEYS = ("headline", "umbrella_reason", "transport_reason",
                      "clothing", "rain_preparation", "best_time_to_travel")

SYSTEM_PROMPT = (
    "You are a precise weather analyst writing for a daily commuter. Use ONLY the JSON weather "
    "data provided. Respond with a single JSON object and nothing else, with exactly these keys: "
    '"headline" (one sentence, max 25 words), '
    '"umbrella_decision" (exactly one of "Yes", "No", "Optional"), '
    '"umbrella_reason" (one short sentence with numbers from the data), '
    '"transport_choice" (exactly one of "Car", "Bike", "Either"), '
    '"transport_reason" (one short sentence), '
    '"clothing" (one short sentence), '
    '"rain_preparation" (one short sentence; say nothing is needed if rain risk is low), '
    '"best_time_to_travel" (one short sentence naming a time window from next_12_hours), '
    '"alerts" (array of short strings for genuine hazards such as thunderstorm, strong wind, '
    "heavy rain, extreme heat or UV; empty array if none). "
    "Plain professional English. No emojis, no markdown, no exaggeration."
)


def rain_window(rows):
    wet = [r for r in rows if r["rain_chance_pct"] >= 50 or r["precip_mm"] >= 0.3]
    return "%s to %s" % (wet[0]["time"], wet[-1]["time"]) if wet else ""


def longest_dry_run(rows):
    best, run = [], []
    for r in rows:
        if r["rain_chance_pct"] < 30 and r["precip_mm"] < 0.2:
            run.append(r)
            if len(run) > len(best):
                best = list(run)
        else:
            run = []
    return best


def rule_based_analysis(summary, s):
    rows, today, cur = summary["next_12_hours"], summary["today"], summary["current"]
    max_prob = max([r["rain_chance_pct"] for r in rows] + [0])
    total_mm = sum(r["precip_mm"] for r in rows)
    win = rain_window(rows)
    wind_kmh = to_kmh(max([r["wind"] for r in rows] + [cur["wind_speed"], cur["wind_gusts"]]), s)
    feels_c = to_c(cur["feels_like"], s)
    stormy = any(r["code"] in (95, 96, 99) for r in rows) or today["code"] in (95, 96, 99)

    if max_prob >= 60 or total_mm >= 2.0:
        umbrella = "Yes"
        u_reason = "Rain is likely (up to %d%% chance, about %.1f mm) %s." % (
            max_prob, total_mm, ("from " + win) if win else "in the next 12 hours")
    elif max_prob >= 30 or total_mm >= 0.5:
        umbrella = "Optional"
        u_reason = "Showers are possible (up to %d%% chance); a compact umbrella is sensible." % max_prob
    else:
        umbrella = "No"
        u_reason = "Low rain risk (at most %d%% chance) in the next 12 hours." % max_prob

    if umbrella == "Yes" or wind_kmh >= 35 or stormy:
        transport = "Car"
        t_reason = "Wet or windy conditions make a bike less safe and comfortable."
    elif umbrella == "Optional":
        transport = "Either"
        t_reason = "A bike is workable, but showers could start; check the sky before leaving."
    elif 5 <= feels_c <= 38:
        transport = "Bike"
        t_reason = "Dry, calm and a comfortable feels-like temperature of %.0f %s." % (
            cur["feels_like"], s.t_unit)
    else:
        transport = "Either"
        t_reason = "Dry, but the feels-like temperature (%.0f %s) is demanding for cycling." % (
            cur["feels_like"], s.t_unit)

    if feels_c >= 35:
        clothing = "Light, breathable clothing, plenty of water and sun protection."
    elif feels_c >= 28:
        clothing = "Light cotton clothing."
    elif feels_c >= 18:
        clothing = "Comfortable everyday clothing."
    elif feels_c >= 10:
        clothing = "Layered clothing with a light jacket."
    else:
        clothing = "Warm jacket and layers."
    if umbrella == "Yes":
        clothing += " Add a waterproof layer."

    if umbrella == "Yes":
        rain_prep = "Carry an umbrella or raincoat, use a waterproof bag cover and allow extra travel time."
    elif umbrella == "Optional":
        rain_prep = "Keep a compact umbrella in your bag."
    else:
        rain_prep = "No rain preparation needed."

    dry = longest_dry_run(rows)
    if len(dry) == len(rows):
        best = "Any time in the next 12 hours."
    elif dry:
        best = "Driest period is %s to %s." % (dry[0]["time"], dry[-1]["time"])
    else:
        best = "No dry window in the next 12 hours; allow extra travel time."

    alerts = []
    if stormy:
        alerts.append("Thunderstorm activity is forecast; avoid open areas and two-wheelers.")
    if total_mm >= 20 or today["precip_total_mm"] >= 30:
        alerts.append("Heavy rainfall is possible; expect slow traffic and waterlogging.")
    if wind_kmh >= 50:
        alerts.append("Strong winds (about %.0f km/h)." % wind_kmh)
    if today["uv_index_max"] >= 8:
        alerts.append("Very high UV index (%.1f); limit midday sun exposure." % today["uv_index_max"])
    if feels_c >= 40:
        alerts.append("Extreme heat; avoid prolonged outdoor activity.")
    if feels_c <= 0:
        alerts.append("Freezing conditions; watch for ice.")

    headline = "Currently %s at %.0f %s (feels like %.0f %s); %s" % (
        cur["condition"].lower(), cur["temperature"], s.t_unit, cur["feels_like"], s.t_unit,
        ("rain expected " + win + ".") if umbrella == "Yes" else
        ("showers possible later." if umbrella == "Optional" else "no significant rain expected."))

    return {
        "headline": headline,
        "umbrella_decision": umbrella, "umbrella_reason": u_reason,
        "transport_choice": transport, "transport_reason": t_reason,
        "clothing": clothing, "rain_preparation": rain_prep,
        "best_time_to_travel": best, "alerts": alerts,
    }


def normalize_analysis(obj, fallback):
    """Validate model output; any missing or invalid field comes from the fallback."""
    out = {}
    for key in ANALYSIS_TEXT_KEYS:
        v = obj.get(key)
        v = clean_text(v) if isinstance(v, (str, int, float)) else ""
        out[key] = v or fallback[key]
    for key, allowed in (("umbrella_decision", ("Yes", "No", "Optional")),
                         ("transport_choice", ("Car", "Bike", "Either"))):
        v = clean_text(obj.get(key, "")).capitalize()
        out[key] = v if v in allowed else fallback[key]
    alerts = obj.get("alerts")
    if isinstance(alerts, list):
        cleaned = [clean_text(a) for a in alerts if isinstance(a, (str, int, float)) and clean_text(a)][:5]
        out["alerts"] = cleaned or fallback["alerts"]
    else:
        out["alerts"] = fallback["alerts"]
    return out


def groq_analysis(summary, s):
    payload = {
        "model": s.groq_model,
        "temperature": 0.2,
        "max_tokens": 700,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(summary)},
        ],
    }
    resp = http_json(GROQ_URL, data=payload,
                     headers={"Authorization": "Bearer " + s.groq_api_key}, timeout=45)
    try:
        obj = json.loads(resp["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise AgentError("Unexpected Groq response format: %s" % e)
    if not isinstance(obj, dict):
        raise AgentError("Groq returned JSON that is not an object.")
    return obj


def analyze(summary, s):
    """Return (analysis, source_label). Never raises: falls back to rules."""
    fallback = rule_based_analysis(summary, s)
    if not s.groq_api_key:
        return fallback, "Rule-based (no Groq API key)"
    try:
        return normalize_analysis(groq_analysis(summary, s), fallback), "Groq (%s)" % s.groq_model
    except AgentError as e:
        log("Groq analysis failed, using rule-based analysis: %s" % e)
        return fallback, "Rule-based (Groq unavailable)"


# ============================================================================
# REPORT (plain-text tables for console, simple monochrome HTML for email)
# ============================================================================

def render_table(headers, rows, col_max=None):
    col_max = col_max or [None] * len(headers)

    def cell_lines(text, limit):
        text = str(text)
        if limit and len(text) > limit:
            return textwrap.wrap(text, limit) or [""]
        return [text]

    grid = [[cell_lines(c, col_max[i]) for i, c in enumerate(r)] for r in [list(headers)] + [list(r) for r in rows]]
    widths = [max(len(line) for r in grid for line in r[i]) for i in range(len(headers))]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt(cells):
        height = max(len(c) for c in cells)
        out = []
        for k in range(height):
            out.append("| " + " | ".join((c[k] if k < len(c) else "").ljust(w)
                                         for c, w in zip(cells, widths)) + " |")
        return out

    lines = [sep] + fmt(grid[0]) + [sep]
    for r in grid[1:]:
        lines += fmt(r)
    lines.append(sep)
    return "\n".join(lines)


def build_report(summary, analysis, source, s, generated):
    cur, today, rows = summary["current"], summary["today"], summary["next_12_hours"]
    t, w = s.t_unit, s.w_unit
    sections = [
        {"title": "Summary", "kind": "paragraph", "text": analysis["headline"]},
        {"title": "Current Conditions", "kind": "table", "headers": ["Metric", "Value"],
         "rows": [
             ["Condition", cur["condition"]],
             ["Temperature", "%.1f %s (feels like %.1f %s)" % (cur["temperature"], t, cur["feels_like"], t)],
             ["Humidity", "%d%%" % cur["humidity_pct"]],
             ["Cloud cover", "%d%%" % cur["cloud_cover_pct"]],
             ["Wind", "%.1f %s (gusts %.1f %s)" % (cur["wind_speed"], w, cur["wind_gusts"], w)],
             ["Precipitation now", "%.1f mm" % cur["precipitation_mm"]],
         ]},
        {"title": "Today's Outlook", "kind": "table", "headers": ["Metric", "Value"],
         "rows": [
             ["Condition", today["condition"]],
             ["High / Low", "%.1f %s / %.1f %s" % (today["temp_max"], t, today["temp_min"], t)],
             ["Rain chance (max)", "%d%%" % today["precip_probability_max_pct"]],
             ["Total rain", "%.1f mm" % today["precip_total_mm"]],
             ["Max wind", "%.1f %s" % (today["wind_speed_max"], w)],
             ["UV index (max)", "%.1f" % today["uv_index_max"]],
             ["Sunrise / Sunset", "%s / %s" % (today["sunrise"], today["sunset"])],
         ]},
        {"title": "Next 12 Hours", "kind": "table",
         "headers": ["Time", "Temp (%s)" % t, "Rain chance", "Rain (mm)", "Wind (%s)" % w, "Condition"],
         "rows": [[r["time"], "%.1f" % r["temperature"], "%d%%" % r["rain_chance_pct"],
                   "%.1f" % r["precip_mm"], "%.1f" % r["wind"], r["condition"]] for r in rows[::2]]},
        {"title": "Recommendations", "kind": "table", "headers": ["Topic", "Advice", "Reason"],
         "col_max": [18, 14, 62],
         "rows": [
             ["Umbrella", analysis["umbrella_decision"], analysis["umbrella_reason"]],
             ["Transport", analysis["transport_choice"], analysis["transport_reason"]],
             ["Clothing", "-", analysis["clothing"]],
             ["Rain preparation", "-", analysis["rain_preparation"]],
             ["Best travel window", "-", analysis["best_time_to_travel"]],
         ]},
    ]
    if analysis["alerts"]:
        sections.append({"title": "Alerts", "kind": "list", "items": analysis["alerts"]})
    else:
        sections.append({"title": "Alerts", "kind": "paragraph", "text": "No weather alerts."})

    title = "WEATHER REPORT - %s" % s.location_name
    meta = "Generated %s | Data: Open-Meteo | Analysis: %s" % (generated.strftime("%Y-%m-%d %H:%M"), source)
    subject = "Weather Report - %s - %s - Umbrella: %s, Transport: %s" % (
        s.location_name, generated.strftime("%d %b %Y %H:%M"),
        analysis["umbrella_decision"], analysis["transport_choice"])
    return {"title": title, "meta": meta, "subject": subject, "sections": sections}


def render_text(report):
    out = [report["title"], textwrap.fill(report["meta"], 100)]
    for sec in report["sections"]:
        out += ["", sec["title"].upper(), "-" * len(sec["title"])]
        if sec["kind"] == "paragraph":
            out.append(textwrap.fill(sec["text"], 100))
        elif sec["kind"] == "list":
            out += [textwrap.fill(i, 100, initial_indent="- ", subsequent_indent="  ") for i in sec["items"]]
        else:
            out.append(render_table(sec["headers"], sec["rows"], sec.get("col_max")))
    return "\n".join(out)


def render_html(report):
    cell = "border:1px solid #000;padding:4px 8px;text-align:left;vertical-align:top;"
    parts = ['<html><body style="font-family:Arial,Helvetica,sans-serif;font-size:14px;color:#000;">',
             '<h2 style="margin:0 0 4px 0;">%s</h2>' % escape(report["title"]),
             '<p style="margin:0 0 12px 0;font-size:12px;">%s</p>' % escape(report["meta"])]
    for sec in report["sections"]:
        parts.append('<h3 style="margin:16px 0 6px 0;font-size:15px;">%s</h3>' % escape(sec["title"]))
        if sec["kind"] == "paragraph":
            parts.append("<p style=\"margin:0;\">%s</p>" % escape(sec["text"]))
        elif sec["kind"] == "list":
            parts.append("<ul style=\"margin:0;\">%s</ul>" % "".join("<li>%s</li>" % escape(i) for i in sec["items"]))
        else:
            head = "".join('<th style="%s">%s</th>' % (cell, escape(h)) for h in sec["headers"])
            body = "".join("<tr>%s</tr>" % "".join('<td style="%s">%s</td>' % (cell, escape(str(c))) for c in r)
                           for r in sec["rows"])
            parts.append('<table style="border-collapse:collapse;"><tr>%s</tr>%s</table>' % (head, body))
    parts.append("</body></html>")
    return "".join(parts)


# ============================================================================
# EMAIL (Gmail SMTP)
# ============================================================================

def missing_email_settings(s):
    missing = []
    if not s.gmail_address:
        missing.append("Gmail address (GMAIL_ADDRESS)")
    if not s.gmail_app_password:
        missing.append("Gmail app password (GMAIL_APP_PASSWORD)")
    if not s.recipient:
        missing.append("recipient (EMAIL_TO)")
    return missing


def require_email_settings(s):
    missing = missing_email_settings(s)
    if missing:
        raise AgentError("Email is not configured. Missing: " + ", ".join(missing) + ".")


def send_email(s, subject, text_body, html_body, attempts=3):
    require_email_settings(s)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = s.gmail_address
    msg["To"] = s.recipient
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")
    password = s.gmail_app_password.replace(" ", "")
    ctx = ssl.create_default_context()
    last = AgentError("Email delivery failed")
    for attempt in range(1, attempts + 1):
        try:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ctx, timeout=30) as srv:
                srv.login(s.gmail_address, password)
                srv.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            raise AgentError("Gmail rejected the login. Use a 16-character App Password "
                             "(requires 2-Step Verification), not your normal account password.")
        except (smtplib.SMTPException, OSError) as e:
            last = AgentError("Email delivery failed: %s" % e)
        if attempt < attempts:
            time.sleep(2 ** attempt)
    raise last


# ============================================================================
# WORKFLOW
# ============================================================================

def run_job(s, send, show=True):
    if send:
        require_email_settings(s)
    log("Fetching weather data for %s..." % s.location_name)
    data = fetch_weather(s)
    summary = build_summary(data, s)
    log("Analyzing conditions...")
    analysis, source = analyze(summary, s)
    report = build_report(summary, analysis, source, s, datetime.now())
    text = render_text(report)
    if show:
        print("\n" + text + "\n")
    if send:
        log("Sending report to %s..." % s.recipient)
        send_email(s, report["subject"], text, render_html(report))
        log("Email sent.")
    return report


def check_connections(s):
    results = []
    try:
        d = fetch_weather(s)
        results.append(["Open-Meteo", "OK", "Current temperature %s %s" % (d["current"].get("temperature_2m"), s.t_unit)])
    except AgentError as e:
        results.append(["Open-Meteo", "FAILED", str(e)])

    if not s.groq_api_key:
        results.append(["Groq", "SKIPPED", "No API key set"])
    else:
        try:
            http_json(GROQ_URL, data={"model": s.groq_model, "max_tokens": 5,
                                      "messages": [{"role": "user", "content": "Reply with the single word OK."}]},
                      headers={"Authorization": "Bearer " + s.groq_api_key}, timeout=30, retries=1)
            results.append(["Groq", "OK", "Model %s responded" % s.groq_model])
        except AgentError as e:
            results.append(["Groq", "FAILED", str(e)])

    if missing_email_settings(s):
        results.append(["Gmail SMTP", "SKIPPED", "Missing: " + ", ".join(missing_email_settings(s))])
    else:
        try:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context(), timeout=30) as srv:
                srv.login(s.gmail_address, s.gmail_app_password.replace(" ", ""))
            results.append(["Gmail SMTP", "OK", "Login succeeded for %s" % s.gmail_address])
        except smtplib.SMTPAuthenticationError:
            results.append(["Gmail SMTP", "FAILED", "Login rejected; use a Gmail App Password"])
        except (smtplib.SMTPException, OSError) as e:
            results.append(["Gmail SMTP", "FAILED", str(e)])
    print(render_table(["Component", "Status", "Detail"], results, [None, None, 70]))
    return results


# ============================================================================
# SCHEDULER
# ============================================================================

def parse_times(items):
    out = []
    for item in items:
        try:
            out.append(datetime.strptime(str(item).strip(), "%H:%M").strftime("%H:%M"))
        except ValueError:
            raise AgentError("Invalid time '%s'. Use 24-hour HH:MM, for example 07:30." % item)
    if not out:
        raise AgentError("At least one schedule time is required.")
    return sorted(set(out))


def next_run(now, times):
    for offset in (0, 1):
        for t in sorted(times):
            h, m = (int(x) for x in t.split(":"))
            cand = (now + timedelta(days=offset)).replace(hour=h, minute=m, second=0, microsecond=0)
            if cand > now:
                return cand
    raise AgentError("No schedule times configured.")


def run_scheduler(s, max_runs=None, now_fn=datetime.now, sleep_fn=time.sleep, job=None):
    times = parse_times(s.schedule_times)
    s.schedule_times = times
    require_email_settings(s)
    job = job or (lambda: run_job(s, send=True, show=False))
    log("Scheduler started. Daily run times: %s (machine local time). Press Ctrl+C to stop." % ", ".join(times))
    runs = 0
    while max_runs is None or runs < max_runs:
        target = next_run(now_fn(), times)
        log("Next run: %s" % target.strftime("%Y-%m-%d %H:%M"))
        while True:
            remaining = (target - now_fn()).total_seconds()
            if remaining <= 0:
                break
            sleep_fn(min(30, remaining))
        for attempt in range(1, MAX_JOB_ATTEMPTS + 1):
            try:
                job()
                break
            except AgentError as e:
                log("Run failed (attempt %d/%d): %s" % (attempt, MAX_JOB_ATTEMPTS, e))
            except Exception as e:  # keep the scheduler alive on unexpected errors
                log("Unexpected error (attempt %d/%d): %s" % (attempt, MAX_JOB_ATTEMPTS, e))
                traceback.print_exc()
            if attempt < MAX_JOB_ATTEMPTS:
                log("Retrying in %d minutes." % (RETRY_DELAY_SECONDS // 60))
                sleep_fn(RETRY_DELAY_SECONDS)
        runs += 1


# ============================================================================
# CONSOLE INTERFACE
# ============================================================================

def interactive():
    return sys.stdin is not None and sys.stdin.isatty()


def ask(prompt, default=""):
    suffix = " [%s]" % default if default else ""
    try:
        val = input("%s%s: " % (prompt, suffix)).strip()
    except EOFError:
        return default
    return val or default


def ask_float(prompt, default, lo, hi):
    while True:
        raw = ask(prompt, str(default))
        try:
            v = float(raw)
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print("Enter a number between %s and %s." % (lo, hi))


def prompt_groq_key(s):
    if s.groq_api_key or s.groq_prompted or not interactive():
        return
    s.groq_prompted = True
    key = getpass.getpass("Groq API key (input hidden, Enter to skip and use rule-based analysis): ").strip()
    if key:
        s.groq_api_key = key


def prompt_email_settings(s):
    if not interactive():
        return
    if not s.gmail_address:
        s.gmail_address = ask("Gmail address (sender)")
    if not s.gmail_app_password:
        s.gmail_app_password = getpass.getpass("Gmail App Password (input hidden): ").strip()
    if not s.email_to and s.gmail_address:
        s.email_to = ask("Send reports to", s.gmail_address)


def show_settings(s):
    rows = [
        ["Location", s.location_name],
        ["Coordinates", "%.4f, %.4f" % (s.latitude, s.longitude)],
        ["Units", "%s, %s" % (s.t_unit, s.w_unit)],
        ["Schedule", ", ".join(s.schedule_times)],
        ["Groq model", s.groq_model],
        ["Groq API key", "set" if s.groq_api_key else "not set"],
        ["Gmail sender", s.gmail_address or "not set"],
        ["Recipient", s.recipient or "not set"],
        ["Gmail app password", "set" if s.gmail_app_password else "not set"],
    ]
    print(render_table(["Setting", "Value"], rows))


def settings_menu(s):
    while True:
        print("\nSETTINGS")
        show_settings(s)
        print("\n 1  Change location and coordinates\n 2  Change schedule times\n"
              " 3  Change email addresses\n 4  Enter credentials (session only)\n 5  Back")
        choice = ask("Select").strip()
        if choice == "1":
            s.location_name = ask("Location name", s.location_name)
            s.latitude = ask_float("Latitude", s.latitude, -90, 90)
            s.longitude = ask_float("Longitude", s.longitude, -180, 180)
        elif choice == "2":
            raw = ask("Times, comma separated (HH:MM, 24-hour)", ",".join(s.schedule_times))
            try:
                s.schedule_times = parse_times([x for x in raw.split(",") if x.strip()])
            except AgentError as e:
                print("Error: %s" % e)
        elif choice == "3":
            s.gmail_address = ask("Sender Gmail address", s.gmail_address)
            s.email_to = ask("Recipient address", s.recipient)
        elif choice == "4":
            key = getpass.getpass("Groq API key (Enter to keep current): ").strip()
            if key:
                s.groq_api_key = key
            pw = getpass.getpass("Gmail App Password (Enter to keep current): ").strip()
            if pw:
                s.gmail_app_password = pw
        elif choice == "5":
            return
        else:
            print("Invalid choice.")


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except AgentError as e:
        print("\nError: %s\n" % e)
    except KeyboardInterrupt:
        print("\nCancelled.")
    return None


def menu(s):
    print("\nWEATHER AGENT - %s" % s.location_name)
    while True:
        print("\n 1  Show weather report now\n 2  Generate report and email it now\n"
              " 3  Start scheduler\n 4  Test connections\n 5  Settings\n 6  Exit")
        choice = ask("Select an option [1-6]").strip()
        if choice == "1":
            prompt_groq_key(s)
            safe(run_job, s, False)
        elif choice == "2":
            prompt_groq_key(s)
            prompt_email_settings(s)
            safe(run_job, s, True)
        elif choice == "3":
            prompt_groq_key(s)
            prompt_email_settings(s)
            if missing_email_settings(s):
                print("\nError: %s\n" % "Email is not configured. Missing: " + ", ".join(missing_email_settings(s)) + ".")
                continue
            safe(run_scheduler, s)
        elif choice == "4":
            prompt_groq_key(s)
            prompt_email_settings(s)
            safe(check_connections, s)
        elif choice == "5":
            settings_menu(s)
        elif choice == "6":
            print("Goodbye.")
            return
        else:
            print("Invalid choice. Enter a number from 1 to 6.")


# ============================================================================
# SELF-TESTS  (python app.py --test)  -- offline: local fake servers and mocks
# ============================================================================

def _fixture(rain=False, wind=12.0, storm=False):
    start = datetime(2026, 12, 16)
    times = [(start + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00") for i in range(48)]
    wet = lambda i: rain and 16 <= i <= 20
    code = lambda i: 95 if (storm and wet(i)) else (63 if wet(i) else 1)
    return {
        "current": {"time": "2026-12-16T14:30", "temperature_2m": 29.4, "relative_humidity_2m": 70,
                    "apparent_temperature": 33.1, "precipitation": 0.0, "weather_code": 2,
                    "cloud_cover": 40, "wind_speed_10m": wind, "wind_gusts_10m": wind + 8, "is_day": 1},
        "hourly": {"time": times,
                   "temperature_2m": [26 + (i % 12) * 0.5 for i in range(48)],
                   "precipitation_probability": [85 if wet(i) else 5 for i in range(48)],
                   "precipitation": [2.5 if wet(i) else 0.0 for i in range(48)],
                   "weather_code": [code(i) for i in range(48)],
                   "wind_speed_10m": [wind] * 48},
        "daily": {"time": ["2026-12-16", "2026-12-17"], "weather_code": [63 if rain else 2, 1],
                  "temperature_2m_max": [31.0, 32.0], "temperature_2m_min": [24.0, 24.5],
                  "precipitation_sum": [12.0 if rain else 0.0, 0.0],
                  "precipitation_probability_max": [85 if rain else 10, 10],
                  "wind_speed_10m_max": [wind + 6, 18.0], "uv_index_max": [7.5, 8.0],
                  "sunrise": ["2026-12-16T06:15", "2026-12-17T06:16"],
                  "sunset": ["2026-12-16T17:50", "2026-12-17T17:51"]},
    }


def _settings(**kw):
    base = dict(groq_api_key="", gmail_address="", gmail_app_password="", email_to="")
    base.update(kw)
    return Settings(**base)


GOOD_MODEL_JSON = {
    "headline": "Warm and partly cloudy with a rain risk this evening.",
    "umbrella_decision": "yes", "umbrella_reason": "Rain chance reaches 85% around 17:00.",
    "transport_choice": "car", "transport_reason": "Wet roads make cycling unsafe.",
    "clothing": "Light clothing with a waterproof layer.",
    "rain_preparation": "Carry an umbrella.", "best_time_to_travel": "Before 16:00.",
    "alerts": [],
}


class FakeAPI(BaseHTTPRequestHandler):
    mode = "ok"
    rain = False
    last_query = None
    last_groq = None

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        FakeAPI.last_query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if FakeAPI.mode == "weather_400":
            return self._send(400, {"error": True, "reason": "Latitude must be in range of -90 to 90"})
        self._send(200, _fixture(rain=FakeAPI.rain))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        FakeAPI.last_groq = {"body": json.loads(self.rfile.read(n)), "auth": self.headers.get("Authorization"),
                             "ua": self.headers.get("User-Agent")}
        if FakeAPI.mode == "groq_401":
            return self._send(401, {"error": {"message": "Invalid API Key"}})
        content = "not json at all" if FakeAPI.mode == "groq_badjson" else json.dumps(GOOD_MODEL_JSON)
        self._send(200, {"choices": [{"message": {"content": content}}]})


class FakeClock:
    def __init__(self, start):
        self.now = start
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, secs):
        self.sleeps.append(secs)
        self.now += timedelta(seconds=secs)


class CoreTests(unittest.TestCase):
    def test_weather_code_descriptions(self):
        self.assertEqual(describe_code(0), "Clear sky")
        self.assertEqual(describe_code(95), "Thunderstorm")
        self.assertTrue(describe_code(12345).startswith("Unknown"))
        self.assertEqual(describe_code(None), "Unknown")

    def test_hourly_rows_start_at_next_hour(self):
        rows = hourly_rows(_fixture())
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0]["time"], "15:00")
        self.assertEqual(rows[-1]["time"], "02:00 (+1d)")

    def test_summary_values(self):
        s = _settings()
        sm = build_summary(_fixture(), s)
        self.assertEqual(sm["current"]["temperature"], 29.4)
        self.assertEqual(sm["today"]["sunrise"], "06:15")
        self.assertEqual(sm["units"]["temperature"], "C")

    def test_null_values_do_not_crash(self):
        d = _fixture()
        d["hourly"]["precipitation_probability"] = [None] * 48
        d["current"]["wind_gusts_10m"] = None
        sm = build_summary(d, _settings())
        self.assertEqual(sm["next_12_hours"][0]["rain_chance_pct"], 0)
        self.assertEqual(sm["current"]["wind_gusts"], 0.0)

    def test_fetch_validation(self):
        s = _settings()
        with mock.patch.dict(globals(), {"http_json": lambda *a, **k: {"current": {}}}):
            with self.assertRaises(AgentError):
                fetch_weather(s)
        with mock.patch.dict(globals(), {"http_json": lambda *a, **k: {"error": True, "reason": "bad"}}):
            with self.assertRaises(AgentError):
                fetch_weather(s)

    def test_rule_based_rain(self):
        s = _settings()
        a = rule_based_analysis(build_summary(_fixture(rain=True), s), s)
        self.assertEqual(a["umbrella_decision"], "Yes")
        self.assertEqual(a["transport_choice"], "Car")
        self.assertIn("from 16:00 to 20:00", a["umbrella_reason"])

    def test_rule_based_dry(self):
        s = _settings()
        a = rule_based_analysis(build_summary(_fixture(), s), s)
        self.assertEqual(a["umbrella_decision"], "No")
        self.assertEqual(a["transport_choice"], "Bike")
        self.assertEqual(a["alerts"], [])
        self.assertIn("No rain preparation", a["rain_preparation"])

    def test_rule_based_storm_and_wind(self):
        s = _settings()
        a = rule_based_analysis(build_summary(_fixture(rain=True, storm=True, wind=55), s), s)
        self.assertEqual(a["transport_choice"], "Car")
        self.assertTrue(any("Thunderstorm" in x for x in a["alerts"]))
        self.assertTrue(any("wind" in x.lower() for x in a["alerts"]))

    def test_fahrenheit_logic(self):
        s = _settings(temp_unit="fahrenheit")
        self.assertAlmostEqual(to_c(212, s), 100)
        self.assertEqual(s.t_unit, "F")

    def test_normalize_rejects_invalid_and_cleans(self):
        fb = rule_based_analysis(build_summary(_fixture(), _settings()), _settings())
        out = normalize_analysis({"umbrella_decision": "maybe", "transport_choice": "BIKE",
                                  "headline": "Nice day \u2600\ufe0f at 30\u00b0C \u2014 enjoy",
                                  "alerts": "nope"}, fb)
        self.assertEqual(out["umbrella_decision"], fb["umbrella_decision"])
        self.assertEqual(out["transport_choice"], "Bike")
        self.assertEqual(out["headline"], "Nice day at 30 C - enjoy")
        self.assertEqual(out["alerts"], fb["alerts"])
        self.assertEqual(out["clothing"], fb["clothing"])

    def test_report_is_plain_ascii_tables(self):
        s = _settings()
        sm = build_summary(_fixture(rain=True), s)
        a = rule_based_analysis(sm, s)
        rep = build_report(sm, a, "Rule-based", s, datetime(2026, 12, 16, 14, 30))
        text, html = render_text(rep), render_html(rep)
        self.assertTrue(all(ord(c) < 128 for c in text))
        for needle in ("CURRENT CONDITIONS", "NEXT 12 HOURS", "RECOMMENDATIONS", "Umbrella", "+---"):
            self.assertIn(needle, text)
        self.assertIn("<table", html)
        self.assertNotIn("background", html)
        self.assertIn("Umbrella: Yes", rep["subject"])
        widths = {len(l) for l in text.splitlines() if l.startswith(("+", "|"))}
        self.assertTrue(all(w <= 120 for w in widths))

    def test_table_wraps_long_cells(self):
        t = render_table(["A", "B"], [["x", "word " * 30]], [None, 30])
        lines = t.splitlines()
        self.assertTrue(len(lines) > 6)
        self.assertEqual(len({len(l) for l in lines}), 1)

    def test_http_retry_on_server_error(self):
        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b'{"ok": true}'
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.HTTPError(req.full_url, 503, "unavailable", {}, None)
            return Resp()
        with mock.patch("urllib.request.urlopen", fake_urlopen), mock.patch("time.sleep"):
            self.assertEqual(http_json("https://example.test/x"), {"ok": True})
        self.assertEqual(calls["n"], 3)

    def test_http_no_retry_on_client_error(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            raise urllib.error.HTTPError(req.full_url, 401, "unauthorized", {}, None)
        with mock.patch("urllib.request.urlopen", fake_urlopen), mock.patch("time.sleep"):
            with self.assertRaises(AgentError):
                http_json("https://example.test/x")
        self.assertEqual(calls["n"], 1)


class HttpFlowTests(unittest.TestCase):
    """Exercises the real urllib code paths against a local fake Open-Meteo + Groq server."""

    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeAPI)
        cls.base = "http://127.0.0.1:%d" % cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeAPI.mode, FakeAPI.rain = "ok", False
        patcher = mock.patch.dict(globals(), {"OPEN_METEO_URL": self.base + "/v1/forecast",
                                              "GROQ_URL": self.base + "/openai/v1/chat/completions"})
        patcher.start()
        self.addCleanup(patcher.stop)
        sleeper = mock.patch("time.sleep")
        sleeper.start()
        self.addCleanup(sleeper.stop)

    def test_weather_request_parameters(self):
        s = _settings(latitude=12.5, longitude=79.25)
        fetch_weather(s)
        q = FakeAPI.last_query
        self.assertEqual(q["latitude"], ["12.5"])
        self.assertEqual(q["longitude"], ["79.25"])
        self.assertEqual(q["timezone"], ["auto"])
        self.assertIn("precipitation_probability", q["hourly"][0])

    def test_weather_api_error_is_reported(self):
        FakeAPI.mode = "weather_400"
        with self.assertRaises(AgentError) as cm:
            fetch_weather(_settings())
        self.assertIn("Latitude", str(cm.exception))

    def test_groq_success_path(self):
        FakeAPI.rain = True
        s = _settings(groq_api_key="gsk_test")
        sm = build_summary(fetch_weather(s), s)
        analysis, source = analyze(sm, s)
        self.assertTrue(source.startswith("Groq"))
        self.assertEqual(analysis["umbrella_decision"], "Yes")
        self.assertEqual(analysis["transport_choice"], "Car")
        sent = FakeAPI.last_groq
        self.assertEqual(sent["auth"], "Bearer gsk_test")
        self.assertEqual(sent["body"]["model"], s.groq_model)
        self.assertIn("Chennai", sent["body"]["messages"][1]["content"])
        self.assertTrue(sent["ua"].startswith("weather-agent"))

    def test_groq_failures_fall_back(self):
        s = _settings(groq_api_key="gsk_test")
        sm = build_summary(fetch_weather(s), s)
        for mode in ("groq_401", "groq_badjson"):
            FakeAPI.mode = mode
            analysis, source = analyze(sm, s)
            self.assertEqual(source, "Rule-based (Groq unavailable)", mode)
            self.assertIn(analysis["umbrella_decision"], ("Yes", "No", "Optional"))

    def test_no_groq_key_uses_rules(self):
        s = _settings()
        _, source = analyze(build_summary(fetch_weather(s), s), s)
        self.assertEqual(source, "Rule-based (no Groq API key)")

    def test_full_job_with_email(self):
        FakeAPI.rain = True
        s = _settings(groq_api_key="gsk_test", gmail_address="me@gmail.com",
                      gmail_app_password="abcd efgh ijkl mnop", email_to="you@example.com")
        with mock.patch("smtplib.SMTP_SSL") as smtp:
            srv = smtp.return_value.__enter__.return_value
            with mock.patch("sys.stdout"):
                report = run_job(s, send=True, show=True)
        srv.login.assert_called_once_with("me@gmail.com", "abcdefghijklmnop")
        msg = srv.send_message.call_args[0][0]
        self.assertEqual(msg["To"], "you@example.com")
        self.assertEqual(msg["From"], "me@gmail.com")
        self.assertTrue(msg.is_multipart())
        self.assertIn("Umbrella: Yes", msg["Subject"])
        self.assertEqual(report["subject"], msg["Subject"])

    def test_job_refuses_to_send_without_email_config(self):
        with self.assertRaises(AgentError):
            run_job(_settings(), send=True, show=False)


class EmailTests(unittest.TestCase):
    def setUp(self):
        self.s = _settings(gmail_address="me@gmail.com", gmail_app_password="pw")
        sleeper = mock.patch("time.sleep")
        sleeper.start()
        self.addCleanup(sleeper.stop)

    def test_recipient_defaults_to_sender(self):
        self.assertEqual(self.s.recipient, "me@gmail.com")

    def test_missing_config(self):
        with self.assertRaises(AgentError) as cm:
            send_email(_settings(), "s", "t", "<p>h</p>")
        self.assertIn("GMAIL_ADDRESS", str(cm.exception))

    def test_uses_ssl_gmail_endpoint(self):
        with mock.patch("smtplib.SMTP_SSL") as smtp:
            send_email(self.s, "subj", "text", "<p>html</p>")
        self.assertEqual(smtp.call_args[0][:2], ("smtp.gmail.com", 465))

    def test_auth_failure_is_not_retried(self):
        with mock.patch("smtplib.SMTP_SSL") as smtp:
            smtp.return_value.__enter__.return_value.login.side_effect = \
                smtplib.SMTPAuthenticationError(535, b"bad credentials")
            with self.assertRaises(AgentError) as cm:
                send_email(self.s, "s", "t", "<p>h</p>")
        self.assertIn("App Password", str(cm.exception))
        self.assertEqual(smtp.call_count, 1)

    def test_connection_errors_retry_then_fail(self):
        with mock.patch("smtplib.SMTP_SSL", side_effect=OSError("network down")) as smtp:
            with self.assertRaises(AgentError):
                send_email(self.s, "s", "t", "<p>h</p>")
        self.assertEqual(smtp.call_count, 3)

    def test_connection_recovers_on_retry(self):
        ok = mock.MagicMock()
        with mock.patch("smtplib.SMTP_SSL", side_effect=[OSError("blip"), ok]) as smtp:
            send_email(self.s, "s", "t", "<p>h</p>")
        self.assertEqual(smtp.call_count, 2)


class SchedulerTests(unittest.TestCase):
    def test_parse_times(self):
        self.assertEqual(parse_times(["17:30", "7:05", "07:05"]), ["07:05", "17:30"])
        for bad in (["25:00"], ["noon"], ["07:60"], []):
            with self.assertRaises(AgentError):
                parse_times(bad)

    def test_next_run(self):
        times = ["07:30", "17:30"]
        self.assertEqual(next_run(datetime(2026, 12, 16, 6, 0), times), datetime(2026, 12, 16, 7, 30))
        self.assertEqual(next_run(datetime(2026, 12, 16, 7, 30), times), datetime(2026, 12, 16, 17, 30))
        self.assertEqual(next_run(datetime(2026, 12, 16, 18, 0), times), datetime(2026, 12, 17, 7, 30))
        self.assertEqual(next_run(datetime(2026, 12, 31, 23, 59), times), datetime(2027, 1, 1, 7, 30))

    def test_scheduler_runs_at_configured_times(self):
        clock = FakeClock(datetime(2026, 12, 16, 7, 29, 30))
        fired = []
        s = _settings(gmail_address="me@gmail.com", gmail_app_password="pw", schedule_times=["07:30", "17:30"])
        with mock.patch("sys.stdout"):
            run_scheduler(s, max_runs=3, now_fn=clock, sleep_fn=clock.sleep, job=lambda: fired.append(clock.now))
        self.assertEqual(fired, [datetime(2026, 12, 16, 7, 30), datetime(2026, 12, 16, 17, 30),
                                 datetime(2026, 12, 17, 7, 30)])

    def test_scheduler_retries_failed_job(self):
        clock = FakeClock(datetime(2026, 12, 16, 7, 29, 30))
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise AgentError("temporary outage")
        s = _settings(gmail_address="me@gmail.com", gmail_app_password="pw", schedule_times=["07:30"])
        with mock.patch("sys.stdout"):
            run_scheduler(s, max_runs=1, now_fn=clock, sleep_fn=clock.sleep, job=flaky)
        self.assertEqual(calls["n"], 2)
        self.assertIn(RETRY_DELAY_SECONDS, clock.sleeps)

    def test_scheduler_survives_unexpected_errors_and_gives_up(self):
        clock = FakeClock(datetime(2026, 12, 16, 7, 29, 30))
        calls = {"n": 0}

        def broken():
            calls["n"] += 1
            raise RuntimeError("boom")
        s = _settings(gmail_address="me@gmail.com", gmail_app_password="pw", schedule_times=["07:30"])
        with mock.patch("sys.stdout"), mock.patch("traceback.print_exc"):
            run_scheduler(s, max_runs=2, now_fn=clock, sleep_fn=clock.sleep, job=broken)
        self.assertEqual(calls["n"], 2 * MAX_JOB_ATTEMPTS)

    def test_scheduler_requires_email_config_and_valid_times(self):
        with self.assertRaises(AgentError):
            run_scheduler(_settings(), max_runs=1)
        with self.assertRaises(AgentError):
            run_scheduler(_settings(gmail_address="a@b.c", gmail_app_password="x", schedule_times=["bad"]), max_runs=1)


class MenuTests(unittest.TestCase):
    def test_menu_navigation_and_exit(self):
        inputs = iter(["9", "5", "5", "6"])
        s = _settings()
        with mock.patch("builtins.input", lambda *_: next(inputs)), mock.patch("sys.stdout"):
            menu(s)

    def test_settings_changes_are_validated(self):
        inputs = iter(["2", "7:5, 18:00", "2", "bad time", "5"])
        s = _settings()
        with mock.patch("builtins.input", lambda *_: next(inputs)), mock.patch("sys.stdout"):
            settings_menu(s)
        self.assertEqual(s.schedule_times, ["07:05", "18:00"])

    def test_menu_shows_error_instead_of_crashing(self):
        inputs = iter(["1", "6"])
        with mock.patch("builtins.input", lambda *_: next(inputs)), mock.patch("sys.stdout"), \
                mock.patch.dict(globals(), {"fetch_weather": mock.Mock(side_effect=AgentError("no network"))}):
            menu(_settings())


def run_self_tests():
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(c) for c in
                               (CoreTests, HttpFlowTests, EmailTests, SchedulerTests, MenuTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


# ============================================================================
# ENTRY POINT
# ============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="AI-powered Weather Agent")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--now", action="store_true", help="print a weather report")
    g.add_argument("--send", action="store_true", help="print a report and email it")
    g.add_argument("--schedule", action="store_true", help="run the scheduler")
    g.add_argument("--check", action="store_true", help="test Open-Meteo, Groq and Gmail connectivity")
    g.add_argument("--test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args(argv)

    if args.test:
        return run_self_tests()

    s = Settings()
    try:
        if args.now:
            prompt_groq_key(s)
            run_job(s, send=False)
        elif args.send:
            prompt_groq_key(s)
            prompt_email_settings(s)
            run_job(s, send=True)
        elif args.schedule:
            prompt_groq_key(s)
            prompt_email_settings(s)
            run_scheduler(s)
        elif args.check:
            check_connections(s)
        else:
            menu(s)
    except AgentError as e:
        print("Error: %s" % e, file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
