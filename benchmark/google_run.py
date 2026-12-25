"""Repeat the Google run: GOOGLE_MAPS_KEY=... python benchmark/google_run.py

Asks Google's Geocoding API for each test address and writes only how far each answer is from the listing's pin.
Google's coordinates stay in memory and are never saved, shown, or used for training, tuning or choosing a model.
Settings of the published run (25 Dec 2026, 14:15 UTC): raw address text with control characters removed, first result,
region=in, components=country:IN, bounds=17.25,78.25|17.6,78.7. Google's answers change over time, so expect small differences.
Asks 5,796 billable requests: check your quota and price first.
"""
import os
import time
import unicodedata

import pandas as pd
import requests

from score import HERE, haversine

KEY = os.environ["GOOGLE_MAPS_KEY"]
URL = "https://maps.googleapis.com/maps/api/geocode/json"


def ask(text):
    text = " ".join("".join(" " if unicodedata.category(c) == "Cc" else c for c in text).split())
    for i in range(5):
        try:
            r = requests.get(URL, timeout=20, params={"address": text, "key": KEY, "region": "in", "components": "country:IN", "bounds": "17.25,78.25|17.6,78.7"})
            j = r.json()
        except (requests.RequestException, ValueError):
            time.sleep(2 ** (i + 1))
            continue
        if j.get("status") == "OK":
            p = j["results"][0]["geometry"]["location"]
            return p["lat"], p["lng"]
        if j.get("status") in ("ZERO_RESULTS", "INVALID_REQUEST"):
            return None
        if j.get("status") == "REQUEST_DENIED":
            raise SystemExit("Google refused the key: " + j.get("error_message", ""))
        time.sleep(2 ** (i + 1))
    raise SystemExit("Google failed five times in a row, stopping.")


t = pd.read_csv(f"{HERE}/test_addresses.csv", dtype={"id": str}, keep_default_na=False)
rows = []
for k, r in enumerate(t.itertuples(), 1):
    a = ask(r.text)
    rows.append((r.id, round(float(haversine(r.lat, r.lon, *a)), 1) if a else None))
    if k % 500 == 0:
        print(k, "of", len(t), flush=True)
    time.sleep(.12)
pd.DataFrame(rows, columns=["id", "miss_m"]).to_csv(f"{HERE}/google_distances_rerun.csv", index=False)
