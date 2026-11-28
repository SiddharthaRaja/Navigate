"""The friends-and-family test set: real addresses typed by real people, with the pin dropped at the entrance.

PRIVATE. These rows never leave the private data folder: no git, no website, no Hugging Face. They are added to the
test file as split "test_ff" with source "private", so every notebook that scores test scores them too, and the
website export (bench/explorer.py) drops every private row before it writes anything.

Input: the form's CSV export. Column names are matched loosely:
  address text  : the first column whose name contains "address"
  location      : columns named lat / lon (or latitude / longitude), or one column holding "17.44, 78.39" or a
                  Google Maps link (…@17.44,78.39… or …q=17.44,78.39…)
"""
import re

import numpy as np
import pandas as pd

SPLIT, SOURCE = "test_ff", "private"
_PAIR = re.compile(r"(-?\d{1,2}\.\d{3,})\s*,\s*(-?\d{1,3}\.\d{3,})")


def _pair(v):
    m = _PAIR.search(str(v)) if isinstance(v, str) else None
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def load_private(csv_path, bbox=(16.9, 77.9, 17.9, 79.0)):
    raw = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in raw.columns}
    text_col = next((c for k, c in cols.items() if "address" in k), None)
    assert text_col, f"no column with 'address' in its name: {list(raw.columns)}"
    lat_col = next((c for k, c in cols.items() if k in ("lat", "latitude")), None)
    lon_col = next((c for k, c in cols.items() if k in ("lon", "lng", "long", "longitude")), None)
    if lat_col and lon_col:
        lat, lon = pd.to_numeric(raw[lat_col], errors="coerce"), pd.to_numeric(raw[lon_col], errors="coerce")
    else:
        loc_col = next((c for k, c in cols.items() if any(w in k for w in ("location", "coordinate", "pin", "map", "link"))
                        and c != text_col), None)
        assert loc_col, f"no location column found: {list(raw.columns)}"
        ll = raw[loc_col].map(_pair)
        lat, lon = ll.map(lambda p: p[0]), ll.map(lambda p: p[1])
    df = pd.DataFrame({"text": raw[text_col].astype(str).str.strip(), "lat": lat.astype(float), "lon": lon.astype(float)})
    ok = df.text.str.len().ge(8) & df.lat.between(bbox[0], bbox[2]) & df.lon.between(bbox[1], bbox[3])
    if (~ok).any():
        print(f"skipped {(~ok).sum()} rows (no text, no location, or location outside Hyderabad)")
    df = df[ok].drop_duplicates("text").reset_index(drop=True)
    df["id"] = [f"ff{i:04d}" for i in range(len(df))]
    df["split"], df["source"], df["abstain"], df["api_subset"] = SPLIT, SOURCE, False, True
    pin = df.text.str.extract(r"\b(5\d{5})\b")[0]
    df["pincode_in_text"] = pin
    df["access_lat"], df["access_lon"] = df["lat"], df["lon"]        # the pin is dropped at the entrance
    df["pincode_true"] = np.nan
    return df


def add_to_test(test, private):
    """Test rows plus the private rows. Replaces any private rows already there, so it can be rerun."""
    base = test[test["split"] != SPLIT]
    out = pd.concat([base, private.reindex(columns=sorted(set(base.columns) | set(private.columns)))], ignore_index=True)
    return out[list(base.columns) + [c for c in private.columns if c not in base.columns]]


def public_only(df):
    """Drop private rows. Everything that publishes (website, Hugging Face) goes through this."""
    return df[df["source"] != SOURCE] if "source" in df else df
