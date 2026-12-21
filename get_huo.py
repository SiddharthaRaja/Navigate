"""Download the Hyderabad Urban Observatory layers Navigate can use, as GeoParquet.

The map at hyderabad.urbanobservatory.in/maps reads a public catalogue (data/layers.json). Each vector layer in it
has a GeoParquet download link; the site just hides the button (SHOW_DOWNLOADS = false in js/config.js).
Run from the Navigate folder:  python get_huo.py
Files land in data/raw/huo/. The catalogue is saved too, so we keep each layer's source and attribution.
"""
import json
import os
import urllib.request

BASE = "https://hyderabad.urbanobservatory.in/data/"
OUT = os.path.join("data", "raw", "huo")
WANT = [
    # named points / places for the lookup
    "anganwadi_telangana", "parks", "open_spaces", "playgrounds", "heritage_buildings", "landmarks_1942",
    "annapurna_canteens", "market_complex", "metro_stations", "mmts_stations", "tgsrtc_bus_stops",
    "two_bhk_plot_centroids", "lakes_tanks", "water_stagnation_points", "night_shelters",
    # areas: pincode shapes (not just centres), wards, circles, zones
    "pincodes", "ghmc_wards_2026", "ghmc_wards_150", "circles_2026", "zones_2026", "assembly_constituencies",
    "highway_state", "highway_national",
]


def get(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Navigate research download)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        f.write(r.read())
    return os.path.getsize(path)


os.makedirs(OUT, exist_ok=True)
get(BASE + "layers.json", os.path.join(OUT, "layers.json"))
cat = json.load(open(os.path.join(OUT, "layers.json"), encoding="utf-8"))
by_id = {l["id"]: l for l in cat["layers"]}
print("catalogue release", cat.get("release"), "-", len(by_id), "layers")
for lid in WANT:
    l = by_id.get(lid)
    url = (l or {}).get("download", {}).get("parquet")
    if not url:
        print(f"  {lid}: no download link, skipped")
        continue
    try:
        n = get(url, os.path.join(OUT, f"{lid}.parquet"))
        print(f"  {lid}: {n/1e6:.2f} MB, {l.get('feature_count')} features, source: {l.get('source_name') or '-'}")
    except Exception as e:
        print(f"  {lid}: FAILED {e}")
print("done ->", os.path.abspath(OUT))
