"""Area profiles: what kind of place each H3 cell is, so the held-out (cold) areas can cover every kind.

For every H3 resolution-8 cell (about 0.7 sq km) with buildings, from open data only:

  buildings   count per sq km, median footprint, share of large footprints (>= 500 sq m), share tagged 4+ floors
  roads       drivable km per sq km, median segment length (short = old lanes), share of major roads, dead-end proxy
  places      named places per sq km; shops, food, worship, offices/IT, schools, health per sq km
  complexes   named residential complexes and gates per sq km (gated communities)
  land cover  share of the cell that is water, green (parks, forest, scrub), rock/hills, government/military/campus,
              industrial, farmland  (OSM polygons; ESA WorldCover 10 m as a second opinion when it can be read)
  terrain     elevation spread and mean slope (Copernicus 30 m DEM, when it can be read)
  people      population per sq km (Meta/CIESIN 30 m population grid, when it can be read)
  position    km from the city centre and from Charminar, compass quadrant, ring

The cells are then rolled up to H3-7 (the unit of the warm/cold split), given a readable area type by simple rules
(percentile thresholds, so they adapt to the city), and a separate affluence PROXY (big footprints, greenery, hills,
low crowding, gated complexes). There is no public income data at this scale; the proxy is labelled as one.

`stratified_cold` then picks cold cells so every area type, ring and quadrant is represented.
"""
import json
import math
import os
import subprocess

import numpy as np
import pandas as pd

CHARMINAR = (17.3616, 78.4747)

# OSM tag filters for the extra layers notebook 01 does not extract (osmium tags-filter syntax)
LAYERS = {
    "water": "nwr/natural=water nwr/water nwr/landuse=reservoir,basin nwr/waterway=riverbank,dock",
    "green": ("nwr/leisure=park,garden,nature_reserve,golf_course,recreation_ground nwr/landuse=forest,grass,meadow,"
              "recreation_ground,village_green nwr/natural=wood,scrub,grassland,heath"),
    "rock": "nwr/natural=bare_rock,rock,stone,peak,hill,cliff,ridge",
    "gov": ("nwr/landuse=military,institutional,education,religious nwr/military nwr/amenity=university,college,"
            "townhall,courthouse,police,prison nwr/office=government nwr/government"),
    "industrial": "nwr/landuse=industrial,railway,quarry,landfill,brownfield",
    "commercial": "nwr/landuse=commercial,retail",
    "farm": "nwr/landuse=farmland,farmyard,orchard,plant_nursery,aquaculture",
}

DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N17_00_E078_00_DEM/Copernicus_DSM_COG_10_N17_00_E078_00_DEM.tif"
WORLDCOVER_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N15E078_Map.tif"
POP_URL = "https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_general/hrsl_general-latest.vrt"
WORLDCOVER = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water", 90: "wetland"}


# ---------------------------------------------------------------------------------------------- OSM extra layers

def extract_layers(pbf, bbox, work, log=print):
    """Cut the city from the OSM extract and pull each extra layer as polygons. Returns {name: GeoDataFrame (UTM)}."""
    import geopandas as gpd
    from shapely.geometry import shape
    from bench.geo import UTM
    os.makedirs(work, exist_ok=True)
    city = f"{work}/city_layers.osm.pbf"
    b = bbox
    subprocess.run(f'osmium extract -b {b["west"]},{b["south"]},{b["east"]},{b["north"]} "{pbf}" -o {city} --overwrite',
                   shell=True, check=True)
    out = {}
    for name, expr in LAYERS.items():
        subprocess.run(f"osmium tags-filter {city} {expr} -o {work}/{name}.osm.pbf --overwrite", shell=True, check=True)
        subprocess.run(f"osmium export {work}/{name}.osm.pbf -f geojsonseq -x print_record_separator=false "
                       f"-a type,id -o {work}/{name}.geojsonseq --overwrite", shell=True, check=True)
        rows, geoms = [], []
        with open(f"{work}/{name}.geojsonseq") as f:
            for line in f:
                line = line.strip().lstrip("\x1e")
                if not line:
                    continue
                ft = json.loads(line)
                g = shape(ft["geometry"])
                if g.geom_type in ("Polygon", "MultiPolygon"):
                    p = ft["properties"]
                    rows.append({"osm_id": f"{p.get('@type', '?')[0]}{p.get('@id', '')}", "name": p.get("name"),
                                 "tag": next((f"{k}={p[k]}" for k in ("landuse", "natural", "leisure", "military", "amenity",
                                                                    "office", "water", "waterway") if k in p), "")})
                    geoms.append(g)
        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326").drop_duplicates("osm_id")
        out[name] = gdf.to_crs(UTM)
        log(f"{name:11s} {len(gdf):>7,} polygons")
    return out


def save_layers(layers, folder):
    os.makedirs(folder, exist_ok=True)
    for k, g in layers.items():
        g.to_parquet(f"{folder}/layer_{k}.parquet")


def load_layers(folder):
    import geopandas as gpd
    return {k: gpd.read_parquet(f"{folder}/layer_{k}.parquet") for k in LAYERS if os.path.exists(f"{folder}/layer_{k}.parquet")}


# ---------------------------------------------------------------------------------------------- the cell grid

def cell_grid(buildings, res=8, min_buildings=1):
    """Cells with buildings, their centre, area, and 49 sample points (the H3-10 children's centres)."""
    import h3
    col = f"h3_{res}"
    counts = buildings[col].value_counts()
    counts = counts[counts >= min_buildings]
    rows = []
    for c, n in counts.items():
        lat, lon = h3.cell_to_latlng(c)
        rows.append({col: c, "lat": lat, "lon": lon, "area_km2": h3.cell_area(c, unit="km^2"), "n_buildings": int(n)})
    cells = pd.DataFrame(rows)
    samples = [(c, *h3.cell_to_latlng(ch)) for c in cells[col] for ch in h3.cell_to_children(c, res + 2)]
    samples = pd.DataFrame(samples, columns=[col, "lat", "lon"])
    return cells, samples


def _xy(lat, lon):
    from pyproj import Transformer
    from bench.geo import UTM
    t = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    return t.transform(np.asarray(lon, float), np.asarray(lat, float))


# ---------------------------------------------------------------------------------------------- features

def building_features(b, cells, res=8):
    col = f"h3_{res}"
    lev = pd.to_numeric(b.get("building:levels"), errors="coerce") if "building:levels" in b else pd.Series(np.nan, index=b.index)
    d = pd.DataFrame({col: b[col], "fp": b["area_m2"], "large": b["area_m2"] >= 500, "lev": lev})
    g = d.groupby(col).agg(fp_med=("fp", "median"), fp_p90=("fp", lambda s: s.quantile(0.9)), large_share=("large", "mean"),
                           levels_tagged=("lev", lambda s: s.notna().mean()), highrise_share=("lev", lambda s: (s >= 4).sum() / max(1, s.notna().sum())),
                           floor_area=("fp", "sum"))
    out = cells.set_index(col).join(g)
    out["bldg_per_km2"] = out.n_buildings / out.area_km2
    out["built_share"] = (out.floor_area / 1e6 / out.area_km2).clip(0, 1)      # footprint cover
    return out.reset_index()


def road_features(roads_utm, cells, res=8):
    """roads_utm: drivable roads in metres (context.load_roads). Length is split to cells by segment midpoints."""
    import h3
    from pyproj import Transformer
    from bench.geo import UTM
    col = f"h3_{res}"
    r = roads_utm.explode(index_parts=False).reset_index(drop=True)
    mid = r.geometry.interpolate(0.5, normalized=True)
    back = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    lon, lat = back.transform(mid.x.to_numpy(), mid.y.to_numpy())
    r[col] = [h3.latlng_to_cell(a, o, res) for a, o in zip(lat, lon)]
    r["len_m"] = r.geometry.length
    major = r["highway"].isin(["motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"])
    r["major_len"] = np.where(major, r.len_m, 0.0)
    r["lane_len"] = np.where(r["highway"].isin(["residential", "living_street", "service", "unclassified"]), r.len_m, 0.0)
    g = r.groupby(col).agg(road_m=("len_m", "sum"), seg_med_m=("len_m", "median"), major_m=("major_len", "sum"),
                           lane_m=("lane_len", "sum"), segments=("len_m", "size"), named_share=("name", lambda s: s.notna().mean()))
    out = cells.set_index(col).join(g)
    out["road_km_per_km2"] = (out.road_m / 1000 / out.area_km2).fillna(0)
    out["major_share"] = (out.major_m / out.road_m).fillna(0)
    out["lane_share"] = (out.lane_m / out.road_m).fillna(0)
    out["segments_per_km2"] = (out.segments / out.area_km2).fillna(0)
    return out.drop(columns=["road_m", "major_m", "lane_m", "segments"]).reset_index()


POI_GROUPS = {
    "shop": r"^shop=|amenity=marketplace",
    "food": r"amenity=(?:restaurant|cafe|fast_food|food_court|bar|pub)",
    "worship": r"amenity=place_of_worship|building=(?:temple|church|mosque)",
    "office": r"^office=|building=(?:office|commercial)",
    "school": r"amenity=(?:school|college|university|kindergarten)|building=(?:school|college|university)",
    "health": r"amenity=(?:hospital|clinic|doctors|pharmacy|dentist)|^healthcare=",
    "upscale": r"tourism=hotel|shop=(?:mall|department_store|jewelry|car|boutique)|amenity=(?:bank|cinema)|leisure=(?:fitness_centre|sports_centre)",
}


def poi_features(lm, cells, res=8):
    import h3
    col = f"h3_{res}"
    l = lm[["lat", "lon", "category"]].copy()
    l[col] = [h3.latlng_to_cell(a, o, res) for a, o in zip(l.lat, l.lon)]
    cat = l.category.fillna("").astype(str)
    for k, rx in POI_GROUPS.items():
        l[k] = cat.str.contains(rx, regex=True)
    g = l.groupby(col).agg(pois=("lat", "size"), **{k: (k, "sum") for k in POI_GROUPS})
    out = cells.set_index(col).join(g).fillna({k: 0 for k in ["pois", *POI_GROUPS]})
    for k in ["pois", *POI_GROUPS]:
        out[f"{k}_per_km2"] = out[k] / out.area_km2
    for k in POI_GROUPS:                     # mix, not density: OSM is mapped more densely in busy areas
        out[f"{k}_ratio"] = (out[k] / out.pois.where(out.pois >= 5)).fillna(0)
    return out.drop(columns=["pois", *POI_GROUPS]).reset_index()


def complex_features(areas_utm, entrances, cells, res=8):
    """Named residential complexes (gated communities) and gates per sq km."""
    import h3
    col = f"h3_{res}"
    out = cells.set_index(col)
    if areas_utm is not None and len(areas_utm):
        from pyproj import Transformer
        from bench.geo import UTM
        c = areas_utm.geometry.representative_point()
        lon, lat = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True).transform(c.x.to_numpy(), c.y.to_numpy())
        k = pd.Series([h3.latlng_to_cell(a, o, res) for a, o in zip(lat, lon)]).value_counts()
        out["complexes_per_km2"] = k.reindex(out.index).fillna(0) / out.area_km2
    if entrances is not None and len(entrances):
        k = pd.Series([h3.latlng_to_cell(a, o, res) for a, o in zip(entrances.lat, entrances.lon)]).value_counts()
        out["gates_per_km2"] = k.reindex(out.index).fillna(0) / out.area_km2
    return out.reset_index()


def cover_features(layers, cells, samples, res=8):
    """Share of each cell's 49 sample points inside each OSM layer, and distance from the centre to the nearest water
    and green polygon."""
    import shapely
    col = f"h3_{res}"
    x, y = _xy(samples.lat, samples.lon)
    pts = shapely.points(x, y)
    out = cells.set_index(col)
    for name, g in layers.items():
        if not len(g):
            out[f"{name}_share"] = 0.0
            continue
        tree = shapely.STRtree(g.geometry.values)
        hit = np.zeros(len(pts), bool)
        pi, _ = tree.query(pts, predicate="within")
        hit[pi] = True
        out[f"{name}_share"] = pd.Series(hit, index=samples[col]).groupby(level=0).mean().reindex(out.index).fillna(0)
    cx, cy = _xy(out.lat, out.lon)
    cpts = shapely.points(cx, cy)
    for name in ("water", "green", "gov"):
        g = layers.get(name)
        if g is None or not len(g):
            continue
        big = g[g.geometry.area >= (20000 if name == "water" else 10000)]          # ignore ponds, tiny parks and plots
        tree = shapely.STRtree(big.geometry.values)
        _, dist = tree.query_nearest(cpts, return_distance=True, all_matches=False)
        out[f"{name}_dist_km"] = np.round(dist / 1000, 2)
    return out.reset_index()


def raster_features(cells, samples, res=8, log=print):
    """Terrain, land cover and population from public cloud rasters, read only where the sample points fall.
    Each source is optional: a failed read leaves its columns out."""
    col = f"h3_{res}"
    out = cells.set_index(col)
    lon, lat = samples.lon.to_numpy(), samples.lat.to_numpy()
    try:
        import rasterio
    except ImportError:
        log("rasterio missing: no raster features"); return out.reset_index()

    def sample(url):
        with rasterio.open(url) as src:
            return np.array([v[0] for v in src.sample(zip(lon, lat))], float), src.nodata

    try:
        z, nd = sample(DEM_URL)
        z[z == nd] = np.nan
        s = pd.DataFrame({col: samples[col].to_numpy(), "z": z})
        g = s.groupby(col).z
        out["elev_mean_m"], out["elev_range_m"] = g.mean(), g.max() - g.min()
        out["elev_sd_m"] = g.std()                     # ~110 m spacing between sample points: sd ~ hilliness
        log("DEM: ok")
    except Exception as e:
        log(f"DEM: skipped ({type(e).__name__}: {str(e)[:80]})")
    try:
        v, _ = sample(WORLDCOVER_URL)
        s = pd.DataFrame({col: samples[col].to_numpy(), "v": v})
        for code, name in WORLDCOVER.items():
            out[f"wc_{name}"] = (s.v == code).groupby(s[col]).mean()
        log("WorldCover: ok")
    except Exception as e:
        log(f"WorldCover: skipped ({type(e).__name__}: {str(e)[:80]})")
    try:
        p, nd = sample(POP_URL)
        p[(p == nd) | ~np.isfinite(p) | (p < 0)] = 0
        # HRSL is people per ~30 m pixel; 49 samples per cell -> mean people per pixel x pixels per sq km
        s = pd.DataFrame({col: samples[col].to_numpy(), "p": p})
        out["pop_per_km2"] = (s.groupby(col).p.mean() * (1e6 / (30.0 * 30.0))).round(0)
        log("Population: ok")
    except Exception as e:
        log(f"Population: skipped ({type(e).__name__}: {str(e)[:80]})")
    return out.reset_index()


def position_features(cells):
    from bench.geo import CITY_CENTRE, haversine_m
    c = CITY_CENTRE["hyderabad"]
    out = cells.copy()
    out["km_centre"] = np.round(haversine_m(c[0], c[1], out.lat, out.lon) / 1000, 2)
    out["km_charminar"] = np.round(haversine_m(CHARMINAR[0], CHARMINAR[1], out.lat, out.lon) / 1000, 2)
    ang = np.degrees(np.arctan2(out.lat - c[0], (out.lon - c[1]) * math.cos(math.radians(c[0])))) % 360
    out["quadrant"] = pd.cut(ang, [0, 45, 135, 225, 315, 360], labels=["E", "N", "W", "S", "E2"], include_lowest=True).astype(str).replace("E2", "E")
    out["ring"] = pd.cut(out.km_centre, [0, 5, 10, 16, 99], labels=["core", "mid", "outer", "fringe"], include_lowest=True).astype(str)
    return out


# ---------------------------------------------------------------------------------------------- roll-up and types

SUM_LIKE = {"n_buildings", "area_km2", "floor_area"}


def rollup(cells8, res_from=8, res_to=7):
    """Area-weighted means of every feature from H3-8 to H3-7 (counts summed)."""
    import h3
    c8 = cells8.copy()
    c8[f"h3_{res_to}"] = [h3.cell_to_parent(c, res_to) for c in c8[f"h3_{res_from}"]]
    num = [c for c in c8.select_dtypes("number").columns if c not in ("lat", "lon")]
    w = c8.area_km2
    rows = {}
    for k, g in c8.groupby(f"h3_{res_to}"):
        r = {}
        for c in num:
            v = g[c]
            r[c] = v.sum() if c in SUM_LIKE else np.average(v.fillna(v.median() if v.notna().any() else 0), weights=g.area_km2)
        r["cells8"] = len(g)
        rows[k] = r
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = f"h3_{res_to}"
    out["bldg_per_km2"] = out.n_buildings / out.area_km2
    ll = [h3.cell_to_latlng(c) for c in out.index]
    out["lat"], out["lon"] = [a for a, _ in ll], [b for _, b in ll]
    return position_features(out.reset_index())


def _pct(s):
    return s.rank(pct=True)


def affluence_proxy(c):
    """NOT income. A ranking from open signals that usually go with wealthier areas in Indian cities: big footprints,
    greenery, hills, low crowding, gated complexes, upscale places. 0 = lowest in the city, 1 = highest."""
    z = pd.Series(0.0, index=c.index)
    col = lambda k: c[k].fillna(0) if k in c else z
    parts = [_pct(c.fp_med), _pct(col("green_share") + col("wc_tree")), 1 - _pct(c.bldg_per_km2),
             _pct(col("complexes_per_km2")), _pct(col("upscale_per_km2"))]
    if "elev_sd_m" in c:
        parts.append(_pct(c.elev_sd_m))
    return pd.concat(parts, axis=1).mean(axis=1).round(3)


AREA_TYPES = ["institutional / cantonment", "industrial", "lake and green edge", "village fringe", "old-city core",
              "market / commercial core", "IT / office corridor", "planned affluent", "new gated outskirts", "dense residential", "mixed suburban"]


def area_types(c):
    """One readable type per cell, first rule that matches. Thresholds are city percentiles, so they adapt."""
    c = c.copy()
    z = pd.Series(0.0, index=c.index)
    col = lambda k: c[k].fillna(0) if k in c else z
    p = {k: _pct(c[k]) for k in ["bldg_per_km2", "fp_med", "seg_med_m", "office_ratio", "shop_ratio", "upscale_ratio",
                                  "complexes_per_km2", "km_centre", "elev_sd_m"] if k in c}
    hills = p.get("elev_sd_m", z) + 2 * col("rock_share") + col("green_share") + col("wc_tree")
    gov, ind, hi = col("gov_share"), col("industrial_share"), col("highrise_share")
    wg = col("water_share") + col("green_share") + col("rock_share")
    farm = col("farm_share") + col("wc_crop")
    pc = p.get("complexes_per_km2", z)
    t = pd.Series("mixed suburban", index=c.index)
    ppop = _pct(c["pop_per_km2"]) if "pop_per_km2" in c else p["bldg_per_km2"]
    crowd = pd.concat([p["bldg_per_km2"], ppop], axis=1).max(axis=1)          # OSM misses buildings in some areas
    sparse = pd.concat([p["bldg_per_km2"], ppop], axis=1).max(axis=1)
    tree = col("wc_tree") + col("green_share")
    rules = [
        ("dense residential", crowd >= 0.6),
        ("new gated outskirts", (c.km_centre >= 10) & ((pc >= 0.75) | (hi >= 0.3))),
        ("market / commercial core", (p["shop_ratio"] >= 0.7) & (crowd >= 0.6) & (c.km_centre <= 9)),
        ("IT / office corridor", ((p["office_ratio"] >= 0.8) & (p["fp_med"] >= 0.55) & (c.km_centre >= 7)) | (col("commercial_share") >= 0.2)),
        ("village fringe", (sparse <= 0.3) & ((farm >= 0.15) | (c.km_centre >= 14))),
        ("lake and green edge", (col("water_share") + col("green_share") + col("rock_share") >= 0.35) | (col("water_share") >= 0.25)),
        ("industrial", ind >= 0.2),
        ("institutional / cantonment", gov >= 0.3),
        ("old-city core", (c.km_charminar <= 5) & (p["fp_med"] <= 0.55) & (crowd >= 0.6)),
        ("planned affluent", (p["fp_med"] >= 0.6) & (c.km_centre <= 12) & (c.km_charminar > 5) & (p["bldg_per_km2"] <= 0.8) &
         (((p["elev_sd_m"] >= 0.85) & (p["upscale_ratio"] >= 0.6)) if "elev_sd_m" in c
          else ((p["upscale_ratio"] >= 0.9) & (p["bldg_per_km2"] <= 0.75)))),   # Banjara/Jubilee Hills: rocky hills
    ]
    for name, mask in rules:                 # later rules win, so the most specific ones are last
        t[mask.fillna(False)] = name
    c["area_type"] = t
    c["affluence_proxy"] = affluence_proxy(c)
    c["affluence_band"] = pd.qcut(c.affluence_proxy.rank(method="first"), 3, labels=["lower", "middle", "upper"]).astype(str)
    c["density_band"] = pd.qcut(c.bldg_per_km2.rank(method="first"), 3, labels=["sparse", "medium", "dense"]).astype(str)
    return c


def stratified_cold(c7, share=0.12, min_buildings=300, seed=7, min_per_type=2):
    """Pick cold H3-7 cells so every area type is held out (at least `min_per_type` when it has 4+ cells, one when
    it has 2-3), spread over quadrants, rings and affluence bands; about `share` of the cells overall.
    Returns the list of cold cells and a coverage table."""
    rng = np.random.default_rng(seed)
    ok = c7[c7.n_buildings >= min_buildings].copy()
    for t in set(c7.area_type) - set(ok.area_type):      # a type with only small cells (village fringe): its biggest cells
        ok = pd.concat([ok, c7[c7.area_type == t].nlargest(4, "n_buildings")])
    ok["key"] = ok.quadrant + "|" + ok.ring + "|" + ok.affluence_band
    want = max(1, round(share * len(c7)))
    picked = []
    sizes = ok.area_type.value_counts()
    quota = {t: (max(min_per_type, round(share * n)) if n >= 4 else (1 if n >= 2 else 0)) for t, n in sizes.items()}
    for t, q in quota.items():
        g = ok[ok.area_type == t].sample(frac=1, random_state=int(rng.integers(1e9)))
        seen = set()
        for _, r in g.iterrows():                       # prefer a new quadrant/ring/affluence mix each time
            if len([p for p in picked if p[1] == t]) >= q:
                break
            if r.key in seen and len(seen) < g.key.nunique():
                continue
            seen.add(r.key); picked.append((r.iloc[0], t))
    cold = [p[0] for p in picked]
    # top up to the overall share from the largest types, still spreading keys
    rest = ok[~ok.iloc[:, 0].isin(cold)].sample(frac=1, random_state=seed)
    for _, r in rest.iterrows():
        if len(cold) >= want:
            break
        cold.append(r.iloc[0])
    cov = c7.assign(cold=c7.iloc[:, 0].isin(cold))
    table = cov.groupby("area_type").agg(cells=("cold", "size"), cold=("cold", "sum"),
                                         buildings=("n_buildings", "sum")).sort_values("cells", ascending=False)
    return cold, table
