import os
import re
import json
import time
import math
import html as htmllib
import requests
import numpy as np
import pandas as pd
import folium

try:
    from sklearn.cluster import KMeans
except ImportError:
    raise SystemExit("This version uses scikit-learn for the site recommender. Run:  pip install scikit-learn")

try:
    from okc_transit import Transit
except ImportError:
    raise SystemExit("Put okc_transit.py in the same folder as this script.")

CSV_FILE = "okc_data_expanded.csv"
PANTRY_FILE = "Food_Pantry_Locations.csv"
OUTPUT_HTML = "okc_food_map.html"
OUT_DIR = "foodbank_outputs"          # CSVs + summary for the food bank
TIGER_SLEEP = 0.18

TRACT_COLOR = "#b388ff"     # ranked tract badges
PANTRY_COLOR = "#00d1ff"    # neighborhood pantries
HP_COLOR = "#ffd23f"        # "(HP)" partner sites -- CONFIRM what "(HP)" means with the food bank
REC_COLOR = "#7cff6b"       # recommended new sites
NEED_HI, NEED_MID, NEED_LO, NEED_UNK = "#ff4d4d", "#f5a623", "#2ecc8a", "#3d4460"
STATE_FIPS = "40"
COUNTY_FIPS = ["109"]
COUNTY_CACHE = "county_tracts_cache.csv"

# ---- transit (GTFS) settings ----
GTFS_DIR = "gtfs"                      # folder holding the unzipped EMBARK feed (routes.txt, stops.txt, ...)
TRANSIT_DATE = None                    # e.g. datetime.date(2026, 11, 18). None = next Wednesday
TRANSIT_AGENCIES = ("60017",)          # 60017 = EMBARK OKC. Add "4662" for Citylink Edmond
EXCLUDE_ROUTES = ("rt-302", "rt-303", "rt-304")   # Thunder / WCWS event shuttles and the detour route
SNAP_MI = 1.0                          # recommended sites move to a well-served bus stop within this distance

# ---- recommender settings ----
N_RECS = 5          # how many new sites to suggest
GAP_CAP_MI = 4.0    # distances beyond this stop adding weight (a tract 9 mi out isn't "2x worse" than 4 mi)
GAP_FLOOR_MI = 0.25
NEED_EXP = 1.5      # how strongly high-need tracts are favoured over merely moderate ones
RANDOM_SEED = 42

# ---- gap analysis / deliverables settings ----
GAP_NEED_QUANTILE = 0.75   # "high need" = top quarter of tracts by composite score
GAP_FAR_MI = 1.0           # access gap (walk or bus, whichever is shorter) beyond this = gap
STABILITY_RUNS = 20        # re-runs of the recommender with varied seed/weighting. 0 = skip
STABILITY_RADIUS_MI = 1.5  # a re-run "agrees" if it places a site within this distance

# ---- Feeding America "Map the Meal Gap" (optional, county level) ----
FA_FILE = "feeding_america_county.csv"   # fill in from map.feedingamerica.org (see template)
FA_ALLOCATE_MIN_COVERAGE = 0.90          # only spread the county total over tracts if >= this share of county tracts are analysed


# ---------------- helpers ----------------
def clean_number(x):
    if x is None:
        return None
    if isinstance(x, (int, float)) and not pd.isna(x):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() in ("na", "n/a", "nan", "--"):
        return None
    s = s.replace("(", "").replace(")", "").replace("$", "").replace("%", "").replace(",", "")
    s2 = re.sub(r"[^0-9.\-]+", "", s)
    try:
        return float(s2) if s2 != "" else None
    except Exception:
        return None

def parse_latlon_from_any(value):
    if value is None:
        return None, None
    m = re.search(r"(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)", str(value))
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None

def haversine_mi(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def display_name(p):
    return re.sub(r"\s*\(HP\)\s*", "", p["name"], flags=re.I)

def get_centroid_from_tigerweb(geoid):
    """Prefers the Census-published centroid / internal point; falls back to the mean of polygon vertices."""
    services = [
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/16/query",
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts/MapServer/11/query",
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/MapServer/23/query",
    ]
    params = {"where": f"GEOID='{geoid}'", "outFields": "*", "returnGeometry": "true", "f": "json"}
    for svc in services:
        try:
            r = requests.get(svc, params=params, timeout=15)
            if r.status_code != 200:
                continue
            features = r.json().get("features") or []
            if not features:
                continue
            attrs = features[0].get("attributes") or {}
            la = clean_number(attrs.get("CENTLAT")) or clean_number(attrs.get("INTPTLAT"))
            lo = clean_number(attrs.get("CENTLON")) or clean_number(attrs.get("INTPTLON"))
            if la is not None and lo is not None:
                return la, lo
            geom = features[0].get("geometry")
            if not geom:
                continue
            if "rings" in geom:
                pts = [(xy[1], xy[0]) for ring in geom["rings"] for xy in ring]
                if pts:
                    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            if "x" in geom and "y" in geom:
                return float(geom["y"]), float(geom["x"])
        except Exception:
            pass
        finally:
            time.sleep(TIGER_SLEEP)
    return None, None

# ---------------- load CSV ----------------
print(f"Loading '{CSV_FILE}' ...")
df = pd.read_csv(CSV_FILE, dtype=str)
cols = list(df.columns)

# ---------------- detect columns ----------------
tract_col = "Tract_FIPS" if "Tract_FIPS" in cols else None
totalpop_col = next((c for c in cols if "total population" in c.lower()), None)

possible_lat_names = ["latitude", "lat", "centroid_lat", "intptlat", "y"]
possible_lon_names = ["longitude", "lon", "centroid_lon", "intptlon", "x", "lng"]
lat_col = lon_col = None
for c in cols:
    cl = c.strip().lower()
    if cl in possible_lat_names and lat_col is None:
        lat_col = c
    if cl in possible_lon_names and lon_col is None:
        lon_col = c

def find_col(cols, tokens):
    cols_l = {c.lower(): c for c in cols}
    for t in tokens:
        t = t.lower()
        for lc, orig in cols_l.items():
            if t in lc:
                return orig
    return None

if tract_col is None:
    tract_col = find_col(cols, ["tract_fips", "tractfips", "censustract", "geoid", "tract"])
if lat_col is None:
    lat_col = find_col(cols, ["latitude", "lat", "centroid_lat", "intptlat", "y"])
if lon_col is None:
    lon_col = find_col(cols, ["longitude", "lon", "centroid_lon", "intptlon", "x", "lng"])

poverty_col = find_col(cols, ["% below poverty", "poverty", "povertyrate", "poverty_rate"])
income_col = find_col(cols, ["median_income", "medianfamilyincome", "median_family_income", "medianincome"])
lap1_col = find_col(cols, ["one mile", "grocery_1mi", "within one mile", "population within one mile", "lapop1", "lapop1share"])
lap10_col = find_col(cols, ["10 miles", "grocery_10mi", "within 10 miles", "population within 10 miles", "lapop10", "lapop10share"])
snap_col = find_col(cols, ["snap", "lasnap", "snap_share", "snap%"])
obesity_col = find_col(cols, ["adult obesity", "obesity"])
diabetes_col = find_col(cols, ["adult diabetes", "diabetes"])
inactive_col = find_col(cols, ["physically inactive", "inactive", "phys_inactive"])

print("Detected columns (best guesses):")
print(" Tract:", tract_col, "| Lat:", lat_col, "| Lon:", lon_col, "| TotalPop:", totalpop_col)
print(" Poverty:", poverty_col, "| Income:", income_col)
print(" 1mi:", lap1_col, "| 10mi:", lap10_col, "| SNAP:", snap_col)
print(" Health:", obesity_col, diabetes_col, inactive_col, "\n")

# ---------------- clean and build records ----------------
records = []
raw_rows = 0
for _, row in df.iterrows():
    raw_rows += 1
    tract = row.get(tract_col) if tract_col else None
    if tract is None:
        for c in cols:
            if "tract" in c.lower() or "geoid" in c.lower():
                tract = row.get(c)
                break
    if tract is None:
        continue
    records.append({"Tract_FIPS_raw": str(tract).strip(), "row": row})

print(f"Total rows read: {raw_rows}, candidate tract rows found: {len(records)}")

cand = pd.DataFrame(records)
cand["Tract_FIPS_clean"] = cand["Tract_FIPS_raw"].str.replace(r"\D", "", regex=True)
valid_mask = cand["Tract_FIPS_clean"].str.match(r"^\d{11}$", na=False)
valid = cand[valid_mask].copy()
dropped = cand[~valid_mask].copy()
print(f"Valid tracts kept: {len(valid)}; dropped non-tract rows: {len(dropped)}")

# Decide once per column whether it holds counts (people) or percentages.
# The old per-value rule (">100 means count") misread small counts as percents.
def column_is_count(col):
    if col is None:
        return False
    vals = [clean_number(r["row"].get(col)) for _, r in valid.iterrows()]
    vals = [v for v in vals if v is not None]
    return bool(vals) and max(vals) > 100

LAP1_IS_COUNT = column_is_count(lap1_col)
LAP10_IS_COUNT = column_is_count(lap10_col)
print(f" Store-access columns treated as: 1mi={'counts' if LAP1_IS_COUNT else 'percents'}, 10mi={'counts' if LAP10_IS_COUNT else 'percents'}\n")

def to_pct(raw, total_pop, is_count):
    if raw is None:
        return None
    if is_count:
        if total_pop and total_pop > 0:
            return max(0.0, min(100.0, (raw / total_pop) * 100.0))
        return None
    return max(0.0, min(100.0, raw))

rows = []
for _, r in valid.iterrows():
    row = r["row"]
    tract = r["Tract_FIPS_clean"]
    lat = clean_number(row.get(lat_col)) if lat_col and row.get(lat_col) is not None else None
    lon = clean_number(row.get(lon_col)) if lon_col and row.get(lon_col) is not None else None
    if lat is None or lon is None:
        for c in cols:
            plat, plon = parse_latlon_from_any(row.get(c))
            if plat is not None and plon is not None:
                lat = lat or plat
                lon = lon or plon
                break

    total_pop = clean_number(row.get(totalpop_col)) if totalpop_col else None
    rows.append({
        "Tract_FIPS": tract, "lat": lat, "lon": lon, "total_pop": total_pop,
        "poverty": clean_number(row.get(poverty_col)) if poverty_col else None,
        "income": clean_number(row.get(income_col)) if income_col else None,
        "lap1_pct": to_pct(clean_number(row.get(lap1_col)) if lap1_col else None, total_pop, LAP1_IS_COUNT),
        "lap10_pct": to_pct(clean_number(row.get(lap10_col)) if lap10_col else None, total_pop, LAP10_IS_COUNT),
        "snap": clean_number(row.get(snap_col)) if snap_col else None,
        "obesity": clean_number(row.get(obesity_col)) if obesity_col else None,
        "diabetes": clean_number(row.get(diabetes_col)) if diabetes_col else None,
        "inactive": clean_number(row.get(inactive_col)) if inactive_col else None,
    })

work = pd.DataFrame.from_records(rows)
if work.empty:
    raise SystemExit("No valid tract rows found after filtering. Check CSV.")
print(f"Working tracts: {len(work)} (after cleaning)")

# ---------------- composite need score ----------------
def ok(v):
    return v is not None and not pd.isna(v)

def comp_distance_val(r):
    if ok(r["lap1_pct"]):
        return max(0.0, min(1.0, (100.0 - r["lap1_pct"]) / 100.0))
    if ok(r["lap10_pct"]):
        return max(0.0, min(1.0, (100.0 - r["lap10_pct"]) / 100.0))
    return None

def comp_health_val(r):
    parts = [r[k] / 100.0 for k in ("obesity", "diabetes", "inactive") if ok(r[k])]
    return sum(parts) / len(parts) if parts else None

W_POV, W_SNAP, W_HEALTH, W_DIST, W_INC = 0.4, 0.25, 0.35, 0.2, 0.05

composite_scores = []
for _, r in work.iterrows():
    comps, wts = [], []
    if ok(r["poverty"]):
        comps.append(max(0.0, min(1.0, r["poverty"] / 100.0))); wts.append(W_POV)
    if ok(r["snap"]):
        comps.append(max(0.0, min(1.0, r["snap"] / 100.0))); wts.append(W_SNAP)
    h = comp_health_val(r)
    if h is not None:
        comps.append(h); wts.append(W_HEALTH)
    d = comp_distance_val(r)
    if d is not None:
        comps.append(d); wts.append(W_DIST)
    if ok(r["income"]):
        comps.append(max(0.0, min(1.0, 1.0 - (r["income"] / 200000.0)))); wts.append(W_INC)
    composite_scores.append(sum(c * w for c, w in zip(comps, wts)) / sum(wts) if comps else None)

work["composite_score"] = composite_scores
work["rank"] = work["composite_score"].rank(method="min", ascending=False)
work_sorted = work.sort_values(by="composite_score", ascending=False, na_position="last").reset_index(drop=True)

print("\nTop 10 tracts by composite need (higher = worse):")
for i, r in work_sorted.head(10).iterrows():
    cs = r["composite_score"]
    print(f"{int(r['rank']) if not pd.isna(r['rank']) else 'N/A'}. Tract {r['Tract_FIPS']}: score={None if pd.isna(cs) else round(cs, 3)}  poverty={r['poverty']} snap={r['snap']} lap1%={r['lap1_pct']}")

# ---------------- fetch missing centroids ----------------
missing = work_sorted[work_sorted["lat"].isna() | work_sorted["lon"].isna()]
if not missing.empty:
    print(f"\n{len(missing)} tracts missing centroids, trying TIGERweb ...")
    for idx, row in missing.iterrows():
        lat, lon = get_centroid_from_tigerweb(row["Tract_FIPS"])
        if lat is not None and lon is not None:
            work_sorted.at[idx, "lat"] = lat
            work_sorted.at[idx, "lon"] = lon
            print(f"  got centroid for {row['Tract_FIPS']}: {lat}, {lon}")
        else:
            print(f"  could not fetch centroid for {row['Tract_FIPS']}")

# ================================================================
# PANTRIES
# ================================================================
print(f"Loading '{PANTRY_FILE}' ...")
pantry_raw = pd.read_csv(PANTRY_FILE, dtype=str)
pantry_raw.columns = [c.strip().upper() for c in pantry_raw.columns]
pantries, skipped_pantries = [], []
for _, p in pantry_raw.iterrows():
    plat, plon = clean_number(p.get("LATITUDE")), clean_number(p.get("LONGITUDE"))
    name = str(p.get("NAME", "")).strip()
    if plat is None or plon is None:
        skipped_pantries.append(name)
        continue
    pantries.append({
        "name": name, "address": str(p.get("ADDRESS", "")).strip(),
        "city": str(p.get("CITY", "")).strip(), "state": str(p.get("STATE", "")).strip(),
        "zip": str(p.get("ZIP_CODE", "")).strip(), "lat": plat, "lon": plon,
        "hp": "(HP)" in name.upper(),
    })
print(f"Pantries loaded: {len(pantries)} ({sum(1 for p in pantries if p['hp'])} HP); skipped (no coords): {len(skipped_pantries)}")
if skipped_pantries:
    print("  Skipped (no coordinates), geocode these and re-run:", "; ".join(skipped_pantries))

near_name, near_mi, near_cnt = [], [], []
for _, r in work_sorted.iterrows():
    if pd.isna(r["lat"]) or pd.isna(r["lon"]) or not pantries:
        near_name.append(None); near_mi.append(None); near_cnt.append(None)
        continue
    dists = sorted((haversine_mi(float(r["lat"]), float(r["lon"]), p["lat"], p["lon"]), p["name"]) for p in pantries)
    near_name.append(dists[0][1]); near_mi.append(dists[0][0])
    near_cnt.append(sum(1 for d, _n in dists if d <= 1.0))
work_sorted["near_name"] = near_name
work_sorted["near_mi"] = near_mi
work_sorted["pantries_1mi"] = near_cnt

# ================================================================
# TRANSIT: load GTFS, then work out how each tract can really reach a pantry
# ----------------------------------------------------------------
# For every tract:   walking_gap = straight-line miles to the nearest pantry
#                    bus_gap     = best walk + wait + ride + walk trip to ANY pantry that
#                                  sits within walking distance of a stop on a route that
#                                  also stops near the tract, expressed in walking-equivalent miles
#                    access_mi   = the smaller of the two  (this replaces raw distance in the recommender)
# ================================================================
transit = None
if os.path.isdir(GTFS_DIR):
    try:
        print(f"\nLoading GTFS from '{GTFS_DIR}' ...")
        transit = Transit(GTFS_DIR, agencies=TRANSIT_AGENCIES, exclude_routes=EXCLUDE_ROUTES, service_date=TRANSIT_DATE)
    except Exception as ex:
        print("  could not load GTFS, continuing without transit:", ex)
else:
    print(f"\nNo '{GTFS_DIR}' folder found, continuing without transit. (Unzip the EMBARK GTFS feed into it.)")

def best_bus_trip(opts, pantry_list):
    """Fastest bus trip (minutes, pantry, route_id) from a spot with boarding options `opts`."""
    best = (None, None, None)
    if transit is None or not opts:
        return best
    for p in pantry_list:
        if not p.get("opts"):
            continue
        mins, rid = transit.connect(opts, p["opts"])
        if mins is not None and (best[0] is None or mins < best[0]):
            best = (mins, p, rid)
    return best

tract_opts = {}
if transit is not None:
    for p in pantries:
        p["opts"] = transit.options(p["lat"], p["lon"])
        p["routes"] = transit.route_labels(p["opts"])
    n_served = sum(1 for p in pantries if p["opts"])
    print(f"Pantries within {0.5:g} mi of a bus stop: {n_served} of {len(pantries)}")

acc_mi, acc_mode, bus_min_l, bus_pantry_l, bus_route_l, nroutes_l, routes_txt_l, stop_mi_l = ([] for _ in range(8))
for _, r in work_sorted.iterrows():
    if pd.isna(r["lat"]) or pd.isna(r["lon"]):
        for lst in (acc_mi, acc_mode, bus_min_l, bus_pantry_l, bus_route_l, nroutes_l, routes_txt_l, stop_mi_l):
            lst.append(None)
        continue
    walk = r["near_mi"] if not pd.isna(r["near_mi"]) else None
    if transit is None:
        acc_mi.append(walk); acc_mode.append("walk" if walk is not None else None)
        for lst in (bus_min_l, bus_pantry_l, bus_route_l, nroutes_l, routes_txt_l, stop_mi_l):
            lst.append(None)
        continue
    opts = transit.options(float(r["lat"]), float(r["lon"]))
    tract_opts[r["Tract_FIPS"]] = opts
    mins, bp, rid = best_bus_trip(opts, pantries)
    bus_eq = transit.minutes_to_mi(mins) if mins is not None else None
    cands = [(v, m) for v, m in ((walk, "walk"), (bus_eq, "bus")) if v is not None]
    if cands:
        v, m = min(cands)
        acc_mi.append(v); acc_mode.append(m)
    else:
        acc_mi.append(None); acc_mode.append(None)
    bus_min_l.append(mins)
    bus_pantry_l.append(bp["name"] if bp else None)
    bus_route_l.append(transit.routes[rid]["short"] if rid else None)
    nroutes_l.append(len(opts))
    routes_txt_l.append(", ".join(transit.route_labels(opts)))
    stop_mi_l.append(min((o[1] for o in opts.values()), default=None))

work_sorted["access_mi"] = acc_mi
work_sorted["access_mode"] = acc_mode
work_sorted["bus_min"] = bus_min_l
work_sorted["bus_pantry"] = bus_pantry_l
work_sorted["bus_route"] = bus_route_l
work_sorted["n_routes"] = nroutes_l
work_sorted["routes_txt"] = routes_txt_l
work_sorted["stop_mi"] = stop_mi_l

if transit is not None:
    has_xy = work_sorted["lat"].notna() & work_sorted["lon"].notna()
    n_xy = int(has_xy.sum())
    n_bus = int((work_sorted["n_routes"].fillna(0) > 0).sum())
    n_bus_better = int((work_sorted["access_mode"] == "bus").sum())
    print(f"Tracts with a bus route within 0.5 mi: {n_bus} of {n_xy}")
    print(f"Tracts where a bus trip beats walking to the nearest pantry: {n_bus_better}")

# ================================================================
# MACHINE LEARNING: weighted K-means on unmet need
# ----------------------------------------------------------------
# 1. Every tract becomes a point in (miles east, miles north) space.
# 2. Each point gets a weight = need^NEED_EXP x population x access gap,
#    i.e. "how many people with how much need are far from help".
#    The access gap is the walk OR bus trip to the nearest pantry, whichever is shorter,
#    so neighborhoods that a bus line already connects to a pantry count as better served.
# 3. Weighted K-means finds N_RECS cluster centers that sit where that unmet need is
#    concentrated.
# 4. Each center is snapped to a well-served bus stop within SNAP_MI, so a new site
#    can actually be reached by transit. If no stop is nearby it stays put and is flagged.
# 5. Sites are ranked by their share of total unmet need. The after-metric treats each new
#    site as reachable by walking or by any route that serves its stop.
# ================================================================
def recommend_sites_ml(tracts_df, pantry_list, n, seed=RANDOM_SEED):
    pool = tracts_df[tracts_df["lat"].notna() & tracts_df["lon"].notna() & tracts_df["composite_score"].notna()].copy()
    if pool.empty or not pantry_list or n < 1:
        return [], None
    pool = pool.reset_index(drop=True)
    lat = pool["lat"].astype(float).values
    lon = pool["lon"].astype(float).values
    need = pool["composite_score"].astype(float).values
    pop = pool["total_pop"].astype(float)
    pop = pop.fillna(pop.median() if pop.notna().any() else 1.0).clip(lower=1.0).values

    direct = np.array([min(haversine_mi(la, lo, p["lat"], p["lon"]) for p in pantry_list) for la, lo in zip(lat, lon)])
    acc = pool["access_mi"].astype(float).values
    gap = np.where(np.isnan(acc), direct, np.minimum(acc, direct))
    weight = (need ** NEED_EXP) * pop * np.clip(gap, GAP_FLOOR_MI, GAP_CAP_MI)

    ky = 69.0
    kx = 69.0 * math.cos(math.radians(lat.mean()))
    X = np.column_stack([lon * kx, lat * ky])

    k = min(n, len(pool))
    km = KMeans(n_clusters=k, n_init=25, random_state=seed).fit(X, sample_weight=weight)
    centers = km.cluster_centers_
    site_lat, site_lon = centers[:, 1] / ky, centers[:, 0] / kx

    total_w = weight.sum()
    clusters = []
    for c in range(k):
        members = np.where(km.labels_ == c)[0]
        if len(members) == 0:
            continue
        clusters.append((c, members, float(weight[members].sum())))
    clusters.sort(key=lambda t: t[2], reverse=True)

    recs, used_stops = [], set()
    for order, (c, members, w_sum) in enumerate(clusters, 1):
        raw_lat, raw_lon = float(site_lat[c]), float(site_lon[c])
        slat, slon = raw_lat, raw_lon
        rc = {"snapped": False, "stop_name": None, "stop_routes": [], "stop_trips": 0, "moved_mi": 0.0, "opts": {}}
        if transit is not None:
            si = transit.snap(raw_lat, raw_lon, SNAP_MI, used_stops)
            if si is not None:
                used_stops.add(si)
                slat, slon = float(transit.s_lat[si]), float(transit.s_lon[si])
                rc.update({
                    "snapped": True,
                    "stop_name": str(transit.stops.at[si, "stop_name"]),
                    "stop_routes": transit.route_labels(transit.stop_routes[si]),
                    "stop_trips": int(transit.stops.at[si, "trips"]),
                    "moved_mi": haversine_mi(raw_lat, raw_lon, slat, slon),
                    "opts": transit.stop_options(si),
                })
        d_members = [haversine_mi(lat[i], lon[i], slat, slon) for i in members]
        anchor = members[int(np.argmin(d_members))]
        rc.update({
            "order": order, "lat": slat, "lon": slon,
            "tract": pool.loc[anchor, "Tract_FIPS"],
            "tract_rank": int(pool.loc[anchor, "rank"]) if pd.notna(pool.loc[anchor, "rank"]) else None,
            "members": [pool.loc[i, "Tract_FIPS"] for i in members],
            "score": float(np.average(need[members], weights=weight[members])),
            "share": float(w_sum / total_w) if total_w > 0 else 0.0,
            "pop": float(pop[members].sum()),
            "gap_mi": min(haversine_mi(slat, slon, p["lat"], p["lon"]) for p in pantry_list),
        })
        recs.append(rc)

    # does adding the sites actually help? (need- and population-weighted mean access gap)
    after = gap.copy()
    for i in range(len(pool)):
        opts_i = tract_opts.get(pool.loc[i, "Tract_FIPS"], {})
        for rc in recs:
            g = haversine_mi(lat[i], lon[i], rc["lat"], rc["lon"])
            if transit is not None and rc["opts"] and opts_i:
                mins, _rid = transit.connect(opts_i, rc["opts"])
                if mins is not None:
                    g = min(g, transit.minutes_to_mi(mins))
            after[i] = min(after[i], g)
    w = need * pop
    metrics = {
        "before_mi": float(np.average(gap, weights=w)),
        "after_mi": float(np.average(after, weights=w)),
        "tracts_used": int(len(pool)),
    }
    return recs, metrics

recs, rec_metrics = recommend_sites_ml(work_sorted, pantries, N_RECS)
print(f"\nML-recommended new pantry sites ({len(recs)}):")
for rc in recs:
    bus = (f"stop '{rc['stop_name']}' (routes {', '.join(rc['stop_routes'])})" if rc["snapped"]
           else f"no bus stop within {SNAP_MI:g} mi" if transit is not None else "transit not loaded")
    print(f"  #{rc['order']}: near tract {rc['tract']}  {rc['share']*100:.0f}% of unmet need  {len(rc['members'])} tracts  pop={rc['pop']:.0f}  nearest existing pantry {rc['gap_mi']:.2f} mi  |  {bus}")
if rec_metrics:
    print(f"  Need-weighted access gap to a pantry (walk or bus): {rec_metrics['before_mi']:.2f} mi -> {rec_metrics['after_mi']:.2f} mi")
    print(f"  Recommender used {rec_metrics['tracts_used']} of {len(work_sorted)} tracts.")

# ================================================================
# STABILITY: do the recommended areas survive different seeds and weighting strengths?
# ================================================================
def stability_check(base_recs, runs=STABILITY_RUNS):
    global NEED_EXP
    if not base_recs or runs <= 0:
        return [None] * len(base_recs)
    print(f"\nStability check: {runs} re-runs with varied seed and need weighting ...")
    rng = np.random.default_rng(0)
    hits = [0] * len(base_recs)
    orig = NEED_EXP
    try:
        for _ in range(runs):
            NEED_EXP = float(rng.uniform(1.0, 2.0))
            rs, _m = recommend_sites_ml(work_sorted, pantries, N_RECS, seed=int(rng.integers(1_000_000)))
            for j, b in enumerate(base_recs):
                if any(haversine_mi(b["lat"], b["lon"], r["lat"], r["lon"]) <= STABILITY_RADIUS_MI for r in rs):
                    hits[j] += 1
    finally:
        NEED_EXP = orig
    return [h / runs for h in hits]

for rc, s_ in zip(recs, stability_check(recs)):
    rc["stability"] = s_
    if s_ is not None:
        print(f"  site #{rc['order']}: reappeared in {s_*100:.0f}% of re-runs")

# ================================================================
# GAP ANALYSIS: where is need high and access poor?
# ================================================================
scored = work_sorted[work_sorted["composite_score"].notna() & work_sorted["lat"].notna() & work_sorted["lon"].notna()].copy()
_pop = scored["total_pop"].astype(float)
scored["pop_filled"] = _pop.fillna(_pop.median() if _pop.notna().any() else 1.0)
need_cut = float(scored["composite_score"].quantile(GAP_NEED_QUANTILE)) if len(scored) else 1.0

def classify_gap(r):
    high = r["composite_score"] >= need_cut
    acc = r["access_mi"]
    far = pd.isna(acc) or acc > GAP_FAR_MI
    if high and far:
        return "Priority gap"
    if high and r["access_mode"] == "bus" and not pd.isna(r["near_mi"]) and r["near_mi"] > GAP_FAR_MI:
        return "High need, reachable only by bus"
    if high:
        return "High need, pantry nearby"
    if far:
        return "Lower need, far from pantry"
    return "Within reach"

scored["gap_class"] = scored.apply(classify_gap, axis=1)
work_sorted["gap_class"] = work_sorted["Tract_FIPS"].map(dict(zip(scored["Tract_FIPS"], scored["gap_class"])))

# ================================================================
# DELIVERABLES FOR THE FOOD BANK
# ================================================================
os.makedirs(OUT_DIR, exist_ok=True)

# 1) tract-level table
tract_cols = ["Tract_FIPS", "rank", "composite_score", "gap_class", "total_pop", "poverty", "snap",
              "lap1_pct", "near_name", "near_mi", "pantries_1mi", "access_mi", "access_mode",
              "bus_min", "bus_pantry", "bus_route", "n_routes", "routes_txt", "lat", "lon"]
scored[[c for c in tract_cols if c in scored.columns]].to_csv(os.path.join(OUT_DIR, "tract_gap_table.csv"), index=False)

# 2) per-pantry coverage
cov_rows = []
s_lat, s_lon = scored["lat"].astype(float).values, scored["lon"].astype(float).values
s_need, s_pop = scored["composite_score"].astype(float).values, scored["pop_filled"].values
for p in pantries:
    d = np.array([haversine_mi(la, lo, p["lat"], p["lon"]) for la, lo in zip(s_lat, s_lon)])
    near = d <= 1.0
    hi = near & (s_need >= need_cut)
    cov_rows.append({
        "name": display_name(p), "flag_HP": p["hp"], "address": p["address"], "city": p["city"], "zip": p["zip"],
        "tracts_within_1mi": int(near.sum()),
        "residents_within_1mi": int(s_pop[near].sum()),
        "high_need_tracts_within_1mi": int(hi.sum()),
        "high_need_residents_within_1mi": int(s_pop[hi].sum()),
        "bus_routes_within_half_mi": ", ".join(p.get("routes") or []) if transit is not None else "",
        "lat": p["lat"], "lon": p["lon"],
    })
cov = pd.DataFrame(cov_rows)
if not cov.empty:
    cov = cov.sort_values("high_need_residents_within_1mi", ascending=False)
cov.to_csv(os.path.join(OUT_DIR, "pantry_coverage.csv"), index=False)

# 3) recommended site areas
pd.DataFrame([{
    "site": rc["order"], "lat": rc["lat"], "lon": rc["lon"], "anchor_tract": rc["tract"],
    "share_of_unmet_need": round(rc["share"], 3), "tracts_in_cluster": len(rc["members"]),
    "residents": int(rc["pop"]), "avg_need_score": round(rc["score"], 3),
    "nearest_existing_pantry_mi": round(rc["gap_mi"], 2),
    "bus_stop": rc["stop_name"], "bus_routes": ", ".join(rc["stop_routes"]),
    "stability_pct": None if rc.get("stability") is None else round(rc["stability"] * 100),
} for rc in recs]).to_csv(os.path.join(OUT_DIR, "recommended_site_areas.csv"), index=False)

# 4) plain-language summary
hi_mask = scored["composite_score"] >= need_cut
gap_mask = scored["gap_class"] == "Priority gap"
bus_only = scored["gap_class"] == "High need, reachable only by bus"
lines = [
    "OKC FOOD ACCESS: SUMMARY FOR REGIONAL FOOD BANK OF OKLAHOMA",
    f"Tracts analysed: {len(scored)}  |  High-need cutoff: composite score >= {need_cut:.3f} (top {round((1 - GAP_NEED_QUANTILE) * 100)}% of tracts)",
    f"High-need tracts: {int(hi_mask.sum())} (~{int(scored.loc[hi_mask, 'pop_filled'].sum()):,} residents)",
    f"Priority gaps (high need, nearest pantry by walk or bus > {GAP_FAR_MI:g} mi): {int(gap_mask.sum())} tracts, ~{int(scored.loc[gap_mask, 'pop_filled'].sum()):,} residents",
]
if transit is not None:
    lines += [
        f"High-need tracts reachable only by bus: {int(bus_only.sum())} tracts, ~{int(scored.loc[bus_only, 'pop_filled'].sum()):,} residents",
        f"Pantries in the list with no bus stop within 0.5 mi: {sum(1 for p in pantries if not p.get('opts'))} of {len(pantries)}",
    ]
if rec_metrics:
    lines.append(f"Need-weighted average trip to a pantry: {rec_metrics['before_mi']:.2f} mi now -> {rec_metrics['after_mi']:.2f} mi with the {len(recs)} suggested areas")
lines += ["", "Top 5 pantries by high-need residents within 1 mi:"]
lines += [f"  {r.name}: {r.high_need_residents_within_1mi:,} residents ({r.high_need_tracts_within_1mi} tracts)"
          for r in cov.head(5).itertuples(index=False)]
lines += ["", "Suggested site areas (areas to search, not addresses):"]
for rc in recs:
    stab_txt = "" if rc.get("stability") is None else f", held up in {rc['stability'] * 100:.0f}% of {STABILITY_RUNS} re-runs with varied settings"
    lines.append(f"  #{rc['order']} near tract {rc['tract']}: {rc['share'] * 100:.0f}% of unmet need, ~{int(rc['pop']):,} residents, "
                 f"nearest pantry {rc['gap_mi']:.1f} mi{stab_txt}")
lines += ["", "Limits: distances are straight-line; bus times come from the schedule with no transfers; the pantry list has no hours or capacity;",
          "the need score is a composite index, not a measured count of hungry households."]
with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("\n" + "\n".join(lines))
print(f"\nExports written to ./{OUT_DIR}/")

# ---------------- excluded tracts ----------------
excluded = []
for _, r in dropped.iterrows():
    row = r["row"]
    elat = clean_number(row.get(lat_col)) if lat_col else None
    elon = clean_number(row.get(lon_col)) if lon_col else None
    if elat is None or elon is None:
        for c in cols:
            plat, plon = parse_latlon_from_any(row.get(c))
            if plat is not None:
                elat, elon = plat, plon
                break
    excluded.append({"label": r["Tract_FIPS_raw"], "reason": "Invalid / non-tract FIPS (dropped)", "lat": elat, "lon": elon})
for _, r in work_sorted.iterrows():
    if pd.isna(r["lat"]) or pd.isna(r["lon"]):
        excluded.append({"label": r["Tract_FIPS"], "reason": "Valid tract, no centroid found", "lat": None, "lon": None})

def fetch_county_tracts(state_fips, county_list):
    base = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Current/MapServer"
    layer_id = None
    try:
        meta = requests.get(base, params={"f": "json"}, timeout=25).json()
        for l in meta.get("layers", []):
            if str(l.get("name", "")).strip().lower() == "census tracts":
                layer_id = l["id"]
                break
    except Exception as ex:
        print("  could not read TIGERweb layer list:", ex)
    if layer_id is None:
        layer_id = 6
    out = []
    for cty in county_list:
        params = {"where": f"STATE='{state_fips}' AND COUNTY='{cty}'",
                  "outFields": "GEOID,CENTLAT,CENTLON,INTPTLAT,INTPTLON",
                  "returnGeometry": "false", "f": "json", "resultRecordCount": 2000}
        try:
            j = requests.get(f"{base}/{layer_id}/query", params=params, timeout=40).json()
            for f in j.get("features", []):
                a = f.get("attributes", {})
                la = clean_number(a.get("CENTLAT")) or clean_number(a.get("INTPTLAT"))
                lo = clean_number(a.get("CENTLON")) or clean_number(a.get("INTPTLON"))
                if a.get("GEOID") and la is not None and lo is not None:
                    out.append({"GEOID": str(a["GEOID"]), "lat": la, "lon": lo})
            if "error" in j:
                print("  TIGERweb error:", j["error"])
        except Exception as ex:
            print(f"  county {cty} lookup failed:", ex)
    return out

county_tracts = []
if os.path.exists(COUNTY_CACHE):
    county_tracts = pd.read_csv(COUNTY_CACHE, dtype={"GEOID": str}).to_dict("records")
    print(f"Loaded {len(county_tracts)} county tracts from {COUNTY_CACHE}")
else:
    print("Downloading all county tracts from Census TIGERweb ...")
    county_tracts = fetch_county_tracts(STATE_FIPS, COUNTY_FIPS)
    if county_tracts:
        pd.DataFrame(county_tracts).to_csv(COUNTY_CACHE, index=False)
        print(f"  got {len(county_tracts)} tracts (cached to {COUNTY_CACHE})")
    else:
        print("  no county tracts downloaded, excluded dots will be skipped")

analysis_ids = set(work_sorted["Tract_FIPS"].astype(str))
for t in county_tracts:
    if str(t["GEOID"]) not in analysis_ids:
        excluded.append({"label": str(t["GEOID"]), "reason": "In county, not in the analysis",
                         "lat": float(t["lat"]), "lon": float(t["lon"])})

excl_plottable = [e for e in excluded if e["lat"] is not None and e["lon"] is not None]
print(f"Excluded: {len(excluded)} total, {len(excl_plottable)} plottable")

# ================================================================
# FEEDING AMERICA "MAP THE MEAL GAP" CONTEXT (county level)
# ----------------------------------------------------------------
# Map the Meal Gap publishes county and congressional-district estimates, not tract estimates.
# So it is used three ways, never as a tract-level input to the need score:
#   1. Benchmark: county rate, food-insecure people, child rate, meal cost, budget shortfall.
#   2. Coverage honesty: what share of the county's tracts (and people) this analysis covers.
#   3. Optional allocation: when nearly every county tract is analysed, spread the county's
#      food-insecure total across tracts in proportion to population x need score, giving an
#      ESTIMATED count per tract and per suggested area, plus an annual budget shortfall.
# ================================================================
fa_ctx = None
fa_lines = []
verify = []   # verification checks: {"name", "status", "detail"}
n_county_tracts = len(county_tracts)
n_analysed = len(scored)
tract_cov = (n_analysed / n_county_tracts) if n_county_tracts else None
pop_analysed = float(scored["pop_filled"].sum()) if len(scored) else 0.0

if os.path.exists(FA_FILE):
    try:
        fa_row = pd.read_csv(FA_FILE).iloc[0]
        fa_row.index = [str(c).strip().lower() for c in fa_row.index]
        fa_vals = {k: clean_number(fa_row.get(k)) for k in (
            "food_insecure_rate", "food_insecure_people", "child_food_insecurity_rate",
            "avg_meal_cost", "annual_budget_shortfall", "county_population",
            "county_poverty_rate", "county_median_income")}
        fa_county = str(fa_row.get("county", "County")).strip()
        fa_year = str(fa_row.get("year", "")).strip()
        fa_year = "" if fa_year.lower() == "nan" else fa_year
        if any(v is not None for v in fa_vals.values()):
            fa_ctx = {"county": fa_county, "year": fa_year, "rate": fa_vals["food_insecure_rate"],
                      "people": fa_vals["food_insecure_people"], "meal": fa_vals["avg_meal_cost"]}
            fa_lines = [f"FEEDING AMERICA MAP THE MEAL GAP CONTEXT: {fa_county} {fa_year}".strip(),
                        "(County-level estimates. Map the Meal Gap does not publish tract-level figures.)"]
            if fa_vals["food_insecure_rate"] is not None:
                fa_lines.append(f"Food insecurity rate: {fa_vals['food_insecure_rate']:.1f}%")
            if fa_vals["food_insecure_people"] is not None:
                fa_lines.append(f"Food-insecure people: {int(fa_vals['food_insecure_people']):,}")
            if fa_vals["child_food_insecurity_rate"] is not None:
                fa_lines.append(f"Child food insecurity rate: {fa_vals['child_food_insecurity_rate']:.1f}%")
            if fa_vals["avg_meal_cost"] is not None:
                fa_lines.append(f"Average meal cost: ${fa_vals['avg_meal_cost']:.2f}")
            if fa_vals["annual_budget_shortfall"] is not None:
                fa_lines.append(f"Annual food budget shortfall: ${int(fa_vals['annual_budget_shortfall']):,}")

            # coverage honesty
            if tract_cov is not None:
                fa_lines.append(f"This analysis covers {n_analysed} of {n_county_tracts} county tracts ({tract_cov * 100:.0f}%)"
                                f", about {int(pop_analysed):,} residents.")
            if fa_vals["county_population"]:
                fa_lines.append(f"That is about {pop_analysed / fa_vals['county_population'] * 100:.0f}% of the county's population.")

            # optional allocation of the county total to tracts
            fi_people = fa_vals["food_insecure_people"]
            if fi_people and tract_cov is not None and tract_cov >= FA_ALLOCATE_MIN_COVERAGE:
                wts = scored["pop_filled"].values * scored["composite_score"].values
                est = np.minimum(fi_people * wts / wts.sum(), scored["pop_filled"].values)
                scored["est_food_insecure"] = np.round(est).astype(int)
                est_by_tract = dict(zip(scored["Tract_FIPS"], scored["est_food_insecure"]))
                scored[[c for c in tract_cols + ["est_food_insecure"] if c in scored.columns]].to_csv(
                    os.path.join(OUT_DIR, "tract_gap_table.csv"), index=False)
                per_person = (fa_vals["annual_budget_shortfall"] / fi_people) if fa_vals["annual_budget_shortfall"] else None
                fa_lines += ["", "Estimated food-insecure residents in suggested areas (allocation, not a measurement):"]
                for rc in recs:
                    rc["est_fi"] = int(sum(est_by_tract.get(t, 0) for t in rc["members"]))
                    extra = f", about ${rc['est_fi'] * per_person:,.0f} a year in unmet food budget" if per_person else ""
                    fa_lines.append(f"  #{rc['order']}: ~{rc['est_fi']:,} people{extra}")
            else:
                why = (f"only {n_analysed} of {n_county_tracts} county tracts are analysed" if tract_cov is not None
                       else "the county tract list could not be loaded")
                fa_lines.append(f"Per-tract estimates skipped: {why}. Allocating a county total over a partial set of tracts would overstate each one.")

            # ---------------- VERIFICATION LAYER ----------------
            # Consistency checks against county-level figures. These are sanity checks, not validation:
            # Map the Meal Gap has no tract-level truth to compare tract scores against.
            def add_check(name, status, detail):
                verify.append({"name": name, "status": status, "detail": detail})

            # 0) are the figures typed into the CSV consistent with each other?
            if fa_vals["food_insecure_rate"] is not None and fa_vals["food_insecure_people"] and fa_vals["county_population"]:
                implied = fa_vals["food_insecure_people"] / fa_vals["county_population"] * 100
                diff = abs(implied - fa_vals["food_insecure_rate"])
                add_check("Input consistency", "PASS" if diff <= 0.3 else "FLAG",
                          f"people / population = {implied:.1f}% vs listed rate {fa_vals['food_insecure_rate']:.1f}%"
                          + ("" if diff <= 0.3 else ". Recheck the numbers, and that they are from the same year."))
            else:
                add_check("Input consistency", "NOT TESTED", "needs rate, people and county_population in the CSV")

            # 1) coverage
            if tract_cov is None:
                add_check("Coverage", "NOT TESTED", "county tract list unavailable")
            elif tract_cov >= FA_ALLOCATE_MIN_COVERAGE:
                add_check("Coverage", "PASS", f"{n_analysed} of {n_county_tracts} county tracts analysed ({tract_cov * 100:.0f}%)")
            else:
                add_check("Coverage", "LIMITED", f"{n_analysed} of {n_county_tracts} county tracts ({tract_cov * 100:.0f}%). "
                          "Comparisons with county figures are directional only.")

            # 2) direction: do the analysed tracts look worse off than the county overall?
            full_cov = tract_cov is not None and tract_cov >= FA_ALLOCATE_MIN_COVERAGE
            pw = scored["pop_filled"]
            pov = scored["poverty"].astype(float)
            inc = scored["income"].astype(float)
            if fa_vals["county_poverty_rate"] is not None and pov.notna().any():
                t_pov = float(np.average(pov[pov.notna()], weights=pw[pov.notna()]))
                gap_pov = t_pov - fa_vals["county_poverty_rate"]
                if full_cov:
                    add_check("Poverty vs county", "PASS" if abs(gap_pov) <= 2.0 else "FLAG",
                              f"analysed tracts {t_pov:.1f}% vs county {fa_vals['county_poverty_rate']:.1f}%"
                              + ("" if abs(gap_pov) <= 2.0 else ". Large gap with near-full coverage, check the tract data or county figure."))
                else:
                    word = "above" if gap_pov > 0 else "below"
                    add_check("Poverty vs county", "INFO",
                              f"analysed tracts {t_pov:.1f}% vs county {fa_vals['county_poverty_rate']:.1f}% ({abs(gap_pov):.1f} pts {word}). "
                              + ("Higher-than-county food insecurity is expected here." if gap_pov > 0 else "These tracts are not poorer than the county overall."))
            else:
                add_check("Poverty vs county", "NOT TESTED", "needs county_poverty_rate in the CSV (Census QuickFacts)")
            if fa_vals["county_median_income"] is not None and inc.notna().any():
                t_inc = float(np.average(inc[inc.notna()], weights=pw[inc.notna()]))
                ratio = t_inc / fa_vals["county_median_income"]
                if full_cov:
                    add_check("Income vs county", "PASS" if abs(ratio - 1) <= 0.15 else "FLAG",
                              f"analysed tracts ~${t_inc:,.0f} (population-weighted average of tract medians) vs county ${fa_vals['county_median_income']:,.0f}")
                else:
                    add_check("Income vs county", "INFO",
                              f"analysed tracts ~${t_inc:,.0f} vs county ${fa_vals['county_median_income']:,.0f} ({ratio * 100:.0f}% of county)")

            # 3) scale check (near-full coverage only): is spreading the county total plausible tract by tract?
            if "est_food_insecure" in scored.columns:
                raw_est = fi_people * wts / wts.sum()
                capped = int((raw_est > scored["pop_filled"].values).sum())
                rate_i = scored["est_food_insecure"] / scored["pop_filled"] * 100
                add_check("Scale check", "PASS" if capped == 0 else "FLAG",
                          f"implied tract rates {rate_i.min():.0f}% to {rate_i.max():.0f}% (median {rate_i.median():.0f}%); "
                          f"{capped} tracts would exceed their own population" + ("" if capped == 0 else ", so the score may be over-concentrating need."))
            else:
                add_check("Scale check", "NOT TESTED", "needs near-full tract coverage")

            # 4) vintage
            if fa_year:
                add_check("Data vintage", "INFO", f"county figures are {fa_year}; tract inputs may come from a different year")

            v_lines = ["VERIFICATION CHECKS (consistency checks against county figures, not validation: no tract-level truth exists):"]
            v_lines += [f"  [{v['status']}] {v['name']}: {v['detail']}" for v in verify]
            fa_lines += [""] + v_lines
            with open(os.path.join(OUT_DIR, "verification.txt"), "w", encoding="utf-8") as vf:
                vf.write("\n".join(v_lines))
    except Exception as ex:
        print(f"Could not read '{FA_FILE}':", ex)
else:
    print(f"No '{FA_FILE}' found, skipping Feeding America context. (Fill in the template to add it.)")

if fa_lines:
    with open(os.path.join(OUT_DIR, "summary.txt"), "a", encoding="utf-8") as fh:
        fh.write("\n\n" + "\n".join(fa_lines))
    print("\n" + "\n".join(fa_lines))

# ================================================================
# MAP
# ================================================================
m = folium.Map(location=[35.48, -97.50], zoom_start=11, tiles=None, control_scale=False, zoom_control=False)
dark_tl = folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri", name="Dark", max_zoom=16, show=True).add_to(m)
street_tl = folium.TileLayer("OpenStreetMap", name="Street", show=False).add_to(m)
sat_tl = folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Imagery &copy; Esri, Maxar, Earthstar Geographics", name="Satellite", max_zoom=18, show=False).add_to(m)
label_tl = folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    attr="Labels &copy; Esri", name="Labels", overlay=True, max_zoom=16, show=True).add_to(m)

m.get_root().header.add_child(folium.Element("<title>OKC Food Insecurity</title>"))

# ----------------------------------------------------------------
# STYLES (plain string, so CSS braces are safe)
# ----------------------------------------------------------------
CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --glass:rgba(9,12,22,.80); --solid:rgba(9,12,22,.98);
  --line:rgba(255,255,255,.08); --line-2:rgba(255,255,255,.15);
  --text:#e4e8f3; --muted:#7c86a8; --faint:#4e5879;
  --hi:__HI__; --mid:__MID__; --lo:__LO__; --unk:__UNK__;
  --pantry:__PANTRY__; --hp:__HP__; --rec:__REC__; --tract:__TRACT__;
  --mono:'JetBrains Mono',ui-monospace,Menlo,monospace;
  --sans:'Inter',system-ui,-apple-system,sans-serif;
}
html,body{background:#0a0d16}
*{box-sizing:border-box}
button{font-family:var(--sans);color:inherit}
:focus-visible{outline:2px solid var(--tract);outline-offset:2px}

.glass{background:var(--glass);-webkit-backdrop-filter:blur(18px) saturate(1.3);backdrop-filter:blur(18px) saturate(1.3);
  border:1px solid var(--line);border-radius:14px;box-shadow:0 12px 44px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.04)}

/* ---------- title ---------- */
#map-title{position:fixed;top:22px;left:24px;z-index:9999;pointer-events:none;font-family:var(--sans)}
#map-title h1{margin:0;font:600 24px/1.1 var(--sans);letter-spacing:-.025em;color:#fff;text-shadow:0 2px 24px rgba(0,0,0,.95)}
#map-title p{margin:6px 0 0;font:400 11px/1.3 var(--sans);letter-spacing:.09em;text-transform:uppercase;color:rgba(190,198,222,.62);text-shadow:0 1px 10px rgba(0,0,0,.95)}

/* ---------- right panel ---------- */
#panel{position:fixed;top:20px;right:20px;width:344px;max-height:calc(100vh - 40px);z-index:9999;display:flex;flex-direction:column;overflow:hidden;font-family:var(--sans);color:var(--text)}
#panel-head{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 12px 12px 14px}
.seg{display:flex;padding:3px;gap:2px;background:rgba(255,255,255,.05);border:1px solid var(--line);border-radius:9px}
.seg button{padding:6px 13px;font:500 12px var(--sans);letter-spacing:.01em;background:none;border:0;border-radius:6px;color:var(--muted);cursor:pointer;transition:background .15s,color .15s}
.seg button:hover{color:var(--text)}
.seg button[aria-selected=true],.seg button[aria-pressed=true]{background:rgba(255,255,255,.11);color:#fff}
.icon-btn{width:28px;height:28px;display:flex;align-items:center;justify-content:center;background:none;border:1px solid var(--line);border-radius:8px;color:var(--muted);cursor:pointer;font:500 14px var(--mono);transition:border-color .15s,color .15s}
.icon-btn:hover{border-color:var(--line-2);color:var(--text)}

#pills{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;padding:0 14px 12px}
.pill{padding:8px 4px 7px;text-align:center;background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:9px}
.pill b{display:block;font:500 18px/1 var(--mono)}
.pill span{display:block;margin-top:5px;font:400 9.5px/1 var(--sans);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}

.pane{flex:1;min-height:0;overflow-y:auto;border-top:1px solid var(--line)}
.pane[hidden]{display:none}
.pane::-webkit-scrollbar{width:4px}
.pane::-webkit-scrollbar-thumb{background:rgba(255,255,255,.14);border-radius:2px}

.search{position:sticky;top:0;z-index:1;padding:10px 14px;background:var(--solid);border-bottom:1px solid var(--line)}
.search input{width:100%;padding:8px 11px;background:rgba(255,255,255,.05);border:1px solid var(--line);border-radius:8px;color:var(--text);font:400 12px var(--sans)}
.search input::placeholder{color:var(--faint)}
.search input:focus{outline:none;border-color:var(--tract)}

.r-row{display:grid;grid-template-columns:22px 1fr auto;gap:10px;align-items:center;width:100%;padding:10px 14px;background:none;border:0;border-bottom:1px solid rgba(255,255,255,.04);border-left:2px solid transparent;text-align:left;cursor:pointer;transition:background .12s}
.r-row:hover{background:rgba(255,255,255,.045)}
.r-row.on{background:rgba(179,136,255,.09);border-left-color:var(--tract)}
.r-row[disabled]{opacity:.4;cursor:default}
.r-num{font:500 10px var(--mono);color:var(--faint);text-align:right}
.r-tract{font:500 11.5px var(--mono);letter-spacing:.01em}
.r-meta{margin-top:2px;font:400 10.5px var(--sans);color:var(--muted)}
.r-bar{height:3px;margin-top:7px;background:rgba(255,255,255,.07);border-radius:2px;overflow:hidden}
.r-bar i{display:block;height:100%;border-radius:2px}
.r-score{font:500 12px var(--mono)}
.empty{padding:22px 16px;font-size:12px;color:var(--muted)}

#panel-foot{padding:9px 14px;border-top:1px solid var(--line);font:400 10px var(--sans);letter-spacing:.06em;text-transform:uppercase;text-align:center;color:var(--faint)}
#panel.collapsed #pills,#panel.collapsed .pane,#panel.collapsed #panel-foot{display:none}

/* new-sites tab */
.sum{margin:14px;padding:13px 14px;background:rgba(124,255,107,.06);border:1px solid rgba(124,255,107,.22);border-radius:10px}
.sum-l{font:400 11px/1.4 var(--sans);color:var(--muted)}
.sum-n{margin-top:6px;font:500 20px/1 var(--mono);color:var(--rec)}
.sum-n small{font:400 11px var(--sans);color:var(--muted);margin-left:4px}
.s-row{display:grid;grid-template-columns:30px 1fr;gap:12px;align-items:start;width:100%;padding:12px 14px;background:none;border:0;border-top:1px solid rgba(255,255,255,.05);border-left:2px solid transparent;text-align:left;cursor:pointer;transition:background .12s}
.s-row:hover{background:rgba(255,255,255,.045)}
.s-row.on{background:rgba(124,255,107,.07);border-left-color:var(--rec)}
.s-star{width:28px;height:28px;display:flex;align-items:center;justify-content:center;border-radius:50%;background:rgba(124,255,107,.12);border:1.5px solid var(--rec);color:var(--rec);font:600 12px var(--mono)}
.s-title{font:600 12.5px var(--sans)}
.s-title code{font:500 11.5px var(--mono)}
.s-meta{margin-top:3px;font:400 11px/1.45 var(--sans);color:var(--muted)}
.s-bus{margin-top:4px;font:400 11px/1.45 var(--sans);color:var(--text)}
.s-bus.none{color:var(--mid)}
.s-share{display:flex;align-items:center;gap:8px;margin-top:8px;font:500 10.5px var(--mono);color:var(--rec)}
.s-share .r-bar{flex:1;margin:0}
.how{padding:12px 14px 16px;border-top:1px solid var(--line);font:400 11px/1.6 var(--sans);color:var(--muted)}
.how summary{cursor:pointer;color:var(--text);font-weight:500;font-size:12px}
.how ol{margin:8px 0 6px;padding-left:18px}

/* ---------- layers panel ---------- */
#layers{position:fixed;left:24px;bottom:24px;width:264px;z-index:9999;font-family:var(--sans);color:var(--text)}
#layers-head{display:flex;align-items:center;justify-content:space-between;width:100%;padding:11px 14px;background:none;border:0;cursor:pointer;font:600 11px var(--sans);letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
#layers-head span:last-child{font:500 13px var(--mono);letter-spacing:0}
#layers-body{padding:0 12px 12px}
#layers.collapsed #layers-body{display:none}
#layers .seg{margin-bottom:8px}
#layers .seg button{flex:1;padding:6px 4px}
.lay{display:flex;align-items:center;gap:10px;width:100%;padding:7px 4px;background:none;border:0;border-radius:7px;cursor:pointer;font:400 12px var(--sans);color:rgba(214,220,238,.88);text-align:left;transition:opacity .15s,background .12s}
.lay:hover{background:rgba(255,255,255,.05)}
.lay[aria-pressed=false]{opacity:.42}
.lay em{margin-left:auto;font:400 10.5px var(--mono);font-style:normal;color:var(--faint)}
.sw{width:14px;height:14px;flex:none;display:inline-block}
.sw.ring{border-radius:50%;border:2px solid var(--tract);background:rgba(179,136,255,.25)}
.sw.gap{border-radius:50%;border:2px dashed var(--hi);background:none}
.sw.risk{border-radius:50%;background:conic-gradient(var(--hi),var(--mid),var(--lo),var(--hi))}
.sw.dia{width:9px;height:9px;margin:2.5px;transform:rotate(45deg)}
.sw.star{font-size:16px;line-height:14px;color:var(--rec);text-align:center}
.sw.dot{width:9px;height:9px;margin:2.5px;border-radius:50%;background:#000;border:1px solid #9aa0b8}
.sw.line{height:4px;margin:5px 0;border-radius:2px;background:linear-gradient(90deg,#5fe39b,#6ab0ff,#ff9d6b)}
.sw.stop{width:7px;height:7px;margin:3.5px;border-radius:50%;background:#e4e8f3}
.key{display:flex;justify-content:space-between;margin:8px 4px 0;padding-top:10px;border-top:1px solid var(--line);font:400 10px var(--sans);color:var(--muted)}
.key span{display:flex;align-items:center;gap:5px}
.key i{width:8px;height:8px;border-radius:50%}

/* ---------- markers ---------- */
.tract-badge{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:rgba(179,136,255,.24);border:2px solid var(--tract);color:#fff;font:500 10px var(--mono);box-shadow:0 0 12px rgba(179,136,255,.5)}
.pantry-diamond{transform:rotate(45deg);border:1.5px solid rgba(255,255,255,.85);box-shadow:0 0 6px rgba(0,0,0,.6)}
.rec-star{position:relative;width:32px;height:32px;display:flex;align-items:center;justify-content:center;font-size:32px;line-height:1;color:var(--rec);text-shadow:0 0 12px rgba(124,255,107,.75),0 0 2px #000}
.rec-star span{position:absolute;font:600 10px var(--mono);color:#04210a;text-shadow:none;margin-top:2px}

/* ---------- leaflet chrome ---------- */
.leaflet-bar{border:1px solid var(--line)!important;border-radius:10px!important;overflow:hidden;box-shadow:0 6px 20px rgba(0,0,0,.45)!important}
.leaflet-bar a{background:var(--solid)!important;color:var(--text)!important;border-bottom:1px solid var(--line)!important;width:32px!important;height:32px!important;line-height:32px!important}
.leaflet-bar a:last-child{border-bottom:0!important}
.leaflet-bar a:hover{background:rgba(255,255,255,.1)!important}
.leaflet-control-scale-line{background:rgba(9,12,22,.7)!important;color:var(--muted)!important;border-color:var(--faint)!important;font:400 10px var(--mono)!important}
.leaflet-tooltip{background:var(--solid)!important;border:1px solid var(--line-2)!important;border-radius:7px!important;color:var(--text)!important;font-family:var(--sans)!important;box-shadow:0 6px 18px rgba(0,0,0,.55)!important;padding:5px 10px!important}
.leaflet-tooltip::before{display:none!important}
.leaflet-popup-content-wrapper{background:var(--solid)!important;border:1px solid var(--line-2)!important;border-radius:14px!important;box-shadow:0 20px 60px rgba(0,0,0,.8)!important;color:var(--text)!important;padding:0!important}
.leaflet-popup-content{margin:0!important;width:auto!important}
.leaflet-popup-tip{background:var(--solid)!important;border:1px solid var(--line-2)}
.leaflet-popup-close-button{color:var(--muted)!important;font-size:20px!important;top:10px!important;right:12px!important}
.leaflet-popup-close-button:hover{color:#fff!important}
.leaflet-popup{animation:pop .16s ease-out}
@keyframes pop{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}

/* ---------- popups ---------- */
.popup-wrap{font-family:var(--sans);color:var(--text);padding:18px 18px 16px;min-width:290px;max-width:330px}
.popup-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;padding-right:20px}
.popup-badge,.mini-tag{display:inline-block;font:600 10px var(--sans);letter-spacing:.09em;text-transform:uppercase;padding:3px 10px;border-radius:20px;border:1px solid}
.popup-rank{font:400 11px var(--mono);color:var(--muted)}
.popup-tract{font:400 10.5px var(--mono);color:var(--muted);margin-bottom:14px}
.popup-score-row{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px}
.popup-score-label{font-size:11.5px;color:var(--muted)}
.popup-score-val{font:500 24px/1 var(--mono)}
.popup-bar-track{height:4px;background:rgba(255,255,255,.08);border-radius:3px;overflow:hidden;margin-bottom:16px}
.popup-bar-fill{height:100%;border-radius:3px}
.popup-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:14px}
.popup-stat{background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:9px;padding:9px 11px}
.popup-stat-label{font:400 9.5px var(--sans);letter-spacing:.07em;text-transform:uppercase;color:var(--muted);margin-bottom:5px}
.popup-stat-val{font:500 15px var(--mono)}
.popup-stat-sub{font:400 10px var(--sans);color:var(--muted);margin-top:3px}
.popup-health{border-top:1px solid var(--line);padding-top:12px}
.popup-health-head{font:600 9.5px var(--sans);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:8px}
.popup-health-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
.popup-health-item{background:rgba(255,255,255,.035);border-radius:7px;padding:7px 8px;text-align:center}
.popup-health-lbl{font:400 9px var(--sans);letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin-bottom:3px}
.popup-health-val{font:500 12px var(--mono)}
.mini-popup{font-family:var(--sans);color:var(--text);padding:16px 18px;min-width:220px;max-width:290px}
.mini-tag{margin-bottom:9px;font-size:9px}
.mini-name{font:600 14px/1.3 var(--sans);margin-bottom:5px;padding-right:14px}
.mini-addr{font:400 11.5px/1.55 var(--sans);color:rgba(190,198,222,.78)}
.mini-addr b{color:var(--text);font-weight:600}

/* ---------- small screens ---------- */
@media (max-width:820px){
  #map-title{top:14px;left:16px}
  #map-title h1{font-size:19px}
  #map-title p{display:none}
  #panel{top:auto;left:10px;right:10px;bottom:10px;width:auto;max-height:44vh}
  #layers{left:10px;bottom:auto;top:52px;width:236px}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""
for k, v in {"__HI__": NEED_HI, "__MID__": NEED_MID, "__LO__": NEED_LO, "__UNK__": NEED_UNK,
             "__PANTRY__": PANTRY_COLOR, "__HP__": HP_COLOR, "__REC__": REC_COLOR, "__TRACT__": TRACT_COLOR}.items():
    CSS = CSS.replace(k, v)
m.get_root().header.add_child(folium.Element(CSS))

# ----------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------
def nan_safe(v):
    return v if (v is not None and not (isinstance(v, float) and math.isnan(v))) else None

def risk_info(score):
    if nan_safe(score) is None:
        return (NEED_UNK, "No data", "unknown")
    if score >= 0.66: return (NEED_HI, "High risk", "high")
    if score >= 0.33: return (NEED_MID, "Moderate", "medium")
    return (NEED_LO, "Low risk", "low")

def pct(v):  return f"{v:.1f}%" if nan_safe(v) is not None else "&mdash;"
def usd(v):  return f"${int(v):,}" if nan_safe(v) is not None else "&mdash;"
def esc(s):  return htmllib.escape(str(s))
def txt(v, default=""):
    v = nan_safe(v)
    return default if v is None else str(v)

def brighten(hex_color, amt=0.35):
    """Lift dark route colors so they read on the dark basemap."""
    try:
        h = hex_color.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        r, g, b = (int(c + (255 - c) * amt) for c in (r, g, b))
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return "#8d95b5"

# ----------------------------------------------------------------
# POPUPS
# ----------------------------------------------------------------
def tag_html(text, color):
    return f"<span class='mini-tag' style='color:{color};background:{color}18;border-color:{color}55;'>{text}</span>"

def build_popup(r):
    s = nan_safe(r["composite_score"])
    rank = int(r["rank"]) if not pd.isna(r["rank"]) else None
    color, badge, _lvl = risk_info(s)
    sv = f"{s:.3f}" if s is not None else "&mdash;"
    bw = int((s or 0) * 100)
    nm = nan_safe(r.get("near_mi"))
    if nm is not None:
        near_html = f"{nm:.2f} mi"
        near_sub = f"<div class='popup-stat-sub'>{esc(display_name({'name': str(r.get('near_name'))}))}</div>"
        cnt = nan_safe(r.get("pantries_1mi"))
        cnt_txt = f"{int(cnt)}" if cnt is not None else "&mdash;"
    else:
        near_html, near_sub, cnt_txt = "&mdash;", "", "&mdash;"
    rank_txt = f"Rank {rank} of {len(work_sorted)}" if rank else ""

    gap_cls = txt(r.get("gap_class"))
    gap_html = ""
    if gap_cls:
        gcol = NEED_HI if gap_cls == "Priority gap" else NEED_MID if gap_cls == "High need, reachable only by bus" else "#e4e8f3"
        gap_html = (f"<div class='popup-stat' style='grid-column:span 2;'><div class='popup-stat-label'>Access status</div>"
                    f"<div class='popup-stat-val' style='color:{gcol};font-size:13px;'>{esc(gap_cls)}</div></div>")

    bus_html = ""
    if transit is not None:
        nr = nan_safe(r.get("n_routes"))
        nr_i = int(nr) if nr is not None else 0
        routes_txt = txt(r.get("routes_txt"))
        bm = nan_safe(r.get("bus_min"))
        if bm is not None:
            trip_val = f"{int(round(bm))} min"
            trip_sub = f"Route {esc(txt(r.get('bus_route')))} to {esc(display_name({'name': txt(r.get('bus_pantry'))}))}"
        else:
            trip_val, trip_sub = "&mdash;", "No connecting route"
        acc = nan_safe(r.get("access_mi"))
        acc_mode = txt(r.get("access_mode"))
        acc_stat = ""
        if acc is not None:
            how = "by bus" if acc_mode == "bus" else "on foot"
            acc_stat = (f"<div class='popup-stat' style='grid-column:span 2;'><div class='popup-stat-label'>Access gap used for new sites</div>"
                        f"<div class='popup-stat-val' style='color:{REC_COLOR};'>{acc:.2f} mi</div>"
                        f"<div class='popup-stat-sub'>Shorter of walking or the bus trip, {how}</div></div>")
        bus_html = (f"<div class='popup-stat'><div class='popup-stat-label'>Bus routes &le; &frac12; mi</div>"
                    f"<div class='popup-stat-val'>{nr_i}</div><div class='popup-stat-sub'>{esc(routes_txt) if routes_txt else 'None in walking range'}</div></div>"
                    f"<div class='popup-stat'><div class='popup-stat-label'>Fastest bus trip</div>"
                    f"<div class='popup-stat-val'>{trip_val}</div><div class='popup-stat-sub'>{trip_sub}</div></div>"
                    f"{acc_stat}")

    return f"""<div class="popup-wrap">
  <div class="popup-top">
    <span class="popup-badge" style="color:{color};background:{color}18;border-color:{color}55;">{badge}</span>
    <span class="popup-rank">{rank_txt}</span>
  </div>
  <div class="popup-tract">Census tract {r['Tract_FIPS']}</div>
  <div class="popup-score-row"><span class="popup-score-label">Composite score</span><span class="popup-score-val" style="color:{color};">{sv}</span></div>
  <div class="popup-bar-track"><div class="popup-bar-fill" style="width:{bw}%;background:linear-gradient(90deg,{color}77,{color});"></div></div>
  <div class="popup-grid">
    <div class="popup-stat"><div class="popup-stat-label">Poverty rate</div><div class="popup-stat-val">{pct(r['poverty'])}</div></div>
    <div class="popup-stat"><div class="popup-stat-label">SNAP share</div><div class="popup-stat-val">{pct(r['snap'])}</div></div>
    <div class="popup-stat"><div class="popup-stat-label">Store &lt; 1 mi</div><div class="popup-stat-val">{pct(r['lap1_pct'])}</div></div>
    <div class="popup-stat"><div class="popup-stat-label">Store &lt; 10 mi</div><div class="popup-stat-val">{pct(r['lap10_pct'])}</div></div>
    <div class="popup-stat" style="grid-column:span 2;"><div class="popup-stat-label">Median income</div><div class="popup-stat-val">{usd(r['income'])}</div></div>
    {gap_html}
    <div class="popup-stat"><div class="popup-stat-label">Nearest pantry</div><div class="popup-stat-val" style="color:{PANTRY_COLOR};">{near_html}</div>{near_sub}</div>
    <div class="popup-stat"><div class="popup-stat-label">Pantries &lt; 1 mi</div><div class="popup-stat-val" style="color:{PANTRY_COLOR};">{cnt_txt}</div></div>
    {bus_html}
  </div>
  <div class="popup-health">
    <div class="popup-health-head">Health indicators</div>
    <div class="popup-health-grid">
      <div class="popup-health-item"><div class="popup-health-lbl">Obesity</div><div class="popup-health-val">{pct(r['obesity'])}</div></div>
      <div class="popup-health-item"><div class="popup-health-lbl">Diabetes</div><div class="popup-health-val">{pct(r['diabetes'])}</div></div>
      <div class="popup-health-item"><div class="popup-health-lbl">Inactive</div><div class="popup-health-val">{pct(r['inactive'])}</div></div>
    </div>
  </div>
</div>"""

def pantry_popup(p):
    tag = tag_html("Regional food bank partner", HP_COLOR) if p["hp"] else tag_html("Food pantry", PANTRY_COLOR)
    bus_line = ""
    if transit is not None:
        routes = p.get("routes") or []
        bus_line = (f"<br><span style='color:#8d95b5;'>Bus within &frac12; mi:</span> <b>{esc(', '.join(routes))}</b>" if routes
                    else "<br><span style='color:#8d95b5;'>No bus stop within &frac12; mi</span>")
    return (f"<div class='mini-popup'>{tag}<div class='mini-name'>{esc(display_name(p))}</div>"
            f"<div class='mini-addr'>{esc(p['address'])}<br>{esc(p['city'])}, {esc(p['state'])} {esc(p['zip'])}{bus_line}</div></div>")

def excl_popup(e):
    return (f"<div class='mini-popup'>{tag_html('Not analysed', '#9aa0b8')}"
            f"<div class='mini-name'>{esc(e['label'])}</div><div class='mini-addr'>{esc(e['reason'])}</div></div>")

def rec_popup(rc):
    pop = f"{int(rc['pop']):,}" if rc["pop"] else "n/a"
    if rc["snapped"]:
        bus = (f"<br>Bus stop: <b>{esc(rc['stop_name'])}</b><br>Routes: {esc(', '.join(rc['stop_routes']))} "
               f"({rc['stop_trips']} trips on a weekday)")
        note = "Anchored to a bus stop. Look for a host site within a short walk of it."
    elif transit is not None:
        bus = f"<br><span style='color:{NEED_MID};'>No bus stop within {SNAP_MI:g} mi of the need center</span>"
        note = "An area to search in, not a specific address. Not reachable by bus today."
    else:
        bus = ""
        note = "An area to search in, not a specific address."
    stab = rc.get("stability")
    stab_line = f"<br>Held up in <b>{stab * 100:.0f}%</b> of re-runs with varied settings" if stab is not None else ""
    return (f"<div class='mini-popup'>{tag_html('Recommended site ' + str(rc['order']), REC_COLOR)}"
            f"<div class='mini-name'>Near tract {esc(rc['tract'])}</div>"
            f"<div class='mini-addr'><b>{rc['share']*100:.0f}%</b> of the area's unmet need<br>"
            f"{len(rc['members'])} tracts in cluster, about {pop} residents<br>"
            f"Avg need score {rc['score']:.3f}<br>"
            f"Closest existing pantry: {rc['gap_mi']:.2f} mi{bus}{stab_line}<br>"
            f"<span style='color:#8d95b5;'>{note}</span></div></div>")

# ----------------------------------------------------------------
# LAYERS
# ----------------------------------------------------------------
route_layer  = folium.FeatureGroup(name="routes", show=True)
stops_layer  = folium.FeatureGroup(name="stops", show=False)
risk_layer   = folium.FeatureGroup(name="risk", show=False)
tract_layer  = folium.FeatureGroup(name="tracts", show=True)
gap_layer    = folium.FeatureGroup(name="gaps", show=True)
hp_layer     = folium.FeatureGroup(name="hp", show=True)
pantry_layer = folium.FeatureGroup(name="pantries", show=True)
rec_layer    = folium.FeatureGroup(name="recs", show=True)
excl_layer   = folium.FeatureGroup(name="excluded", show=False)

if transit is not None:
    for ln in transit.lines:
        rt = transit.routes[ln["route"]]
        c = brighten(rt["color"])
        tip = (f"<b style='color:{c};'>{esc(rt['mode'])} {esc(rt['short'])}</b> {esc(rt['long'])}"
               f"<br><span style='color:#8d95b5;font-size:11px;'>{esc(rt['freq'])} &middot; {rt['trips']} trips on a weekday</span>")
        folium.PolyLine(ln["points"], color=c, weight=3, opacity=0.78, tooltip=folium.Tooltip(tip, sticky=True)).add_to(route_layer)
    for i, srow in transit.stops.iterrows():
        rl = ", ".join(transit.route_labels(transit.stop_routes[i]))
        folium.CircleMarker(
            location=[float(srow["lat"]), float(srow["lon"])], radius=2.5, color="#e4e8f3", weight=1,
            fill=True, fill_color="#e4e8f3", fill_opacity=0.85,
            tooltip=folium.Tooltip(f"<b>{esc(srow['stop_name'])}</b><br><span style='color:#8d95b5;font-size:11px;'>Routes {esc(rl)} &middot; {int(srow['trips'])} trips</span>", sticky=True),
        ).add_to(stops_layer)

for _, r in work_sorted.iterrows():
    lat, lon = r["lat"], r["lon"]
    if pd.isna(lat) or pd.isna(lon):
        continue
    s = nan_safe(r["composite_score"])
    rank = int(r["rank"]) if not pd.isna(r["rank"]) else None
    color, badge, _lvl = risk_info(s)
    base = s if s is not None else 0.1
    sv = f"{s:.3f}" if s is not None else "&mdash;"
    folium.CircleMarker(
        location=[float(lat), float(lon)], radius=5 + int(base * 14), color=color, weight=1.5,
        fill=True, fill_color=color, fill_opacity=0.45 + base * 0.4,
        popup=folium.Popup(build_popup(r), max_width=350),
        tooltip=folium.Tooltip(f"<b style='color:{color};'>{badge}</b> <span style='color:#8d95b5;font-family:JetBrains Mono,monospace;font-size:11px;'>#{rank or '?'} · {sv}</span>", sticky=True),
    ).add_to(risk_layer)

for _, r in work_sorted.iterrows():
    lat, lon = r["lat"], r["lon"]
    if pd.isna(lat) or pd.isna(lon):
        continue
    rank = int(r["rank"]) if not pd.isna(r["rank"]) else None
    label = str(rank) if rank else "?"
    s = nan_safe(r["composite_score"])
    sv = f"{s:.3f}" if s is not None else "&mdash;"
    folium.Marker(
        location=[float(lat), float(lon)],
        icon=folium.DivIcon(html=f'<div class="tract-badge">{label}</div>', icon_size=(24, 24), icon_anchor=(12, 12)),
        z_index_offset=1000,
        popup=folium.Popup(build_popup(r), max_width=350),
        tooltip=folium.Tooltip(f"<b style='color:{TRACT_COLOR};'>Rank {label}</b> <span style='color:#8d95b5;font-family:JetBrains Mono,monospace;font-size:11px;'>{sv} · {r['Tract_FIPS']}</span>", sticky=True),
    ).add_to(tract_layer)

n_gap = 0
for _, r in scored[scored["gap_class"] == "Priority gap"].iterrows():
    n_gap += 1
    acc = nan_safe(r.get("access_mi"))
    acc_txt = f"~{acc:.1f} mi to a pantry (walk or bus)" if acc is not None else "No pantry access computed"
    folium.CircleMarker(
        location=[float(r["lat"]), float(r["lon"])], radius=18, color=NEED_HI, weight=2, dash_array="3,4", fill=False,
        tooltip=folium.Tooltip(f"<b style='color:{NEED_HI};'>Priority gap</b> tract {r['Tract_FIPS']}"
                               f"<br><span style='color:#8d95b5;font-size:11px;'>{acc_txt}</span>", sticky=True),
    ).add_to(gap_layer)

for p in pantries:
    c = HP_COLOR if p["hp"] else PANTRY_COLOR
    size = 12 if p["hp"] else 8
    folium.Marker(
        location=[p["lat"], p["lon"]],
        icon=folium.DivIcon(html=f'<div class="pantry-diamond" style="background:{c};width:{size}px;height:{size}px;"></div>',
                            icon_size=(size, size), icon_anchor=(size // 2, size // 2)),
        popup=folium.Popup(pantry_popup(p), max_width=310),
        tooltip=folium.Tooltip(f"<b style='color:{c};'>{esc(display_name(p))}</b>", sticky=True),
    ).add_to(hp_layer if p["hp"] else pantry_layer)

for e in excl_plottable:
    folium.CircleMarker(
        location=[float(e["lat"]), float(e["lon"])], radius=4, color="#9aa0b8", weight=1,
        fill=True, fill_color="#000000", fill_opacity=1,
        popup=folium.Popup(excl_popup(e), max_width=290),
        tooltip=folium.Tooltip(f"<b style='color:#9aa0b8;'>Not analysed</b> {esc(e['label'])}", sticky=True),
    ).add_to(excl_layer)

for rc in recs:
    folium.Circle(location=[rc["lat"], rc["lon"]], radius=1609, color=REC_COLOR, weight=1.2,
                  dash_array="5,6", fill=True, fill_color=REC_COLOR, fill_opacity=0.06).add_to(rec_layer)
    folium.Marker(
        location=[rc["lat"], rc["lon"]],
        icon=folium.DivIcon(html=f'<div class="rec-star">&#9733;<span>{rc["order"]}</span></div>', icon_size=(32, 32), icon_anchor=(16, 16)),
        z_index_offset=2000,
        popup=folium.Popup(rec_popup(rc), max_width=310),
        tooltip=folium.Tooltip(f"<b style='color:{REC_COLOR};'>Recommended {rc['order']}</b> <span style='color:#8d95b5;'>{rc['share']*100:.0f}% of unmet need</span>", sticky=True),
    ).add_to(rec_layer)

layer_order = [risk_layer, tract_layer, excl_layer, gap_layer, rec_layer, pantry_layer, hp_layer]
if transit is not None:
    layer_order = [route_layer, stops_layer] + layer_order   # routes first so they sit under everything else
for layer in layer_order:
    layer.add_to(m)

# ----------------------------------------------------------------
# PANELS (HTML shells; lists are rendered by JS)
# ----------------------------------------------------------------
valid_scores = [s for s in (nan_safe(v) for v in work_sorted["composite_score"]) if s is not None]
n_total = len(work_sorted)
n_high = sum(1 for s in valid_scores if s >= 0.66)
n_med = sum(1 for s in valid_scores if 0.33 <= s < 0.66)
n_low = sum(1 for s in valid_scores if s < 0.33)
n_hp = sum(1 for p in pantries if p["hp"])
n_pan = len(pantries) - n_hp

tract_data = []
for _, r in work_sorted.iterrows():
    s = nan_safe(r["composite_score"])
    has_xy = not (pd.isna(r["lat"]) or pd.isna(r["lon"]))
    color, badge, _lvl = risk_info(s)
    nr = nan_safe(r.get("n_routes"))
    tract_data.append({
        "id": r["Tract_FIPS"], "rank": int(r["rank"]) if not pd.isna(r["rank"]) else None,
        "score": s, "color": color, "level": badge,
        "pov": nan_safe(r["poverty"]), "near": nan_safe(r.get("near_mi")),
        "nr": int(nr) if nr is not None else None,
        "gap": txt(r.get("gap_class")),
        "lat": float(r["lat"]) if has_xy else None, "lon": float(r["lon"]) if has_xy else None,
        "popup": build_popup(r) if has_xy else "",
    })

rec_data = [{
    "order": rc["order"], "tract": rc["tract"], "lat": rc["lat"], "lon": rc["lon"],
    "share": rc["share"], "n": len(rc["members"]), "pop": rc["pop"], "gap": rc["gap_mi"],
    "snapped": rc["snapped"], "stop": rc["stop_name"], "routes": ", ".join(rc["stop_routes"]),
    "transit": transit is not None, "stab": rc.get("stability"),
    "popup": rec_popup(rc),
} for rc in recs]

layer_defs = []
if transit is not None:
    layer_defs += [
        {"label": "Bus routes", "var": route_layer.get_name(), "sw": "line", "count": len(transit.routes)},
        {"label": "Bus stops", "var": stops_layer.get_name(), "sw": "stop", "count": len(transit.stops)},
    ]
layer_defs += [
    {"label": "Ranked tracts", "var": tract_layer.get_name(), "sw": "ring", "count": n_total},
    {"label": "Tracts by risk level", "var": risk_layer.get_name(), "sw": "risk", "count": ""},
    {"label": "Priority gaps", "var": gap_layer.get_name(), "sw": "gap", "count": n_gap},
    {"label": "Food bank partners", "var": hp_layer.get_name(), "sw": "dia", "color": HP_COLOR, "count": n_hp},
    {"label": "Food pantries", "var": pantry_layer.get_name(), "sw": "dia", "color": PANTRY_COLOR, "count": n_pan},
    {"label": "Recommended sites", "var": rec_layer.get_name(), "sw": "star", "count": len(recs)},
    {"label": "Not analysed", "var": excl_layer.get_name(), "sw": "dot", "count": len(excl_plottable)},
]

DATA = {
    "mapVar": m.get_name(),
    "tracts": tract_data, "recs": rec_data, "metrics": rec_metrics,
    "base": {"dark": dark_tl.get_name(), "street": street_tl.get_name(), "sat": sat_tl.get_name(), "labels": label_tl.get_name()},
    "layers": layer_defs,
    "transit": transit is not None,
    "fa": fa_ctx,
    "verify": verify,
}

HTML = """
<div id="map-title">
  <h1>OKC Food Insecurity</h1>
  <p>Composite need index &middot; tracts, pantries &amp; bus routes</p>
</div>

<aside id="panel" class="glass" aria-label="Tract rankings and recommendations">
  <div id="panel-head">
    <div class="seg" id="tabs" role="tablist">
      <button role="tab" aria-selected="true" data-tab="rank">Tracts</button>
      <button role="tab" aria-selected="false" data-tab="sites">New sites</button>
    </div>
    <button class="icon-btn" id="collapse" aria-label="Collapse panel" title="Collapse">&minus;</button>
  </div>
  <div id="pills">
    <div class="pill"><b style="color:#e4e8f3">__NT__</b><span>Total</span></div>
    <div class="pill"><b style="color:var(--hi)">__NH__</b><span>High</span></div>
    <div class="pill"><b style="color:var(--mid)">__NM__</b><span>Med</span></div>
    <div class="pill"><b style="color:var(--lo)">__NL__</b><span>Low</span></div>
  </div>
  <section class="pane" id="pane-rank" role="tabpanel">
    <div class="search"><input id="q" type="search" placeholder="Filter by tract number" aria-label="Filter by tract number"></div>
    <div id="rank-list"></div>
  </section>
  <section class="pane" id="pane-sites" role="tabpanel" hidden>
    <div id="sum"></div>
    <div id="fa-ctx"></div>
    <div id="verify-box"></div>
    <div id="site-list"></div>
    <details class="how">
      <summary>How these were chosen</summary>
      <ol>
        <li>Each tract gets an access gap: the shorter of walking to the nearest pantry or a bus trip (walk, wait, ride, walk) to any pantry near a connecting route.</li>
        <li>Each tract is weighted by need score^__EXP__ &times; population &times; that access gap.</li>
        <li>Weighted K-means clusters the tracts into __NR__ groups, pulling each center toward the heaviest weights.</li>
        <li>Each center moves to a well-served bus stop within __SNAP__ mi, so the site is reachable by transit.</li>
        <li>Sites are ranked by their share of total unmet need, then re-run with varied settings to see which areas hold up.</li>
      </ol>
      Sites are areas to search, not addresses. Bus times are estimates from the schedule, with no transfers.
    </details>
  </section>
  <div id="panel-foot">Worst to best &middot; select a row to fly there</div>
</aside>

<div id="layers" class="glass">
  <button id="layers-head" aria-expanded="true"><span>Layers</span><span id="layers-chev">&minus;</span></button>
  <div id="layers-body">
    <div class="seg" id="base-seg">
      <button aria-pressed="true" data-base="dark">Dark</button>
      <button aria-pressed="false" data-base="street">Street</button>
      <button aria-pressed="false" data-base="sat">Satellite</button>
    </div>
    <div id="lay-list"></div>
    <div class="key">
      <span><i style="background:var(--hi)"></i>High</span>
      <span><i style="background:var(--mid)"></i>Moderate</span>
      <span><i style="background:var(--lo)"></i>Low</span>
    </div>
  </div>
</div>
"""
for k, v in {"__NT__": n_total, "__NH__": n_high, "__NM__": n_med, "__NL__": n_low, "__NR__": len(recs),
             "__EXP__": NEED_EXP, "__SNAP__": f"{SNAP_MI:g}"}.items():
    HTML = HTML.replace(k, str(v))
m.get_root().html.add_child(folium.Element(HTML))

SCRIPT = """
<script>
(function(){
  var D = __DATA__;
  var $ = function(s){return document.querySelector(s)};
  var fmt = function(n){return Math.round(n).toLocaleString()};
  function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}

  window.addEventListener('load', function(){
    var map = window[D.mapVar];
    if(!map){ return; }
    function layer(v){ return window[v]; }

    L.control.zoom({position:'bottomright'}).addTo(map);
    L.control.scale({position:'bottomright', metric:false, imperial:true}).addTo(map);

    function goTo(item, btn){
      document.querySelectorAll('.r-row.on,.s-row.on').forEach(function(x){ x.classList.remove('on'); });
      if(btn) btn.classList.add('on');
      if(item.lat==null) return;
      var open = function(){ L.popup({maxWidth:350}).setLatLng([item.lat,item.lon]).setContent(item.popup).openOn(map); };
      if(map.getCenter().distanceTo([item.lat,item.lon]) < 40){ open(); return; }
      map.once('moveend', open);
      map.flyTo([item.lat,item.lon], Math.max(map.getZoom(), 13), {duration:.75});
    }

    /* panel tabs + collapse */
    var tabs = document.querySelectorAll('#tabs button');
    tabs.forEach(function(b){
      b.addEventListener('click', function(){
        tabs.forEach(function(x){ x.setAttribute('aria-selected', x===b); });
        $('#pane-rank').hidden = b.dataset.tab !== 'rank';
        $('#pane-sites').hidden = b.dataset.tab !== 'sites';
        $('#panel').classList.remove('collapsed'); $('#collapse').innerHTML = '&minus;';
      });
    });
    $('#collapse').addEventListener('click', function(){
      var c = $('#panel').classList.toggle('collapsed');
      this.innerHTML = c ? '+' : '&minus;';
    });

    /* tract list */
    var list = $('#rank-list');
    function renderTracts(filter){
      list.innerHTML = '';
      D.tracts.forEach(function(t){
        if(filter && t.id.indexOf(filter) < 0) return;
        var b = document.createElement('button');
        b.className = 'r-row';
        if(t.lat==null) b.disabled = true;
        var meta = [];
        if(t.pov!=null) meta.push('Poverty ' + t.pov.toFixed(0) + '%');
        if(t.near!=null) meta.push(t.near.toFixed(1) + ' mi to pantry');
        if(D.transit && t.nr!=null) meta.push(t.nr + (t.nr===1 ? ' bus route' : ' bus routes'));
        if(t.gap==='Priority gap') meta.push('PRIORITY GAP');
        b.innerHTML = '<span class="r-num">' + (t.rank||'–') + '</span>' +
          '<span><div class="r-tract">' + esc(t.id) + '</div><div class="r-meta">' + esc(meta.join(' · ') || t.level) + '</div>' +
          '<div class="r-bar"><i style="width:' + Math.round((t.score||0)*100) + '%;background:' + t.color + '"></i></div></span>' +
          '<span class="r-score" style="color:' + t.color + '">' + (t.score!=null ? t.score.toFixed(3) : '–') + '</span>';
        b.addEventListener('click', function(){ goTo(t, b); });
        list.appendChild(b);
      });
      if(!list.children.length) list.innerHTML = '<div class="empty">No tract matches that number.</div>';
    }
    renderTracts('');
    $('#q').addEventListener('input', function(e){ renderTracts(e.target.value.replace(/\\D/g,'')); });

    /* new sites */
    if(D.metrics){
      $('#sum').innerHTML = '<div class="sum"><div class="sum-l">Average trip to a pantry' + (D.transit ? ' (walk or bus)' : '') + ', weighted by need and population</div>' +
        '<div class="sum-n">' + D.metrics.before_mi.toFixed(2) + ' → ' + D.metrics.after_mi.toFixed(2) + '<small>miles</small></div></div>';
    }
    if(D.fa){
      var fp = [];
      if(D.fa.rate!=null) fp.push(D.fa.rate.toFixed(1) + '% food insecure');
      if(D.fa.people!=null) fp.push('~' + fmt(D.fa.people) + ' people');
      if(D.fa.meal!=null) fp.push('$' + D.fa.meal.toFixed(2) + ' per meal');
      $('#fa-ctx').innerHTML = '<div class="how" style="border-top:0;padding:0 14px 10px"><b style="color:var(--text)">' +
        esc(D.fa.county) + ' · Feeding America ' + esc(D.fa.year || '') + '</b><br>' + esc(fp.join(' · ')) +
        '<br><span style="color:var(--faint)">County-level context, not part of the tract scores</span></div>';
    }
    if(D.verify && D.verify.length){
      var vc = {'PASS':'var(--lo)','FLAG':'var(--hi)','LIMITED':'var(--mid)','INFO':'var(--muted)','NOT TESTED':'var(--faint)'};
      var vh = '<details class="how" style="border-top:0"><summary>Verification checks</summary><div style="margin-top:8px">';
      D.verify.forEach(function(v){
        vh += '<div style="margin-bottom:7px"><b style="color:' + (vc[v.status]||'var(--text)') + '">' + esc(v.status) +
              '</b> · <span style="color:var(--text)">' + esc(v.name) + '</span><br>' + esc(v.detail) + '</div>';
      });
      vh += '<div style="color:var(--faint)">Consistency checks against county figures, not validation.</div></div></details>';
      $('#verify-box').innerHTML = vh;
    }
    var sl = $('#site-list');
    if(!D.recs.length) sl.innerHTML = '<div class="empty">No sites could be suggested. Check that tracts have coordinates and pantries loaded.</div>';
    var maxShare = Math.max.apply(null, D.recs.map(function(r){return r.share})) || 1;
    D.recs.forEach(function(r){
      var c = document.createElement('button');
      c.className = 's-row';
      var bus = '';
      if(r.transit){
        bus = r.snapped
          ? '<div class="s-bus">Bus stop: ' + esc(r.stop) + ' · routes ' + esc(r.routes) + '</div>'
          : '<div class="s-bus none">No bus stop within ' + __SNAPMI__ + ' mi</div>';
      }
      var stab = (r.stab!=null) ? ' · held up in ' + Math.round(r.stab*100) + '% of re-runs' : '';
      c.innerHTML = '<span class="s-star">' + r.order + '</span><span>' +
        '<div class="s-title">Near tract <code>' + esc(r.tract) + '</code></div>' +
        '<div class="s-meta">' + r.n + ' tracts · ~' + fmt(r.pop) + ' residents · closest pantry today ' + r.gap.toFixed(1) + ' mi' + stab + '</div>' + bus +
        '<div class="s-share"><div class="r-bar"><i style="width:' + Math.round(r.share/maxShare*100) + '%;background:var(--rec)"></i></div>' +
        Math.round(r.share*100) + '%</div></span>';
      c.addEventListener('click', function(){ goTo(r, c); });
      sl.appendChild(c);
    });

    /* layers panel */
    var lp = $('#layers');
    function setCollapsed(c){ lp.classList.toggle('collapsed', c); $('#layers-chev').innerHTML = c ? '+' : '&minus;'; $('#layers-head').setAttribute('aria-expanded', !c); }
    $('#layers-head').addEventListener('click', function(){ setCollapsed(!lp.classList.contains('collapsed')); });
    if(window.innerWidth < 820) setCollapsed(true);

    var ll = $('#lay-list');
    D.layers.forEach(function(l){
      var b = document.createElement('button');
      b.className = 'lay';
      var sw = l.sw==='dia' ? '<i class="sw dia" style="background:' + l.color + '"></i>'
             : l.sw==='star' ? '<i class="sw star">&#9733;</i>' : '<i class="sw ' + l.sw + '"></i>';
      b.innerHTML = sw + '<span>' + esc(l.label) + '</span><em>' + l.count + '</em>';
      b.setAttribute('aria-pressed', map.hasLayer(layer(l.var)));
      b.addEventListener('click', function(){
        var lyr = layer(l.var), on = map.hasLayer(lyr);
        on ? map.removeLayer(lyr) : map.addLayer(lyr);
        b.setAttribute('aria-pressed', !on);
      });
      ll.appendChild(b);
    });

    var bases = {dark: layer(D.base.dark), street: layer(D.base.street), sat: layer(D.base.sat)};
    var segs = document.querySelectorAll('#base-seg button');
    segs.forEach(function(b){
      b.addEventListener('click', function(){
        var k = b.dataset.base;
        segs.forEach(function(x){ x.setAttribute('aria-pressed', x===b); });
        Object.keys(bases).forEach(function(x){ x===k ? map.addLayer(bases[x]) : map.removeLayer(bases[x]); });
        bases[k].bringToBack();
        var lab = layer(D.base.labels);
        k==='dark' ? map.addLayer(lab) : map.removeLayer(lab);
      });
    });
  });
})();
</script>
"""
payload = json.dumps(DATA, default=lambda o: None).replace("</", "<\\/")
SCRIPT = SCRIPT.replace("__DATA__", payload).replace("__SNAPMI__", f"{SNAP_MI:g}")
m.get_root().html.add_child(folium.Element(SCRIPT))

# ----------------------------------------------------------------
# FIT + SAVE
# ----------------------------------------------------------------
valid_pts = [[float(r["lat"]), float(r["lon"])] for _, r in work_sorted.iterrows()
             if not pd.isna(r["lat"]) and not pd.isna(r["lon"])]
near_pts = [[p["lat"], p["lon"]] for p in pantries
            if any(haversine_mi(p["lat"], p["lon"], t[0], t[1]) <= 4.0 for t in valid_pts)]
fit_pts = valid_pts + near_pts + [[rc["lat"], rc["lon"]] for rc in recs]
if fit_pts:
    m.fit_bounds(fit_pts, padding_top_left=(40, 100), padding_bottom_right=(390, 40), max_zoom=13)

m.save(OUTPUT_HTML)
print(f"\nMap saved to {OUTPUT_HTML}. Open it in your browser to explore.")
print(work_sorted[["Tract_FIPS", "poverty", "snap", "lap1_pct", "near_mi", "access_mi", "n_routes", "pantries_1mi", "composite_score"]].head(10).to_string())
