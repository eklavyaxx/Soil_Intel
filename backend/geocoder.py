"""
backend/geocoder.py  – v2
Converts (lat, lon) or place-name strings to district/state.

Hierarchical search strategy (Issue 1 fix):
  Alias Dict → Exact District HQ → Exact District Name → BallTree Haversine (Issue 3 fix)

Issue 2: Delhi / state-name queries → state-capital lookup + all-district fallback
Issue 3: KDTree → BallTree(metric='haversine')
"""
from __future__ import annotations

import os, csv, math, struct, difflib, logging, traceback
from typing import Optional, Tuple, List, Dict

import numpy as np
# scipy KDTree removed - KDTree uses Euclidean distance, not haversine. BallTree is required.
try:
    from sklearn.neighbors import BallTree
    _HAS_BALLTREE = True
except ImportError:
    _HAS_BALLTREE = False

try:
    from rapidfuzz import fuzz
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

SHP_DIR     = os.path.join(os.path.dirname(__file__), "..", "shapefiles", "91")
CLEANED_DIR = os.path.join(os.path.dirname(__file__), "..", "cleaned_data")

# ─────────────────────────────────────────────────────────────────────────────
# Known aliases  (lower-case key → canonical district name)
# ─────────────────────────────────────────────────────────────────────────────
DISTRICT_ALIASES: Dict[str, str] = {
    # Punjab
    "ropar": "Rupnagar", "rup nagar": "Rupnagar",
    # Mumbai area
    "powai": "Mumbai", "bandra": "Mumbai", "andheri": "Mumbai",
    "borivali": "Mumbai", "kurla": "Mumbai", "dharavi": "Mumbai",
    "colaba": "Mumbai", "dadar": "Mumbai",
    "bombay": "Mumbai",
    # Kolkata
    "calcutta": "Kolkata",
    # Chennai
    "madras": "Chennai",
    # Historical renames
    "trivandrum": "Thiruvananthapuram",
    "poona": "Pune",
    "simla": "Shimla",
    "mussoorie": "Dehradun",
    "ooty": "Nilgiris",
    "gurugram": "Gurgaon", "gurgaon": "Gurgaon",
    "noida": "Gautam Buddha Nagar",
    "faridabad": "Faridabad",
    "ghaziabad": "Ghaziabad",
    # Delhi sub-localities → city
    "delhi": "New Delhi",
    "new delhi": "New Delhi",
    "south delhi": "South",
    "north delhi": "North",
    "east delhi": "East",
    "west delhi": "West",
    "central delhi": "Central",
    "dwarka": "South West",
    "rohini": "North West",
    "shahdara": "Shahdara",
    "connaught place": "Central",
    "karol bagh": "Central",
}

# State-name / capital → representative district + state
STATE_CAPITALS: Dict[str, Tuple[str, str]] = {
    "delhi":              ("New Delhi", "Delhi"),
    "new delhi":          ("New Delhi", "Delhi"),
    "mumbai":             ("Mumbai", "Maharashtra"),
    "kolkata":            ("Kolkata", "West Bengal"),
    "chennai":            ("Chennai", "Tamil Nadu"),
    "bengaluru":          ("Bengaluru Urban", "Karnataka"),
    "bangalore":          ("Bengaluru Urban", "Karnataka"),
    "hyderabad":          ("Hyderabad", "Telangana"),
    "ahmedabad":          ("Ahmedabad", "Gujarat"),
    "pune":               ("Pune", "Maharashtra"),
    "jaipur":             ("Jaipur", "Rajasthan"),
    "lucknow":            ("Lucknow", "Uttar Pradesh"),
    "chandigarh":         ("Chandigarh", "Chandigarh"),
    "bhopal":             ("Bhopal", "Madhya Pradesh"),
    "patna":              ("Patna", "Bihar"),
    "ranchi":             ("Ranchi", "Jharkhand"),
    "raipur":             ("Raipur", "Chhattisgarh"),
    "bhubaneswar":        ("Khordha", "Odisha"),
    "thiruvananthapuram": ("Thiruvananthapuram", "Kerala"),
    "shimla":             ("Shimla", "Himachal Pradesh"),
    "dehradun":           ("Dehradun", "Uttarakhand"),
    "gangtok":            ("East Sikkim", "Sikkim"),
    "shillong":           ("East Khasi Hills", "Meghalaya"),
    "aizawl":             ("Aizawl", "Mizoram"),
    "kohima":             ("Kohima", "Nagaland"),
    "imphal":             ("Imphal West", "Manipur"),
    "agartala":           ("West Tripura", "Tripura"),
    "itanagar":           ("Papum Pare", "Arunachal Pradesh"),
    "dispur":             ("Kamrup Metropolitan", "Assam"),
    "panaji":             ("North Goa", "Goa"),
    "srinagar":           ("Srinagar", "Jammu & Kashmir"),
}

# ─────────────────────────────────────────────────────────────────────────────
# CSV loaders (lazy)
# ─────────────────────────────────────────────────────────────────────────────
_district_lookup: Optional[List[Dict]] = None
_towns_lookup:    Optional[List[Dict]] = None
_balltree:        Optional[object]     = None
_balltree_meta:   Optional[List[Dict]] = None


def _load_csv(path: str) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _get_district_lookup() -> List[Dict]:
    global _district_lookup
    if _district_lookup is None:
        _district_lookup = _load_csv(os.path.join(CLEANED_DIR, "district_lookup.csv"))
    return _district_lookup


def _get_towns() -> List[Dict]:
    global _towns_lookup
    if _towns_lookup is None:
        _towns_lookup = _load_csv(os.path.join(CLEANED_DIR, "towns_lookup.csv"))
    return _towns_lookup


# ─────────────────────────────────────────────────────────────────────────────
# BallTree (haversine) – Issue 3 fix
# ─────────────────────────────────────────────────────────────────────────────
def _get_balltree():
    global _balltree, _balltree_meta
    if _balltree is not None:
        return _balltree, _balltree_meta

    rows   = _get_district_lookup()
    coords = []
    meta   = []
    for r in rows:
        try:
            lat = float(r["hq_lat"])
            lon = float(r["hq_lon"])
            if not (math.isnan(lat) or math.isnan(lon)):
                coords.append([math.radians(lat), math.radians(lon)])
                meta.append(r)
        except (ValueError, KeyError):
            pass

    arr = np.array(coords)
    if not _HAS_BALLTREE:
        raise ImportError(
            "sklearn is required for BallTree haversine nearest-neighbour lookup. "
            "Install it with: pip install scikit-learn"
        )
    _balltree = BallTree(arr, metric="haversine")
    _balltree_meta = meta
    return _balltree, _balltree_meta


def _nearest_haversine(lat: float, lon: float, k: int = 1) -> List[Dict]:
    """Return k nearest districts using haversine BallTree."""
    tree, meta = _get_balltree()
    query = np.array([[math.radians(lat), math.radians(lon)]])
    k     = min(k, len(meta))

    if _HAS_BALLTREE:
        dists, idxs = tree.query(query, k=k, return_distance=True)
        dist_km_arr = dists[0] * 6371.0        # haversine returns radians
    else:
        dists, idxs = tree.query(query, k=k)
        dist_km_arr = dists[0] * 6371.0

    results = []
    for dist_km, idx in zip(dist_km_arr, idxs[0]):
        row  = meta[idx]
        conf = "High" if dist_km < 25 else ("Moderate" if dist_km < 70 else "Low")
        results.append({
            "district":    row["district"],
            "state":       row["state"],
            "confidence":  conf,
            "match_type":  "haversine_balltree",
            "distance_km": round(float(dist_km), 1),
            "lat":         lat,
            "lon":         lon,
        })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# SHP polygon lookup (pure Python)
# ─────────────────────────────────────────────────────────────────────────────
def _read_dbf_index(path: str) -> List[Dict]:
    """Delegates to utils.shapefile_reader.read_dbf (single canonical implementation)."""
    from utils.shapefile_reader import read_dbf
    _, records = read_dbf(path)
    return records

_shp_polygons = None
_shp_loaded   = False


def _load_shp_polygons():
    global _shp_polygons, _shp_loaded
    if _shp_loaded:
        return _shp_polygons

    shp_path = os.path.join(SHP_DIR, "DISTRICT_BOUNDARY.shp")
    dbf_path = os.path.join(SHP_DIR, "DISTRICT_BOUNDARY.dbf")
    dbf_rows = _read_dbf_index(dbf_path)

    from utils.shapefile_reader import read_shp_polygons
    from preprocessing.clean_shapefiles import normalize_state, normalize_district

    raw_polys = read_shp_polygons(shp_path)
    polys = []
    for i, poly in enumerate(raw_polys):
        if i >= len(dbf_rows): break
        row = dbf_rows[i]
        polys.append({
            **poly,
            "state":    normalize_state(row.get("STATE_UT", "")),
            "district": normalize_district(row.get("DISTRICT", "")),
        })
    _shp_polygons = polys
    _shp_loaded   = True
    return polys


def _point_in_polygon(lon: float, lat: float, poly: Dict) -> bool:
    minx, miny, maxx, maxy = poly["bbox"]
    if not (minx <= lon <= maxx and miny <= lat <= maxy):
        return False
    from utils.shapefile_reader import _point_in_ring
    for ring in poly["rings"]:
        if _point_in_ring(lon, lat, ring):
            return True
    return False


def latlon_to_district(lat: float, lon: float) -> Dict:
    """Polygon lookup → haversine BallTree fallback."""
    try:
        polys = _load_shp_polygons()
        for poly in polys:
            if _point_in_polygon(lon, lat, poly):
                return {
                    "district":    poly["district"],
                    "state":       poly["state"],
                    "confidence":  "High",
                    "match_type":  "polygon",
                    "distance_km": 0.0,
                    "lat": lat, "lon": lon,
                }
    except Exception:
        logging.getLogger(__name__).warning(
            "PIP lookup failed for (lat=%.5f, lon=%.5f) — falling back to BallTree.\n%s",
            lat, lon, traceback.format_exc(),
        )
    # Haversine fallback
    results = _nearest_haversine(lat, lon, k=1)
    return results[0] if results else {"error": "Spatial lookup failed"}


# ─────────────────────────────────────────────────────────────────────────────
# Fuzzy score helper
# ─────────────────────────────────────────────────────────────────────────────
def _fuzzy(q: str, c: str) -> float:
    q, c = q.lower(), c.lower()
    if _HAS_RAPIDFUZZ:
        return max(fuzz.ratio(q, c), fuzz.partial_ratio(q, c), fuzz.token_sort_ratio(q, c))
    sm = difflib.SequenceMatcher(None, q, c)
    # Also try partial (slide shorter string over longer)
    ratio = sm.ratio() * 100
    if len(q) <= len(c):
        blocks = sm.get_matching_blocks()
        partial = sum(b.size for b in blocks) / max(len(q), 1) * 100
        ratio   = max(ratio, partial)
    return ratio


# ─────────────────────────────────────────────────────────────────────────────
# Hierarchical place-name search  (Issue 1 + 2 fix)
# ─────────────────────────────────────────────────────────────────────────────
def place_to_district(place: str, top_k: int = 5) -> List[Dict]:
    """
    Hierarchical search:
      1. Alias dict        → exact, score 100
      2. State-capital dict → exact, score 100
      3. Exact district name match (case-insensitive)
      4. Fuzzy match on district names (threshold 60)
      5. Town name fuzzy match → resolve to district HQ
    """
    place = place.strip()
    key   = place.lower()
    candidates: List[Dict] = []

    def hq_coords(district_name: str, state_name: str):
        for r in _get_district_lookup():
            if (r["district"].lower() == district_name.lower() and
                    r["state"].lower() == state_name.lower()):
                try:
                    return float(r["hq_lat"]), float(r["hq_lon"])
                except (ValueError, TypeError):
                    return None, None
        return None, None

    def add(district, state, score, source):
        lat, lon = hq_coords(district, state)
        candidates.append({
            "district":    district,
            "state":       state,
            "lat":         lat,
            "lon":         lon,
            "source":      source,
            "match_score": score,
        })

    # Step 1 – alias dict
    if key in DISTRICT_ALIASES:
        canonical = DISTRICT_ALIASES[key]
        # Find which state has this district
        for r in _get_district_lookup():
            if r["district"].lower() == canonical.lower():
                add(r["district"], r["state"], 100.0, "alias")
                break

    # Step 2 – state-capital dict
    if key in STATE_CAPITALS:
        district, state = STATE_CAPITALS[key]
        add(district, state, 100.0, "state_capital")

    # Step 3 – exact district name
    for r in _get_district_lookup():
        if r["district"].lower() == key:
            add(r["district"], r["state"], 100.0, "exact_district")
        elif r["district_raw"].lower() == key:
            add(r["district"], r["state"], 98.0, "exact_raw")

    # Step 4 – fuzzy district name
    if len(candidates) < top_k:
        for r in _get_district_lookup():
            s1 = _fuzzy(place, r["district"])
            s2 = _fuzzy(place, r["district_raw"])
            sc = max(s1, s2)
            if sc >= 62:
                add(r["district"], r["state"], sc, "fuzzy_district")

    # Step 5 – town fuzzy match (use HQ coords)
    if len(candidates) < top_k:
        for r in _get_towns():
            sc = _fuzzy(place, r.get("town", ""))
            if sc >= 75:
                # Look up HQ coords from district_lookup
                hq_rows = [x for x in _get_district_lookup()
                           if x["district"].upper() == r.get("district","").upper()]
                lat = lon = None
                if hq_rows:
                    try:
                        lat = float(hq_rows[0]["hq_lat"])
                        lon = float(hq_rows[0]["hq_lon"])
                        if math.isnan(lat): lat = lon = None
                    except (ValueError, TypeError):
                        lat = lon = None
                candidates.append({
                    "district":    r["district"],
                    "state":       r["state"],
                    "lat":         lat,
                    "lon":         lon,
                    "source":      "town",
                    "match_score": sc,
                })

    if not candidates:
        return []

    # De-duplicate by (district, state) – keep highest score
    seen: Dict[tuple, Dict] = {}
    for c in candidates:
        k2 = (c["district"].lower(), c["state"].lower())
        if k2 not in seen or c["match_score"] > seen[k2]["match_score"]:
            seen[k2] = c

    results = sorted(seen.values(), key=lambda x: -x["match_score"])[:top_k]

    for r in results:
        s = r["match_score"]
        r["confidence"] = "High" if s >= 90 else ("Moderate" if s >= 70 else "Low")
        try:
            if r["lat"] is not None:
                r["lat"] = float(r["lat"])
                r["lon"] = float(r["lon"])
                if math.isnan(r["lat"]): r["lat"] = r["lon"] = None
        except (ValueError, TypeError):
            r["lat"] = r["lon"] = None

    return results


def resolve_location(lat: Optional[float], lon: Optional[float],
                     place: Optional[str]) -> Dict:
    if lat is not None and lon is not None:
        return latlon_to_district(lat, lon)

    if place:
        matches = place_to_district(place, top_k=1)
        if matches:
            m = matches[0]
            if m.get("lat") and m.get("lon"):
                spatial = latlon_to_district(float(m["lat"]), float(m["lon"]))
                spatial["match_score"] = m["match_score"]
                spatial["source"]      = m.get("source", "place")
                return spatial
            return {
                "district":    m["district"],
                "state":       m["state"],
                "lat":         m.get("lat"),
                "lon":         m.get("lon"),
                "confidence":  m["confidence"],
                "match_type":  "fuzzy_name",
                "distance_km": 0.0,
            }

    return {"error": "Could not resolve location. Please try coordinates or a more specific place name."}
