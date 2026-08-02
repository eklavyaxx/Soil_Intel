"""
preprocessing/clean_shapefiles.py  – v3
Shapefile cleaning with:
  - Full LCC→WGS84 reprojection awareness (HQ coords from DBF, not SHP geometry)
  - Complete encoding-corruption repair for all 6 affected states
  - Verified HQ coord join using fuzzy name matching as fallback
Run: python preprocessing/clean_shapefiles.py
"""
import os, re, csv, sys, math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.shapefile_reader import read_dbf

SHP_DIR     = "shapefiles/91"
CLEANED_DIR = "cleaned_data"
os.makedirs(CLEANED_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Encoding-corruption repair tables
# Source: LGD (Local Government Directory) official spellings
# ─────────────────────────────────────────────────────────────────────────────

DISTRICT_ENCODING_FIX = {
    # KARNATAKA  (0x3C < = ā, 0x23 # = ū)
    "B<GALKOT":              "Bagalkot",
    "BELAG<VI":              "Belagavi",
    "BALL<RI":               "Ballari",
    "BENGAL#RU (RURAL)":     "Bengaluru Rural",
    "BENGAL#RU (URBAN)":     "Bengaluru Urban",
    "CH<MAR<JANAGARA":       "Chamarajanagara",
    "CHIKKABALL<PURA":       "Chikkaballapura",
    "CHIKKAMAGAL#RU":        "Chikkamagaluru",
    "D<VANAGERE":            "Davanagere",
    "DH<RW<D":               "Dharwad",
    "H<SSAN":                "Hassan",
    "H<VERI":                "Haveri",
    "KOL<RA":                "Kolar",
    "MYS#RU":                "Mysuru",
    "R<MANAGARA":            "Ramanagara",
    "RAICH#R":               "Raichur",
    "TUMAK#RU":              "Tumakuru",
    "Y<DGIR":                "Yadgir",
    'B\\DAR':                "Bidar",
    'B\\\\DAR':              "Bidar",

    # UTTARAKHAND  (0x3E > = ā)
    "B>GESHWAR":             "Bageshwar",
    "CHAMP>WAT":             "Champawat",
    "HARIDW>R":              "Haridwar",
    "NAINIT>L":              "Nainital",
    "PAURI GARHW>L":         "Pauri Garhwal",
    "RUDRAPRAY>G":           "Rudraprayag",
    "TEHRI GARHW>L":         "Tehri Garhwal",
    "PITHOR>GARH":           "Pithoragarh",
    "UTTARK>SHI":            "Uttarkashi",

    # WEST BENGAL  (0x3E > = ā, | = ā in some positions)
    "PASCHIM BARDDHAM>N":    "Paschim Bardhaman",
    "B>NKURA":               "Bankura",
    "PURBA BARDDHAM>N":      "Purba Bardhaman",
    "K>LIMPONG":             "Kalimpong",
    "H>ORA":                 "Howrah",
    "M>LDAH":                "Malda",
    "DAKSHIN DIN>JPUR":      "Dakshin Dinajpur",
    "UTTAR DIN>JPUR":        "Uttar Dinajpur",
    "D>RJILING":             "Darjeeling",
    ">L|PUR DU>R":           "Alipurduar",
    "MURSHID>B>D":           "Murshidabad",
    "JALP>IGURI":            "Jalpaiguri",
    "KOCH BIH>R":            "Cooch Behar",

    # MEGHALAYA  (0x3E > = ā)
    "EAST G>RO HILLS":       "East Garo Hills",
    "EAST KH>SI HILLS":      "East Khasi Hills",
    "NORTH G>RO HILLS":      "North Garo Hills",
    "SOUTH G>RO HILLS":      "South Garo Hills",
    "SOUTH WEST G>RO HILLS": "South West Garo Hills",
    "WEST G>RO HILLS":       "West Garo Hills",
    "SOUTH WEST KH>SI HILLS":"South West Khasi Hills",

    # ARUNACHAL PRADESH  (0x3E > = ā)
    ">NJ>W":                 "Anjaw",
    "CH>NGL>NG":             "Changlang",
    "DIB>NG VALLEY":         "Dibang Valley",
    "LOWER DIB>NG VALLEY":   "Lower Dibang Valley",
    "TIR>P":                 "Tirap",

    # HIMACHAL PRADESH
    "BIL>SPUR":              "Bilaspur",
    "K>NGRA":                "Kangra",
    "HAM|RPUR":              "Hamirpur",

    # WEST BENGAL additional (missing from v3)
    "PASCHIM MEDIN|PUR":    "Paschim Medinipur",
    "PURBA MEDIN|PUR":      "Purba Medinipur",
    "B|RBH@M":              "Birbhum",
}

# State normalisation map (shapefile → canonical)
STATE_NORM = {
    "ANDAMAN & NICOBAR":                         "Andaman & Nicobar Islands",
    "ANDAMAN AND NICOBAR ISLANDS":               "Andaman & Nicobar Islands",
    "ANDAMAN & NICOBAR ISLANDS":                 "Andaman & Nicobar Islands",
    "ANDHRA PRADESH":                            "Andhra Pradesh",
    "ARUNACHAL PRADESH":                         "Arunachal Pradesh",
    "ASSAM":                                     "Assam",
    "BIHAR":                                     "Bihar",
    "CHANDIGARH":                                "Chandigarh",
    "CHHATTISGARH":                              "Chhattisgarh",
    "DADRA & NAGAR HAVELI & DAMAN & DIU":        "Dadra & Nagar Haveli and Daman & Diu",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU":  "Dadra & Nagar Haveli and Daman & Diu",
    "DADRA AND NAGAR HAVELI & DAMAN AND DIU":    "Dadra & Nagar Haveli and Daman & Diu",
    "DELHI":                                     "Delhi",
    "GOA":                                       "Goa",
    "GUJARAT":                                   "Gujarat",
    "HARYANA":                                   "Haryana",
    "HIMACHAL PRADESH":                          "Himachal Pradesh",
    "JAMMU & KASHMIR":                           "Jammu & Kashmir",
    "JAMMU AND KASHMIR":                         "Jammu & Kashmir",
    "JHARKHAND":                                 "Jharkhand",
    "KARNATAKA":                                 "Karnataka",
    "KERALA":                                    "Kerala",
    "LADAKH":                                    "Ladakh",
    "LAKSHADWEEP":                               "Lakshadweep",
    "MADHYA PRADESH":                            "Madhya Pradesh",
    "MAHARASHTRA":                               "Maharashtra",
    "MANIPUR":                                   "Manipur",
    "MEGHALAYA":                                 "Meghalaya",
    "MIZORAM":                                   "Mizoram",
    "NAGALAND":                                  "Nagaland",
    "ODISHA":                                    "Odisha",
    "ORISSA":                                    "Odisha",
    "PUDUCHERRY":                                "Puducherry",
    "PONDICHERRY":                               "Puducherry",
    "PUNJAB":                                    "Punjab",
    "RAJASTHAN":                                 "Rajasthan",
    "SIKKIM":                                    "Sikkim",
    "TAMIL NADU":                                "Tamil Nadu",
    "TELANGANA":                                 "Telangana",
    "TRIPURA":                                   "Tripura",
    "UTTAR PRADESH":                             "Uttar Pradesh",
    "UTTARAKHAND":                               "Uttarakhand",
    "UTTARANCHAL":                               "Uttarakhand",
    "WEST BENGAL":                               "West Bengal",
}

# Additional district normalisation (after encoding fix)
DISTRICT_NORM = {
    "ANANTHAPURAMU":    "Anantapur",
    "PURBA CHAMPARAN":  "Purbi Champaran",
    "PASHCHIM CHAMPARAN": "Paschim Champaran",
    "VISHAKHAPATNAM":   "Visakhapatnam",
}


def normalize_state(raw: str) -> str:
    key = re.sub(r"\s+", " ", raw.strip()).upper()
    return STATE_NORM.get(key, raw.strip().title())


def normalize_district(raw: str) -> str:
    """Apply encoding repair then standard normalisation."""
    cleaned = re.sub(r"[\r\n\t]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    key_upper = cleaned.upper()

    # Encoding repair
    if key_upper in DISTRICT_ENCODING_FIX:
        return DISTRICT_ENCODING_FIX[key_upper]

    # LGD normalisation
    if key_upper in DISTRICT_NORM:
        return DISTRICT_NORM[key_upper]

    return cleaned.title()


def _fuzzy_match(query: str, candidates: list, threshold: float = 0.75) -> str | None:
    """Simple difflib-based fuzzy match for HQ join fallback."""
    import difflib
    q = query.upper()
    best_score, best = 0.0, None
    for c in candidates:
        sc = difflib.SequenceMatcher(None, q, c.upper()).ratio()
        if sc > best_score:
            best_score, best = sc, c
    return best if best_score >= threshold else None


def build_cleaned_district_table():
    """
    Build cleaned_data/district_lookup.csv.
    HQ coordinates come from DISTRICT_HQ.dbf LATITUDE/LONGITUDE attributes
    (already in WGS84 degrees).  Join is attempted by name; fuzzy fallback
    used where encoding corruption caused name mismatches.
    """
    _, dist_records = read_dbf(os.path.join(SHP_DIR, "DISTRICT_BOUNDARY.dbf"))
    _, hq_records   = read_dbf(os.path.join(SHP_DIR, "DISTRICT_HQ.dbf"))

    # Index HQ by (STATE_UPPER, DISTRICT_UPPER) → (lat°, lon°)
    hq_index   = {}   # exact
    hq_by_dist = {}   # district-only (for fuzzy fallback)
    for rec in hq_records:
        # Use space-stripped uppercase key so e.g. "TAMILNADU" == "TAMIL NADU"
        s_key = rec.get("STATE_UT", "").strip().upper().replace(" ", "")
        d_key = rec.get("DISTRICT", "").strip().upper()
        try:
            lat = float(rec["LATITUDE"])
            lon = float(rec["LONGITUDE"])
            # sanity check: must be plausible India WGS84
            if 6 < lat < 38 and 66 < lon < 98:
                hq_index[(s_key, d_key)] = (lat, lon)
                hq_by_dist.setdefault(s_key, {})[d_key] = (lat, lon)
        except (ValueError, KeyError):
            pass

    rows               = []
    aliases_state      = set()
    aliases_district   = set()
    missing_hq_count   = 0

    for rec in dist_records:
        raw_state    = rec.get("STATE_UT", "")
        raw_district = rec.get("DISTRICT", "")
        dist_lgd     = rec.get("DIST_LGD", "")

        state_clean    = normalize_state(raw_state)
        district_clean = normalize_district(raw_district)

        # Use space-stripped uppercase key to match HQ index (e.g. "TAMIL NADU" == "TAMILNADU")
        s_key = raw_state.strip().upper().replace(" ", "")
        d_key = raw_district.strip().upper()

        # 1. Exact join
        lat, lon = hq_index.get((s_key, d_key), (None, None))

        # 2. Join on cleaned district name
        if lat is None:
            lat, lon = hq_index.get((s_key, district_clean.upper()), (None, None))

        # 3. Fuzzy fallback within same state
        if lat is None and s_key in hq_by_dist:
            best_key = _fuzzy_match(district_clean, list(hq_by_dist[s_key].keys()), threshold=0.72)
            if best_key:
                lat, lon = hq_by_dist[s_key][best_key]

        if lat is None:
            missing_hq_count += 1
            lat = lon = float("nan")

        rows.append({
            "state_raw":    raw_state,
            "state":        state_clean,
            "district_raw": raw_district,
            "district":     district_clean,
            "dist_lgd":     dist_lgd,
            "hq_lat":       lat,
            "hq_lon":       lon,
        })

        if raw_state.strip().upper() != state_clean.upper():
            aliases_state.add((raw_state.strip(), state_clean))
        raw_d_key = normalize_district(raw_district)
        if raw_district.strip().upper() != district_clean.upper():
            aliases_district.add((raw_district.strip(), district_clean))

    out_path = os.path.join(CLEANED_DIR, "district_lookup.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    state_alias_path = os.path.join(CLEANED_DIR, "state_alias.csv")
    with open(state_alias_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["raw", "canonical"])
        for pair in sorted(aliases_state):
            writer.writerow(list(pair))

    dist_alias_path = os.path.join(CLEANED_DIR, "district_alias.csv")
    with open(dist_alias_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["raw", "canonical"])
        for pair in sorted(aliases_district):
            writer.writerow(list(pair))

    print(f"Wrote {len(rows)} district rows  (missing HQ coords: {missing_hq_count})")
    print(f"State aliases: {len(aliases_state)}, District aliases: {len(aliases_district)}")
    return rows


def build_towns_table():
    """Build towns lookup from MAJOR_TOWNS DBF.
    NOTE: MAJOR_TOWNS.shp geometry is LCC projected metres.
    We use district HQ coords (from district_lookup) for any town match,
    so towns_lookup.csv is used only for name resolution, not coordinates.
    """
    _, town_records = read_dbf(os.path.join(SHP_DIR, "MAJOR_TOWNS.dbf"))
    # Load district HQ for coord lookup
    _, dist_records = read_dbf(os.path.join(SHP_DIR, "DISTRICT_BOUNDARY.dbf"))

    # Build {(state_upper, district_upper): (lat, lon)} from HQ
    _, hq_records = read_dbf(os.path.join(SHP_DIR, "DISTRICT_HQ.dbf"))
    hq_idx = {}
    for rec in hq_records:
        try:
            lat = float(rec["LATITUDE"])
            lon = float(rec["LONGITUDE"])
            if 6 < lat < 38 and 66 < lon < 98:
                k = (rec["STATE_UT"].strip().upper(), rec["DISTRICT"].strip().upper())
                hq_idx[k] = (lat, lon)
        except (ValueError, KeyError):
            pass

    rows = []
    for rec in town_records:
        town     = re.sub(r"\s+", " ", rec.get("name_of_to","")).strip().title()
        district = normalize_district(rec.get("district",""))
        state    = normalize_state(rec.get("state",""))
        # Get HQ coords for this district
        k = (rec.get("state","").strip().upper(), rec.get("district","").strip().upper())
        coords = hq_idx.get(k)
        if not coords:
            # Try with cleaned names
            k2 = (state.upper(), district.upper())
            coords = hq_idx.get(k2)
        if coords:
            rows.append({"town": town, "district": district, "state": state,
                         "lat": coords[0], "lon": coords[1]})

    out_path = os.path.join(CLEANED_DIR, "towns_lookup.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["town","district","state","lat","lon"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} towns with valid HQ coords → {out_path}")


if __name__ == "__main__":
    build_cleaned_district_table()
    build_towns_table()
    print("Preprocessing complete.")
