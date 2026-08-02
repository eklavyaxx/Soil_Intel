"""
utils/shapefile_reader.py  – v3
Pure-Python shapefile reader with full LCC→WGS84 reprojection.

Key fixes vs v2:
  - read_shp_polygons() inverse-projects all LCC metre vertices → WGS84 degrees
  - read_shp_points()   inverse-projects LCC point coords → (lon°, lat°)
  - point_in_polygon()  works correctly now that vertices are in degrees
"""
import struct
import math
from typing import List, Tuple, Optional, Dict

from utils.lcc_projection import lcc_to_wgs84

# ─────────────────────────────────────────────────────────────────────────────
# DBF reader  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def read_dbf(path: str):
    """Return (fields, records) from a .dbf file."""
    with open(path, "rb") as f:
        f.read(4)
        num_records  = struct.unpack("<I", f.read(4))[0]
        header_size  = struct.unpack("<H", f.read(2))[0]
        f.read(22)
        fields = []
        while True:
            t = f.read(1)
            if t == b"\r":
                break
            nb   = t + f.read(10)
            name = nb.rstrip(b"\x00").decode("utf-8", errors="replace")
            ft   = f.read(1).decode("ascii")
            f.read(4)
            fl   = struct.unpack("B", f.read(1))[0]
            f.read(15)
            fields.append((name, ft, fl))
        f.seek(header_size)
        records = []
        for _ in range(num_records):
            flag = f.read(1)
            if not flag:
                break
            row = {}
            for name, ftype, length in fields:
                row[name] = f.read(length).decode("latin-1", errors="replace").strip()
            if flag != b"*":
                records.append(row)
    return fields, records


# ─────────────────────────────────────────────────────────────────────────────
# Point reader  – reprojects LCC → WGS84
# ─────────────────────────────────────────────────────────────────────────────

def read_shp_points(path: str) -> List[Tuple[float, float]]:
    """
    Read point shapefile.  Returns list of (lon°, lat°) in WGS84.
    The raw SHP stores LCC projected (x_m, y_m) — we reproject each point.
    """
    points = []
    with open(path, "rb") as f:
        f.seek(100)
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            content_len = struct.unpack(">I", hdr[4:])[0] * 2
            data = f.read(content_len)
            if len(data) < content_len:
                break
            shape_type = struct.unpack("<I", data[:4])[0]
            if shape_type == 1:
                x_m, y_m = struct.unpack("<dd", data[4:20])
                lon, lat  = lcc_to_wgs84(x_m, y_m)
                points.append((lon, lat))
            elif shape_type == 0:
                points.append((float("nan"), float("nan")))
    return points


# ─────────────────────────────────────────────────────────────────────────────
# Polygon reader  – reprojects every vertex LCC → WGS84
# ─────────────────────────────────────────────────────────────────────────────

def _ring_signed_area(ring: List[Tuple[float, float]]) -> float:
    """Shoelace formula. Negative = CW (outer in Esri shapefile convention). Positive = CCW (hole)."""
    n = len(ring)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += ring[i][0] * ring[j][1]
        area -= ring[j][0] * ring[i][1]
    return area / 2.0


def _poly_centroid(rings: List[List[Tuple[float, float]]]) -> Tuple[float, float]:
    ring = rings[0] if rings else [(0.0, 0.0)]
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    return sum(lons) / len(lons), sum(lats) / len(lats)


def _point_in_ring(px: float, py: float,
                   ring: List[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n      = len(ring)
    inside = False
    j      = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > py) != (yj > py)) and \
           (px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def read_shp_polygons(path: str, max_records: Optional[int] = None) -> List[Dict]:
    """
    Read polygon shapefile.
    Returns list of dicts:
        rings   : list[list[(lon°, lat°)]]   – all vertices in WGS84
        bbox    : (minlon, minlat, maxlon, maxlat)   – WGS84 bounding box
        centroid: (lon°, lat°)
    """
    polygons = []
    with open(path, "rb") as f:
        f.seek(100)
        idx = 0
        while True:
            if max_records and idx >= max_records:
                break
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            content_len = struct.unpack(">I", hdr[4:])[0] * 2
            data        = f.read(content_len)
            if len(data) < content_len:
                break
            shape_type = struct.unpack("<I", data[:4])[0]
            if shape_type in (5, 15, 25):   # Polygon / PolygonZ / PolygonM
                # bbox in LCC metres – we recompute from reprojected vertices
                num_parts  = struct.unpack("<I", data[36:40])[0]
                num_points = struct.unpack("<I", data[40:44])[0]
                parts = [struct.unpack("<I", data[44 + i*4: 48 + i*4])[0]
                         for i in range(num_parts)]
                pts_offset = 44 + num_parts * 4

                # Reproject every vertex: LCC metres → WGS84 degrees
                rings = []
                for k, start in enumerate(parts):
                    end  = parts[k+1] if k + 1 < num_parts else num_points
                    ring = []
                    for i in range(start, end):
                        x_m, y_m = struct.unpack("<dd", data[pts_offset + i*16:
                                                              pts_offset + i*16 + 16])
                        lon, lat  = lcc_to_wgs84(x_m, y_m)
                        ring.append((lon, lat))
                    rings.append(ring)

                # WGS84 bounding box from reprojected vertices
                all_lons = [p[0] for ring in rings for p in ring]
                all_lats = [p[1] for ring in rings for p in ring]
                bbox     = (min(all_lons), min(all_lats),
                            max(all_lons), max(all_lats))
                centroid = _poly_centroid(rings)

                polygons.append({"rings": rings, "bbox": bbox, "centroid": centroid})

            elif shape_type == 0:
                polygons.append({"rings": [], "bbox": (0, 0, 0, 0),
                                 "centroid": (0.0, 0.0)})
            idx += 1
    return polygons


def point_in_polygon(lon: float, lat: float, poly: dict) -> bool:
    """Test if WGS84 (lon, lat) falls inside a reprojected polygon.

    Handles holes (inner rings) correctly using Esri shapefile winding convention:
      - CW ring (signed_area < 0) = outer boundary -> point inside counts as +1
      - CCW ring (signed_area > 0) = hole/enclave  -> point inside cancels +1

    A point is inside the polygon iff the number of outer rings containing it
    exceeds the number of hole rings containing it (net crossing count > 0).
    """
    minx, miny, maxx, maxy = poly["bbox"]
    if not (minx <= lon <= maxx and miny <= lat <= maxy):
        return False
    depth = 0
    for ring in poly["rings"]:
        if _point_in_ring(lon, lat, ring):
            # Determine outer vs hole by winding order
            area = _ring_signed_area(ring)
            if area <= 0:   # CW = outer
                depth += 1
            else:           # CCW = hole
                depth -= 1
    return depth > 0
