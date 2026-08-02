"""
utils/lcc_projection.py
Lambert Conformal Conic (LCC) ↔ WGS84 projection.

The Survey of India district boundary shapefiles (circa 2015) use:
  PROJCS "LCC_WGS84"
  False Easting:    4,000,000 m
  False Northing:   4,000,000 m
  Central Meridian: 80° E
  Std Parallel 1:   12.472944° N
  Std Parallel 2:   35.172806° N
  Origin Latitude:  24° N
  Ellipsoid:        WGS84

All polygon and point geometries in the .shp files are stored in these
projected metres.  We inverse-project them to WGS84 (lon°, lat°) so that
point-in-polygon tests and Folium/Plotly rendering work correctly.
"""
import math

# LCC parameters for Survey of India shapefiles
_LON0  = math.radians(80.0)
_LAT0  = math.radians(24.0)
_SP1   = math.radians(12.472944)
_SP2   = math.radians(35.172806)
_FE    = 4_000_000.0   # False Easting  (metres)
_FN    = 4_000_000.0   # False Northing (metres)
_A     = 6_378_137.0   # WGS84 semi-major axis (metres)

# Pre-compute LCC constants once
_n   = math.log(math.cos(_SP1) / math.cos(_SP2)) / \
       math.log(math.tan(math.pi/4 + _SP2/2) / math.tan(math.pi/4 + _SP1/2))
_F   = math.cos(_SP1) * math.pow(math.tan(math.pi/4 + _SP1/2), _n) / _n
_rho0 = _A * _F / math.pow(math.tan(math.pi/4 + _LAT0/2), _n)


def lcc_to_wgs84(x: float, y: float):
    """
    Convert LCC projected (x metres, y metres) → (longitude°, latitude°).
    Returns (lon_deg, lat_deg).
    """
    x  = x - _FE
    y  = _rho0 - (y - _FN)

    rho   = math.copysign(math.sqrt(x*x + y*y), _n)
    theta = math.atan2(x, y)          # note: atan2(x, y) not atan2(y, x) for LCC

    lat_r = 2 * math.atan(math.pow(_A * _F / rho, 1.0 / _n)) - math.pi / 2
    lon_r = _LON0 + theta / _n

    return math.degrees(lon_r), math.degrees(lat_r)


def wgs84_to_lcc(lon_deg: float, lat_deg: float):
    """
    Convert (longitude°, latitude°) → LCC projected (x metres, y metres).
    Useful for projecting a query point before a polygon test.
    """
    lon = math.radians(lon_deg)
    lat = math.radians(lat_deg)
    rho   = _A * _F / math.pow(math.tan(math.pi/4 + lat/2), _n)
    theta = _n * (lon - _LON0)
    x = _FE + rho * math.sin(theta)
    y = _FN + _rho0 - rho * math.cos(theta)
    return x, y


def _self_test():
    # Belagavi: true WGS84 ≈ (74.4977°E, 15.8497°N)
    x, y = wgs84_to_lcc(74.4977, 15.8497)
    lon, lat = lcc_to_wgs84(x, y)
    assert abs(lon - 74.4977) < 1e-4, f"lon round-trip error: {lon}"
    assert abs(lat - 15.8497) < 1e-4, f"lat round-trip error: {lat}"

    # Delhi: (77.2090°E, 28.6139°N)
    x2, y2 = wgs84_to_lcc(77.2090, 28.6139)
    lon2, lat2 = lcc_to_wgs84(x2, y2)
    assert abs(lon2 - 77.2090) < 1e-4
    assert abs(lat2 - 28.6139) < 1e-4
    print("lcc_projection self-test passed.")


if __name__ == "__main__":
    _self_test()
