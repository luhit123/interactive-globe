"""Turn the raw Natural Earth / NASA data into textures + one JSON file for Blender.

Run with a normal Python that has numpy + Pillow:
    python3 src/preprocess.py

Outputs (in build/):
    political.png   8192x4096  flat country colours (+ lakes)
    lines.png       8192x4096  R = country borders, G = coastlines, B = lakes
    ids.png         4096x2048  country id per pixel (0 = ocean), used for picking + highlight
    globe_data.json            countries, capitals, peaks, ranges, oceans, outlines
    ../distances_km.csv        capital-to-capital great-circle distance matrix
"""
import collections
import csv
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Image.MAX_IMAGE_PIXELS = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "build")
os.makedirs(OUT, exist_ok=True)

EARTH_R_KM = 6371.0088

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)["features"]


def polys_of(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    return geom["coordinates"]


def ring_area_km2(ring):
    """Spherical polygon area (same formula d3/turf use)."""
    total = 0.0
    n = len(ring)
    for i in range(n - 1):
        lon1, lat1 = ring[i]
        lon2, lat2 = ring[i + 1]
        total += math.radians(lon2 - lon1) * (2 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2)))
    return abs(total) * EARTH_R_KM ** 2 / 2.0


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


def simplify(points, tol):
    """Douglas-Peucker on lon/lat pairs (iterative)."""
    if len(points) < 4:
        return points
    pts = np.asarray(points, dtype=float)
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        s, e = stack.pop()
        if e - s < 2:
            continue
        a, b = pts[s], pts[e]
        seg = b - a
        seg_len = math.hypot(*seg)
        mid = pts[s + 1:e]
        if seg_len == 0:
            d = np.hypot(*(mid - a).T)
        else:
            d = np.abs(seg[0] * (a[1] - mid[:, 1]) - seg[1] * (a[0] - mid[:, 0])) / seg_len
        i = int(np.argmax(d))
        if d[i] > tol:
            k = s + 1 + i
            keep[k] = True
            stack.append((s, k))
            stack.append((k, e))
    return [[round(x, 3), round(y, 3)] for x, y in pts[keep]]


# ---------------------------------------------------------------------------
# countries
# ---------------------------------------------------------------------------
countries_raw = load("ne_50m_admin_0_countries.geojson")
places = load("ne_50m_populated_places_simple.geojson")

# capitals per adm0_a3 code
caps_by = collections.defaultdict(list)
for f in places:
    p = f["properties"]
    if p["featurecla"].startswith("Admin-0"):
        caps_by[p["adm0_a3"]].append(p)

# Official capital where Natural Earth's "primary" pick differs or is ambiguous.
CAPITAL_OVERRIDE = {
    "TZA": "Dodoma", "CIV": "Yamoussoukro", "LKA": "Sri Jayawardenepura Kotte",
    "BEN": "Porto-Novo", "MYS": "Kuala Lumpur", "NLD": "Amsterdam", "ZAF": "Pretoria",
    "BOL": "Sucre", "MMR": "Naypyidaw", "PSX": "Ramallah",
}
CAPITAL_RENAME = {"Nur-Sultan": "Astana"}
CAPITAL_NOTE = {
    "ZAF": "Pretoria (executive), Cape Town (legislative), Bloemfontein (judicial)",
    "BOL": "Sucre (constitutional), La Paz (seat of government)",
    "NLD": "Amsterdam (constitutional), The Hague (seat of government)",
    "CIV": "Yamoussoukro (official), Abidjan (economic)",
    "BEN": "Porto-Novo (official), Cotonou (seat of government)",
    "MYS": "Kuala Lumpur (official), Putrajaya (administrative)",
    "LKA": "Sri Jayawardenepura Kotte (legislative), Colombo (executive)",
    "TZA": "Dodoma (official), Dar es Salaam (economic)",
    "PSX": "Ramallah (administrative centre); East Jerusalem (proclaimed)",
    "NGA": "Abuja replaced Lagos as the capital in 1991",
    "CHL": "Santiago (capital); the National Congress sits in Valparaíso",
    "MMR": "Naypyidaw replaced Yangon as the capital in 2006",
    "ISR": "Jerusalem is the seat of government; most foreign embassies are in Tel Aviv",
    "SWZ": "Mbabane (administrative), Lobamba (royal and legislative)",
    # Natural Earth lists Laayoune, Kyoto and Baguio as alternate capitals; they are not.
    "MAR": "", "JPN": "", "PHL": "",
}
# Places Natural Earth has no Admin-0 capital for (lat, lon).
CAPITAL_EXTRA = {
    "MNP": ("Saipan", 15.21, 145.75), "VIR": ("Charlotte Amalie", 18.34, -64.93),
    "PRI": ("San Juan", 18.466, -66.106), "SGS": ("King Edward Point", -54.28, -36.49),
    "IOT": ("Diego Garcia", -7.31, 72.41), "SHN": ("Jamestown", -15.93, -5.72),
    "PCN": ("Adamstown", -25.07, -130.10), "AIA": ("The Valley", 18.22, -63.05),
    "VGB": ("Road Town", 18.43, -64.62), "MSR": ("Brades", 16.79, -62.21),
    "JEY": ("Saint Helier", 49.19, -2.11), "GGY": ("St Peter Port", 49.46, -2.54),
    "SDS": ("Juba", 4.85, 31.58), "NIU": ("Alofi", -19.06, -169.92),
    "COK": ("Avarua", -21.21, -159.78), "NRU": ("Yaren", -0.547, 166.92),
    "SPM": ("Saint-Pierre", 46.78, -56.18), "WLF": ("Mata-Utu", -13.28, -176.17),
    "MAF": ("Marigot", 18.07, -63.08), "BLM": ("Gustavia", 17.90, -62.85),
    "ATF": ("Port-aux-Français", -49.35, 70.22), "FRO": ("Tórshavn", 62.01, -6.77),
    "CYN": ("North Nicosia", 35.18, 33.36), "IOA": ("Flying Fish Cove", -10.42, 105.68),
    "NFK": ("Kingston", -29.06, 167.96), "SXM": ("Philipsburg", 18.03, -63.05),
}


def pick_capital(a3):
    if a3 in CAPITAL_EXTRA:
        n, la, lo = CAPITAL_EXTRA[a3]
        return n, la, lo, []
    cands = caps_by.get(a3, [])
    if not cands:
        return None, None, None, []
    chosen = None
    if a3 in CAPITAL_OVERRIDE:
        chosen = next((c for c in cands if c["name"] == CAPITAL_OVERRIDE[a3]), None)
    if chosen is None:
        prim = [c for c in cands if c["featurecla"] == "Admin-0 capital" and c["adm0cap"] == 1] or \
               [c for c in cands if c["featurecla"] == "Admin-0 capital"] or cands
        chosen = max(prim, key=lambda c: c["pop_max"] or 0)
    others = [c["name"] for c in cands
              if c is not chosen and c["featurecla"] in ("Admin-0 capital", "Admin-0 capital alt")]
    name = CAPITAL_RENAME.get(chosen["name"], chosen["name"])
    return name, chosen["latitude"], chosen["longitude"], others


# Pastel political palette indexed by Natural Earth MAPCOLOR7 (neighbours never share a colour)
PALETTE7 = {
    1: (232, 200, 140), 2: (186, 219, 158), 3: (244, 182, 170), 4: (252, 228, 152),
    5: (204, 216, 180), 6: (212, 190, 228), 7: (250, 208, 170),
}

feats = []
for f in countries_raw:
    p = f["properties"]
    polys = polys_of(f["geometry"])
    area = 0.0
    biggest, biggest_area = None, -1
    for poly in polys:
        a = ring_area_km2(poly[0]) - sum(ring_area_km2(h) for h in poly[1:])
        area += a
        if a > biggest_area:
            biggest, biggest_area = poly, a
    feats.append((f, p, polys, area, biggest))

# Draw big countries first so enclaves (Lesotho, Vatican, San Marino...) end on top.
feats.sort(key=lambda t: -t[3])

countries = []
for idx, (f, p, polys, area, biggest) in enumerate(feats, start=1):
    cap, clat, clon, others = pick_capital(p["ADM0_A3"])
    ring = biggest[0]
    lons = [q[0] for q in ring]
    lats = [q[1] for q in ring]
    countries.append({
        "id": idx,
        "a3": p["ADM0_A3"],
        "iso2": p["ISO_A2_EH"] if p["ISO_A2_EH"] != "-99" else "",
        "name": p["NAME"],
        "long": p["NAME_LONG"],
        "formal": p["FORMAL_EN"] or p["NAME_LONG"],
        "type": p["TYPE"],
        "sovereign": p["SOVEREIGNT"],
        "continent": p["CONTINENT"],
        "subregion": p["SUBREGION"],
        "pop": p["POP_EST"],
        "pop_year": p["POP_YEAR"],
        "gdp_musd": p["GDP_MD"],
        "income": p["INCOME_GRP"],
        "area_km2": round(area),
        "label": [p["LABEL_Y"], p["LABEL_X"]],
        "min_label": p["MIN_LABEL"],
        "mapcolor": p["MAPCOLOR7"],
        "capital": cap,
        "capital_ll": [clat, clon] if cap else None,
        "capital_note": CAPITAL_NOTE.get(p["ADM0_A3"], ("Also: " + ", ".join(others)) if others else ""),
        "bbox_main": [min(lons), min(lats), max(lons), max(lats)],
        "_polys": polys,
    })

print("countries:", len(countries), " with capital:", sum(1 for c in countries if c["capital"]))

# ---------------------------------------------------------------------------
# rasterise
# ---------------------------------------------------------------------------
SS_W, SS_H = 16384, 8192          # supersampled id raster
W, H = 8192, 4096                 # texture size


def to_px(ring, w, h):
    return [((lon + 180.0) / 360.0 * w, (90.0 - lat) / 180.0 * h) for lon, lat in ring]


print("rasterising ids …")
ids_big = Image.new("L", (SS_W, SS_H), 0)
dr = ImageDraw.Draw(ids_big)
for c in countries:
    for poly in c["_polys"]:
        dr.polygon(to_px(poly[0], SS_W, SS_H), fill=c["id"])
        for hole in poly[1:]:
            dr.polygon(to_px(hole, SS_W, SS_H), fill=0)
idb = np.asarray(ids_big)

# borders / coasts from id changes at supersampled res
print("borders …")
hz = idb[:, 1:] != idb[:, :-1]
vt = idb[1:, :] != idb[:-1, :]
both_h = (idb[:, 1:] > 0) & (idb[:, :-1] > 0)
both_v = (idb[1:, :] > 0) & (idb[:-1, :] > 0)
border = np.zeros(idb.shape, bool)
coast = np.zeros(idb.shape, bool)
border[:, 1:] |= hz & both_h
border[1:, :] |= vt & both_v
coast[:, 1:] |= hz & ~both_h
coast[1:, :] |= vt & ~both_v

# neighbours (pixel contacts between two different countries)
pairs = collections.Counter()
for a, b in ((idb[:, 1:][hz & both_h], idb[:, :-1][hz & both_h]),
             (idb[1:, :][vt & both_v], idb[:-1, :][vt & both_v])):
    lo = np.minimum(a, b).astype(np.int32)
    hi = np.maximum(a, b).astype(np.int32)
    keys, counts = np.unique(lo * 256 + hi, return_counts=True)
    for k, n in zip(keys.tolist(), counts.tolist()):
        pairs[k] += n
neigh = collections.defaultdict(set)
for k, n in pairs.items():
    if n >= 4:
        a, b = divmod(k, 256)
        neigh[a].add(b)
        neigh[b].add(a)


def mask_to_tex(mask, grow):
    im = Image.fromarray((mask * 255).astype(np.uint8))
    if grow:
        im = im.filter(ImageFilter.MaxFilter(grow))
    return im.resize((W, H), Image.Resampling.BOX)


border_im = mask_to_tex(border, 3)
coast_im = mask_to_tex(coast, 3)

ids_8k = ids_big.resize((W, H), Image.Resampling.NEAREST)
ids_4k = ids_big.resize((4096, 2048), Image.Resampling.NEAREST)
ids8 = np.asarray(ids_8k)
del idb, hz, vt, both_h, both_v, border, coast

# ---------------------------------------------------------------------------
# lakes: water mask ∩ land, minus pieces that touch the ocean (coarse coast fringe)
# ---------------------------------------------------------------------------
print("lakes …")
water = np.asarray(Image.open(os.path.join(DATA, "earth-water.png")).convert("L")) > 127
WH, WW = water.shape
ids_w = np.asarray(ids_big.resize((WW, WH), Image.Resampling.NEAREST))
land_w = ids_w > 0
cand = water & land_w
ocean_w = ~land_w
seen = np.zeros_like(cand)
keep = np.zeros_like(cand)
ys, xs = np.nonzero(cand)
for y0, x0 in zip(ys.tolist(), xs.tolist()):
    if seen[y0, x0]:
        continue
    comp = []
    touches = False
    stack = [(y0, x0)]
    seen[y0, x0] = True
    while stack:
        y, x = stack.pop()
        comp.append((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, (x + dx) % WW
                if not (0 <= yy < WH):
                    continue
                if ocean_w[yy, xx]:
                    touches = True
                elif cand[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
    if not touches and len(comp) >= 6:
        for y, x in comp:
            keep[y, x] = True
lake_im = Image.fromarray((keep * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR)
lake = (np.asarray(lake_im) > 110) & (ids8 > 0)
lake_soft = np.asarray(Image.fromarray((lake * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)))

# ---------------------------------------------------------------------------
# write textures
# ---------------------------------------------------------------------------
print("political …")
lut = np.zeros((256, 3), np.uint8)
lut[0] = (150, 190, 225)
for c in countries:
    col = PALETTE7.get(c["mapcolor"], (220, 220, 220))
    if c["a3"] == "ATA":
        col = (240, 244, 248)
    lut[c["id"]] = col
pol = lut[ids8].astype(np.float32)
lake_f = (lake_soft / 255.0)[..., None]
pol = pol * (1 - lake_f) + np.array([140, 185, 225], np.float32) * lake_f
Image.fromarray(pol.astype(np.uint8), "RGB").save(os.path.join(OUT, "political.png"), optimize=True)

lines = np.dstack([np.asarray(border_im), np.asarray(coast_im), lake_soft]).astype(np.uint8)
Image.fromarray(lines, "RGB").save(os.path.join(OUT, "lines.png"), optimize=True)
ids_4k.save(os.path.join(OUT, "ids.png"), optimize=True)

# centroids from the id raster (area weighted on the sphere)
ids4 = np.asarray(ids_4k)
hh, ww = ids4.shape
lat = 90 - (np.arange(hh) + 0.5) / hh * 180
lon = -180 + (np.arange(ww) + 0.5) / ww * 360
LAT, LON = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
wgt = np.cos(LAT)
vx, vy, vz = np.cos(LAT) * np.cos(LON) * wgt, np.cos(LAT) * np.sin(LON) * wgt, np.sin(LAT) * wgt
flat = ids4.ravel()
sx = np.bincount(flat, vx.ravel(), 256)
sy = np.bincount(flat, vy.ravel(), 256)
sz = np.bincount(flat, vz.ravel(), 256)

name_by_id = {c["id"]: c["long"] for c in countries}
for c in countries:
    i = c["id"]
    n = math.sqrt(sx[i] ** 2 + sy[i] ** 2 + sz[i] ** 2)
    if n > 1e-9:
        c["center"] = [round(math.degrees(math.asin(sz[i] / n)), 4), round(math.degrees(math.atan2(sy[i], sx[i])), 4)]
    else:
        c["center"] = c["label"]
    c["neighbours"] = sorted(name_by_id[j] for j in neigh.get(i, ()))

# ---------------------------------------------------------------------------
# outlines (for the glowing selection outline in Blender)
# ---------------------------------------------------------------------------
outlines = {}
for c in countries:
    rings = []
    for poly in c["_polys"]:
        r = simplify(poly[0], 0.015)
        if len(r) >= 4:
            rings.append(r)
    outlines[str(c["id"])] = rings
    del c["_polys"]

# ---------------------------------------------------------------------------
# mountains
# ---------------------------------------------------------------------------
elev = [f["properties"] for f in load("ne_10m_geography_regions_elevation_points.geojson")
        if f["properties"]["featurecla"] == "mountain" and f["properties"]["elevation"]]
FAMOUS = ["Mount Everest", "K2", "Cerro Aconcagua", "Denali", "Mount Kilimanjaro", "Gora Elbrus",
          "Mont Blanc", "Vinson Massif", "Puncak Jaya", "Mount Kosciuszko", "Fuji", "Mount Kenya",
          "Mount Ararat", "Mount Damavand", "Jebel Toubkal", "Monte Etna", "Mount Logan",
          "Pico de Orizaba", "Chimborazo", "Nevado Huascarán", "Mauna Kea", "Gunung Kinabalu",
          "Aoraki (Mount Cook)", "Mount Whitney", "Mount Rainier", "Mount Olympus",
          "Kanchenjunga", "Nanga Parbat", "Pik Imeni Ismail Samani", "Pik Pobeda", "Nevado Ojos del Salado"]
DISPLAY = {"Gora Elbrus": "Mount Elbrus", "Cerro Aconcagua": "Aconcagua", "Fuji": "Mount Fuji",
           "Monte Etna": "Mount Etna", "Pik Imeni Ismail Samani": "Ismoil Somoni Peak",
           "Pik Pobeda": "Jengish Chokusu", "Nevado Huascarán": "Huascarán", "Gunung Kinabalu": "Mount Kinabalu",
           "Mount Kilimanjaro": "Kilimanjaro", "Jebel Toubkal": "Toubkal", "Vinson Massif": "Mount Vinson",
           "Nevado Ojos del Salado": "Ojos del Salado"}


def ang_deg(a, b):
    p1, l1 = map(math.radians, a)
    p2, l2 = map(math.radians, b)
    return math.degrees(math.acos(max(-1, min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(l1 - l2)))))


peaks = []
by_name = {}
for p in elev:
    if p["name"] in FAMOUS and (p["name"] not in by_name or p["elevation"] > by_name[p["name"]]["elevation"]):
        if p["name"] == "Mount Olympus" and p["lat_y"] < 39:
            continue
        by_name[p["name"]] = p
for n in FAMOUS:
    if n in by_name:
        p = by_name[n]
        if p["name"] == "Mount Olympus" and p["long_x"] < 0:
            continue
        peaks.append({"name": DISPLAY.get(n, n), "elev": p["elevation"], "ll": [p["lat_y"], p["long_x"]], "rank": 1})
for p in sorted(elev, key=lambda q: -q["elevation"]):
    if len(peaks) >= 60:
        break
    if p["elevation"] < 3500:
        break
    ll = [p["lat_y"], p["long_x"]]
    if any(ang_deg(ll, q["ll"]) < 4.0 for q in peaks):
        continue
    peaks.append({"name": DISPLAY.get(p["name"], p["name"]), "elev": p["elevation"], "ll": ll, "rank": 2})
print("peaks:", len(peaks))

# name, lat, lon, angle (deg, CCW from east), size, rank
RANGES = [
    ("HIMALAYAS", 30.9, 79.2, -33, 0.3, 0), ("ANDES", -24.0, -68.8, 84, 0.42, 0),
    ("ROCKY MOUNTAINS", 44.5, -111.5, -58, 0.32, 0), ("ALPS", 47.05, 12.2, 0, 0.13, 1),
    ("URAL MOUNTAINS", 58.5, 59.3, 88, 0.26, 0), ("ATLAS MOUNTAINS", 32.2, -4.5, 25, 0.16, 1),
    ("APPALACHIANS", 38.0, -80.5, 42, 0.17, 1), ("GREAT DIVIDING RANGE", -26.0, 150.6, 74, 0.2, 1),
    ("CAUCASUS", 42.9, 44.0, -24, 0.12, 2), ("TIAN SHAN", 42.2, 80.0, 8, 0.2, 1),
    ("HINDU KUSH", 35.6, 69.8, 22, 0.14, 2), ("ZAGROS MOUNTAINS", 31.8, 50.0, -45, 0.15, 2),
    ("ETHIOPIAN HIGHLANDS", 10.0, 38.5, 0, 0.15, 1), ("DRAKENSBERG", -29.4, 29.2, 52, 0.12, 2),
    ("SCANDINAVIAN MTS", 65.0, 14.3, 62, 0.16, 1), ("CARPATHIANS", 47.6, 24.8, -48, 0.11, 2),
    ("SIERRA MADRE", 24.5, -105.3, -58, 0.14, 2), ("BROOKS RANGE", 68.0, -152.0, 0, 0.14, 2),
    ("KUNLUN MOUNTAINS", 36.0, 86.0, 0, 0.2, 1), ("ALTAI", 49.3, 88.5, 25, 0.14, 2),
    ("TIBETAN PLATEAU", 33.6, 87.0, 0, 0.24, 0), ("PYRENEES", 42.7, 0.6, 0, 0.09, 3),
    ("SOUTHERN ALPS", -43.6, 170.3, 45, 0.1, 2), ("GUIANA HIGHLANDS", 5.0, -62.5, 0, 0.16, 2),
    ("BRAZILIAN HIGHLANDS", -16.0, -45.5, 0, 0.22, 1), ("TRANSANTARCTIC MTS", -84.5, 175.0, 0, 0.3, 1),
    ("ALASKA RANGE", 62.6, -150.5, 20, 0.12, 2), ("WESTERN GHATS", 13.5, 75.0, 78, 0.12, 2),
]
OCEANS = [
    ("NORTH PACIFIC OCEAN", 30, -150, 0, 0.62, 0), ("SOUTH PACIFIC OCEAN", -28, -125, 0, 0.62, 0),
    ("PACIFIC OCEAN", 8, 168, 0, 0.62, 0), ("NORTH ATLANTIC OCEAN", 33, -42, 0, 0.55, 0),
    ("SOUTH ATLANTIC OCEAN", -25, -16, 0, 0.55, 0), ("INDIAN OCEAN", -20, 80, 0, 0.62, 0),
    ("ARCTIC OCEAN", 84, 45, 0, 0.45, 0), ("SOUTHERN OCEAN", -60, 50, 0, 0.55, 0),
    ("SOUTHERN OCEAN", -62, -140, 0, 0.55, 0),
    ("Mediterranean Sea", 34.3, 18.5, 0, 0.17, 1), ("Caribbean Sea", 14.8, -75.0, 0, 0.2, 1),
    ("Gulf of Mexico", 25.2, -90.5, 0, 0.17, 1), ("Arabian Sea", 15.0, 63.0, 0, 0.2, 1),
    ("Bay of Bengal", 15.0, 88.0, 0, 0.17, 1), ("South China Sea", 13.5, 114.0, 0, 0.17, 1),
    ("East China Sea", 29.5, 126.0, 0, 0.11, 2), ("Sea of Japan", 40.5, 134.5, 40, 0.12, 2),
    ("Philippine Sea", 20.0, 132.0, 0, 0.18, 1), ("Coral Sea", -16.5, 156.0, 0, 0.17, 1),
    ("Tasman Sea", -38.5, 160.5, 0, 0.17, 1), ("Bering Sea", 58.0, -178.0, 0, 0.16, 1),
    ("Sea of Okhotsk", 54.5, 149.5, 0, 0.15, 2), ("Hudson Bay", 60.0, -85.5, 0, 0.16, 1),
    ("Labrador Sea", 57.5, -54.0, 0, 0.14, 2), ("Norwegian Sea", 68.5, 2.0, 0, 0.14, 2),
    ("North Sea", 56.3, 3.2, 0, 0.09, 2), ("Baltic Sea", 57.8, 19.6, 70, 0.08, 3),
    ("Black Sea", 43.3, 34.3, 0, 0.1, 2), ("Caspian Sea", 42.0, 50.6, 75, 0.09, 2),
    ("Red Sea", 20.0, 38.6, -58, 0.09, 2), ("Persian Gulf", 27.0, 51.5, -30, 0.08, 3),
    ("Gulf of Guinea", 2.0, 3.0, 0, 0.15, 2), ("Barents Sea", 74.5, 40.0, 0, 0.16, 2),
    ("Kara Sea", 76.0, 72.0, 0, 0.13, 3), ("Greenland Sea", 76.0, -5.0, 0, 0.13, 3),
    ("Weddell Sea", -72.0, -45.0, 0, 0.18, 2), ("Ross Sea", -75.5, -175.0, 0, 0.16, 2),
    ("Arafura Sea", -9.5, 134.5, 0, 0.12, 2), ("Gulf of Alaska", 57.0, -145.0, 0, 0.14, 2),
    ("Mozambique Channel", -18.0, 41.0, 70, 0.1, 2), ("Java Sea", -5.0, 111.0, 0, 0.1, 3),
    ("Beaufort Sea", 72.5, -142.0, 0, 0.14, 2), ("Gulf of Aden", 12.3, 47.5, 15, 0.07, 3),
]

data = {
    "earth_radius_km": EARTH_R_KM,
    "countries": countries,
    "outlines": outlines,
    "peaks": peaks,
    "ranges": [dict(zip(("name", "lat", "lon", "angle", "size", "rank"), r)) for r in RANGES],
    "oceans": [dict(zip(("name", "lat", "lon", "angle", "size", "rank"), r)) for r in OCEANS],
}
with open(os.path.join(OUT, "globe_data.json"), "w", encoding="utf-8") as fh:
    json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))

# ---------------------------------------------------------------------------
# distance matrix
# ---------------------------------------------------------------------------
withcap = sorted((c for c in countries if c["capital"]), key=lambda c: c["long"])
with open(os.path.join(ROOT, "distances_km.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["Country (capital)"] + [f'{c["long"]} ({c["capital"]})' for c in withcap])
    for a in withcap:
        w.writerow([f'{a["long"]} ({a["capital"]})'] +
                   [round(haversine_km(*a["capital_ll"], *b["capital_ll"])) for b in withcap])

print("done ->", OUT)
for c in countries:
    if c["name"] in ("India", "Nepal", "Japan", "Brazil", "Lesotho", "Vatican", "Kazakhstan", "S. Sudan"):
        print(c["id"], c["name"], c["capital"], c["capital_ll"], c["area_km2"], c["center"], c["neighbours"][:8])
