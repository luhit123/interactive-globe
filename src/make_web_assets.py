"""Copy and shrink the preprocessed data into the web globe's assets/ folder.

    python3 src/make_web_assets.py [WEB_DIR]        (default: the folder holding index.html)

Run src/preprocess.py first. Needs numpy and Pillow.
"""
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEB = ROOT if os.path.exists(os.path.join(ROOT, "index.html")) else os.path.join(ROOT, "interactive-globe")
WEB = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WEB)
OUT = os.path.join(WEB, "assets")
OCEAN_RGB = (150, 190, 225)          # the political map's ocean colour, set in preprocess.py

os.makedirs(OUT, exist_ok=True)
pol = Image.open(os.path.join(ROOT, "build", "political.png")).convert("RGB")

# Political colours at 4096 x 2048 (the browser limit on many phones is 4096).
pol.resize((4096, 2048), Image.Resampling.LANCZOS).save(os.path.join(OUT, "political.png"), optimize=True)

# A soft land mask: 1 on land and lakes, 0 at sea. Downsampling the 8192-wide map
# anti-aliases the coastline, so it stays smooth when the shader zooms in on it.
a = np.asarray(pol)
land = np.any(a != np.array(OCEAN_RGB, dtype=np.uint8), axis=2).astype(np.uint8) * 255
Image.fromarray(land, "L").resize((4096, 2048), Image.Resampling.LANCZOS).save(
    os.path.join(OUT, "landmask.png"), optimize=True)

# Country IDs stay at full resolution and are sampled without filtering.
shutil.copy(os.path.join(ROOT, "build", "ids.png"), os.path.join(OUT, "ids.png"))
shutil.copy(os.path.join(ROOT, "data", "earth-blue-marble.jpg"), os.path.join(OUT, "earth-blue-marble.jpg"))
shutil.copy(os.path.join(ROOT, "data", "earth-topology.png"), os.path.join(OUT, "earth-topology.png"))

data = json.load(open(os.path.join(ROOT, "build", "globe_data.json")))
json.dump(data, open(os.path.join(OUT, "globe.json"), "w"), ensure_ascii=False, separators=(",", ":"))

for f in sorted(os.listdir(OUT)):
    print(f"{f:28s} {os.path.getsize(os.path.join(OUT, f)) / 1e6:6.2f} MB")
