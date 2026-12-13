#!/bin/bash
# Rebuild everything from the raw data in data/  (needs python3 with numpy + Pillow, and Blender 4.2+)
set -e
cd "$(dirname "$0")/.."
BLENDER=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
python3 src/preprocess.py
"$BLENDER" -b --factory-startup --python src/build_globe.py
# opens a window briefly, clicks the sidebar's "Globe" tab, saves, runs the UI checks, quits
"$BLENDER" --enable-event-simulate -y Interactive_Globe.blend --python src/gui_test.py -- build/gui_test --save-tab
"$BLENDER" -b -y Interactive_Globe.blend --python src/render_previews.py
# the web version: refresh assets/ and the files offered for download
python3 src/make_web_assets.py
mkdir -p download
cp Interactive_Globe.blend distances_km.csv download/
