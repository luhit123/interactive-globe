# Great Circle: an interactive globe

**Open it: https://luhit123.github.io/interactive-globe/**

A 3D Earth in your browser with every country (242 countries and territories), each capital, ocean and sea names,
major mountain ranges and peaks, and the great-circle distance between any two countries.

![The globe in satellite style](previews/1_world_satellite.jpg)

## Use it

| Action | What it does |
|---|---|
| **Click** a country | Sets the **From** country (gold). The card shows its capital, region, population, area, economy and land borders. |
| **Click** a second country | Sets **To** (teal) and draws the route between the two capitals, with the distance in km, miles and nautical miles, the starting compass heading and a rough flight time. |
| **Shift + click** | Changes only the destination. |
| **Drag**, **scroll** or pinch | Turns and zooms the globe. Smaller countries, capitals and peaks appear as you zoom in. |
| Search boxes | Find a country by its name or its capital, then fly to it. Press **/** to jump to the search. |
| **Satellite / Political / Terrain** | Switches the map style. **M** cycles through them. |
| **Layers** | Borders, names, capitals, mountains, oceans, a latitude and longitude grid, the atmosphere, mountain height and a slow spin. |

Once a From country is chosen, the card also lists its eight closest capitals and can draw arcs to them.
The address bar keeps your route, so a link like
[`#from=NPL&to=JPN`](https://luhit123.github.io/interactive-globe/#from=NPL&to=JPN) opens Nepal to Japan.

## Downloads

- [`download/distances_km.csv`](download/distances_km.csv): the distance in km between every pair of capitals (238 × 238).
- [`download/Interactive_Globe.blend`](download/Interactive_Globe.blend): the same globe as a Blender scene (Blender 4.2 or newer)
  with a built-in interactive panel. Open it with Python scripts allowed (**Allow Execution**, or start Blender with `-y`),
  then use the **Globe** tab in the sidebar.

| Political, with a route | Terrain | Nearest capitals |
|---|---|---|
| ![Nepal to Japan](previews/2_asia_political_distance.jpg) | ![The Andes](previews/3_andes_terrain.jpg) | ![Germany's closest capitals](previews/4_europe_political_nearest.jpg) |

## How it's built

The page is static: [three.js](https://threejs.org) draws the globe with a custom shader. Picking reads a country-ID
map, and borders are drawn as lines from the country outlines. It needs no build step. To run it locally, serve the
folder, for example with `python3 -m http.server`, and open the address it prints.

Everything is generated from the raw files in `data/` by the scripts in `src/`:

| Script | What it makes |
|---|---|
| `preprocess.py` | Country colours, country-ID and border maps, the country and capital data, and the distance table |
| `build_globe.py`, `globe_ui.py` | The Blender scene and its interactive add-on |
| `render_previews.py`, `gui_test.py` | The preview pictures, and an automated test of the Blender interface |
| `make_web_assets.py` | The web textures and data in `assets/` |

`src/build_all.sh` runs them all. It needs python3 with numpy and Pillow, plus Blender.

## Data

- Countries, borders, capitals, peaks and regions: [Natural Earth](https://www.naturalearthdata.com), public domain (1:50m and 1:10m).
- Satellite colour, water and elevation: NASA Blue Marble, as packaged in the
  [three-globe](https://github.com/vasturiano/three-globe) examples.
- Distances are great-circle distances between capitals on a sphere of radius 6,371 km, accurate to about 0.5%.
  Where a country has more than one capital, the official one is used and the others are named on its card.
- Borders follow Natural Earth's de facto lines and are not a statement on any dispute.
