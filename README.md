# Kenya Street View car map

Find out which Google car filmed which roads in Kenya, using a few hundred
human checks instead of 100,000.

The idea: Google films a country in campaigns. Panoramas captured in the same
month, by the same camera generation, on connected roads were almost certainly
taken by the same car. Step 2 groups them into "drives", you look at one
panorama per drive (three for long ones), and step 4 spreads your answer across
the whole drive.

```
step 1  get every panorama's location + capture month   (Vali, or Google's API)
step 2  group panoramas into drives                      (computer)
step 3  look at each drive and say which car it is       (you)
step 4  spread labels, find patterns, draw the map       (computer)
```

## Setup (once)

You need Python 3.10 or newer and VS Code with the Python extension.

Open this folder in VS Code, open a terminal (Terminal > New Terminal), then:

```bash
python -m venv .venv
source .venv/bin/activate        # Mac/Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

When VS Code asks which interpreter to use, pick the one inside `.venv`.

## Step 1, path A: Vali (recommended, no API key)

Vali is a community GeoGuessr tool with a pre-built pool of Street View
locations. It includes capture month, camera resolution (gen 3 vs gen 4),
which way the car was facing, OSM road type, and county.

1. Install the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0).
2. Install Vali:
   ```bash
   dotnet tool install -g vali
   ```
3. Mac/Linux only: tell Vali where to keep its data (the default is a Windows path).
   ```bash
   export VALI_DOWNLOAD_FOLDER=~/vali-data
   ```
   Add that line to `~/.zshrc` so it sticks.
4. Download Kenya's data. When asked which countries, type `KE`.
   ```bash
   vali download
   ```
5. Generate every Kenya location, about 250 m apart, from this project folder:
   ```bash
   vali generate --file vali/kenya-all.json
   ```
   This writes `vali/kenya-all-locations.json`. If Vali says it doesn't know
   `EvenlyByDistanceWithinCountry`, run `dotnet tool update -g vali`. If that
   still fails, change the strategy in `vali/kenya-all.json` to
   `"key": "MaxCountByFixedMinDistance"` and add
   `"treatCountriesAsSingleSubdivision": ["KE"]` next to it.
6. Convert it:
   ```bash
   python step1a_import_vali.py
   ```

## Step 1, path B: Google's official metadata API (instead of path A)

Free, but needs a Google Cloud account with billing turned on, and it can't
tell gen 3 from gen 4 or which way the car faced.

1. In Google Cloud Console: create a project, enable the **Street View Static
   API**, turn on billing, create an API key, and restrict the key to that API.
   Metadata requests cost nothing and use no quota.
2. Copy `.env.example` to `.env` and paste your key.
3. Download `kenya-latest-free.shp.zip` from
   [Geofabrik](https://download.geofabrik.de/africa/kenya.html) into `data/osm/`.
4. Run:
   ```bash
   python step1b_sample_roads.py
   python step1b_fetch_metadata.py
   ```
   The second one takes a while. Ctrl+C is safe; re-run to resume.

## Steps 2 to 4

```bash
python step2_find_drives.py      # prints how many drives / checks you have
python step3_label.py            # the part where you look at cars
python step4_build_map.py        # run any time to see progress
```

**Labeling.** Each check opens in your browser tilted down at the car. Type
the number for the car type (add a note after a space if you want, like
`1 snorkel left side`). `o` reopens the link, `s` skips, `u` undoes your last
answer, `q` quits. Every answer saves immediately, so do it in short sessions.
Biggest drives come first, so a short first session already covers most roads.
`--min-points 10` skips tiny drives; `--drive 2018-04_gen3_000` re-checks one.

**Reviewing.** `python step3b_review.py --browser chrome` steps back through your saved
answers in Street View: Enter keeps one, a key changes it, `-` deletes it, `<` goes back.
Add `--label gen4_nothing` to review just one category.

**Machine-learning fill-in.** `model.py` trains a random forest on your answers (inputs:
location, capture month, camera generation; never the images) and predicts the car on every
panorama you didn't check, with a confidence. `python check_fill.py` tests it with 5-fold
cross-validation over your checked drives and shows how often guesses at each confidence
level are right. The maps have a "Guesses" filter (all / confident / unsure / hide).

**Smart checking.** `python step3_label.py --smart --browser chrome` lets the model pick what
you check next: the drives where it's least sure, weighted by size. It shows its guess; press
`y` if it's right or the correct key if not. It re-trains every 20 answers.

**Progress.** `python progress.py` shows how much of the map you've covered and how many
more checks reach 80%, 90% and 95% of all panoramas, with the labeler command for each.

**Gen 3 / Gen 4 automatically.** A category id with `{gen}` in it, like
`("{gen}_circle_blur", "{gen}: circle blur", ...)`, is one key in the labeler but becomes
`gen3_circle_blur` or `gen4_circle_blur` depending on the drive's camera. `GEN_NAMES` in
config.py sets what each camera is called on the maps. `relabel.py OLD NEW --split-gen`
converts old answers the same way.

**Changing categories later.** `python relabel.py --list` shows every category with its
counts and notes. `python relabel.py OLD NEW` moves answers (add `--note snorkel` to move
only answers with that note). It backs up `labels.csv` first. Add NEW to `CAR_TYPES` before
you run it.

**`data/labels.csv` is the only file holding your work.** Everything else can
be regenerated. It's tracked by git (the rest of `data/` isn't), so commit it.

## What you get (in `output/`)

- `kenya_car_map.html`: open in a browser. One toggleable layer per car type,
  satellite view, click any dot to open that spot in Street View.
- `kenya_cars.geojson`: every point with its label, for QGIS, geojson.io, or
  your own apps.
- `kenya_cars_mma.json`: import into map-making.app to practise or share.
- `summary_by_month.csv`, `summary_by_county.csv`: which cars appear when and
  where. Step 4 also prints how often the capture month alone predicts the car.

## Line map (step 5)

```bash
python step5_line_map.py
```

Draws each car's roads as continuous colored lines instead of dots, poster-style
(`output/kenya_car_lines.png`), plus an interactive version and a GeoJSON. Each
panorama is joined to its nearest same-car neighbours, so lines break where the car
changes or coverage stops. `--no-inferred` greys out drives you didn't check
yourself; `--width 3` makes the PNG lines thicker.

The HTML version sits on OpenStreetMap (or satellite) with Kenya's outline and towns
from Natural Earth, and the lines get wider as you zoom in, like Street View's blue lines.
Both interactive maps use levels of detail: simplified lines for the whole country when
zoomed out, full detail only for the area on screen once you zoom in (see `LEVELS` at the
top of `step5_line_map.py` to change the zoom thresholds). A slider in the panel sets the
line width, and each car type has a "notes" list (from the notes you typed while
labeling, like `limp` or `two antennas`) so you can show or hide those separately. Lines
use a high-contrast palette by default; `--config-colors` uses the
colors from `config.py` instead.

**On real Google Maps:** in Google Cloud Console, enable the **Maps JavaScript API** for
your project (billing must be on), create a key, restrict it to that API, and put it in
`.env` as `GOOGLE_MAPS_API_KEY=...`. Step 5 then also writes
`output/kenya_car_lines_google.html`: your lines on Google Maps, with a checkbox for
Google's own blue coverage layer. Opening it a few times a day stays well inside the free
monthly allowance. The file contains your key, so don't share or upload it.

## Street View badge (Chrome extension)

A small Chrome extension in `extension/`. In Street View on google.com/maps, it shows a
badge at the top saying which car filmed the Kenyan road you're on, from your own labels.

1. `python step6_export_extension.py` (re-run whenever your labels change)
2. Chrome: `chrome://extensions` > turn on Developer mode > Load unpacked > pick `extension/`
3. Open Street View anywhere in Kenya. Alt+K hides/shows the badge, so you can guess first.

After re-running step 6, click the reload arrow on the extension's card. The badge shows
the newest coverage, so it won't change if you browse older dates with "See more dates".

## Camera generation map (no labeling)

```bash
python step5_line_map.py --by-camera
```

Colors every road by camera generation, straight from each panorama's image resolution
in the Vali data: red for Gen 3, blue for Gen 4. No labels or model involved. Writes
`output/<country>_camera_lines*` next to the car maps, with the same zoom levels and controls.

## World map (all your countries on one page)

```bash
python world_map.py
```

After running step 5 in each `<country>-sv-cars` folder, this builds `sv-world-map/` next to
your projects: it opens on the whole world with your countries highlighted; search or click
a country and it flies there and loads that country's layers (car map and/or camera map).
Zoomed out (zoom 8 and below), the world map shows every road as pre-drawn map tiles, the
way Google draws its own coverage layer: nothing is left out, dense cities look dense, and it
stays fast. Tiles are 512 px (sharp on Retina screens). Step 5 draws them into `output/tiles/`
(India: about two minutes, ~15 MB). Zoom in and the interactive lines take over. Trekker /
scout coverage also gets dots when zoomed out, so it's easy to find.
Serve the folder that holds your projects and open `http://localhost:8000/sv-world-map/`
(Google Maps) or `.../sv-world-map/osm.html` (OpenStreetMap).

## Every country: camera generation for the whole world

```bash
caffeinate -i python world_cameras.py fetch     # hours; resumable; keeps the Mac awake
python world_cameras.py build
python world_map.py
```

`fetch` goes country by country: Vali downloads it, the locations are boiled down to a small
file in `../world-sv-cars/data/points/`, and Vali's raw download is deleted before the next
country, so only one country's raw data is on disk at a time. It stops if less than 5 GB is
free. `build` classifies every panorama (Gen 1, Gen 2, Gen 3, Gen 3 badcam, Gen 4, trekker),
draws world map tiles and writes the zoomed-in lines in 1-degree squares. The world map
then opens on this layer: untick everything but Gen 3 (or Gen 4, or badcam...) to see where
it is across the whole world. Badcam shares Gen 3's resolution, so it's decided by country and
year (`BADCAM` at the top of world_cameras.py, editable). Rare coverage isn't skipped: each
country gets a second, finer Vali pass (200-400 m) for trekker coverage and any camera with under
3% of that country's panoramas, and lone panoramas are drawn as dots. Numbers in the panel are
rough road length per camera.

## Other countries

```bash
python new_country.py IN India --spacing 1000
```

Makes a new project folder next to this one (`../india-sv-cars`) with the same code, a
Vali definition for that country, and starter car categories in `config.py`. Your labels
and data stay separate per country. Rename the starter categories before labeling. Use a
bigger `--spacing` for big countries so the maps stay fast (1000 m is a good start for India).
For big countries, one month's "drive" can stretch across several regions, so
`CHECK_REACH_KM` in config.py limits how far along a drive one check counts; the model
predicts the rest. `new_country.py` sets it, and the other distances, from `--spacing`.
To view several countries' Google maps with one server, run `python -m http.server 8000`
from the folder that contains both projects and open
`http://localhost:8000/india-sv-cars/output/india_car_lines_google.html`.

## Tuning (`config.py`)

- `CAR_TYPES`: your categories, keys and colors. Starting set loosely follows
  Plonk It's Kenya page. Don't rename an id after you've used it.
- `DRIVE_GAP_KM`: how far apart same-month points can be and still count as one
  drive. Smaller means more drives and more checks.
- `BIG_DRIVE_POINTS`: drives at least this big get both ends checked too.
- `LABEL_PITCH`, `LABEL_FOV`: camera angle the labeler opens at.

## Notes

- Labels are matched to points by location and capture month, not row number,
  so you can re-run steps 1 and 2 (say, with fresh Vali data) without losing them.
- Street View imagery belongs to Google. The map is built from your own
  observations, like the community guides are. Google's terms don't allow
  using Street View content to train models or build datasets from the
  imagery, or exporting it in bulk, so keep the raw downloads to yourself and
  share the map and findings.
