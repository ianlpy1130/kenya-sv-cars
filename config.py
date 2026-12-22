"""Everything you'd want to tweak lives here."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- shared tables
POINTS_CSV = DATA / "points.csv"                  # step 1 output (either path)
POINTS_WITH_DRIVES_CSV = DATA / "points_with_drives.csv"
DRIVES_CSV = DATA / "drives.csv"
LABELS_CSV = DATA / "labels.csv"                  # YOUR observations. Back this up.

# ---------------------------------------------------------------- car types
# key you type in the labeler -> (label id, description, map color)
# Keys can be digits or letters, but not o, s, u, q, y or . (labeler commands),
# and not - or < (review-tool commands). labels.csv stores the label id, so
# don't rename an id after you've used it unless you also move the answers
# with relabel.py. Every key needs its OWN id: two keys sharing one id get
# saved as the same car and can't be told apart later.
#
# Car types are for different cars. Something you can see on some panoramas
# of a car but not others (a snorkel, a mirror) works better as a note, e.g.
# type "4 snorkel": the model can predict the car, but not what's visible.
CAR_TYPES = {
    # ---- Gen 4
    "1": ("gen4_antenna_front",  "Gen 4: antenna in front",                 "#1f78b4"),
    "3": ("gen4_pickup_front",   "Gen 4: front of a pickup truck visible",  "#33a02c"),
    "4": ("gen4_nothing",        "Gen 4: nothing visible",                  "#cab2d6"),   # note "snorkel" if one shows
    "5": ("gen4_rack_mirrors",   "Gen 4: roof rack + side mirrors",         "#6a3d9a"),
    "6": ("gen4_truck_snorkel",  "Gen 4: truck + snorkel",                  "#1399f8"),
    # ---- Gen 3
    "7": ("gen3_rack_mirror_snorkel", "Gen 3: roof rack + snorkel",         "#e31a1c"),   # note "no mirror" if none
    "8": ("gen3_rack",           "Gen 3: roof rack + mirror",               "#fb9a99"),
    "9": ("gen3_white_park",     "Gen 3: white pickup",                     "#ff7f00"),
    "a": ("gen3_greybrown_big_snorkel", "Gen 3: grey-brown, big snorkel (Aberdare)", "#b15928"),
    "r": ("gen3_rubber_bands",   "Gen 3: roof rack with rubber bands",      "#ffd92f"),
    "t": ("gen3_silver_rails",   "Gen 3: silver rails at the corners (Tsavo)", "#e7298a"),
    # ---- anything else
    "k": ("trekker",             "Trekker / not a car",                     "#636363"),
    "x": ("other",               "Something else (add a note)",             "#111111"),
}
UNLABELED_COLOR = "#bdbdbd"

# ---------------------------------------------------------------- step 2: drives
# Points with the same capture month (and camera resolution, if known) that
# are within DRIVE_GAP_KM of each other get chained into one "drive".
DRIVE_GAP_KM = 4.0         # roughly 5-8x your point spacing
SPLIT_BY_RESOLUTION = True   # gen 3 and gen 4 from the same month -> different drives
# Drives with at least this many points get 3 checks (middle + both ends)
# instead of 1, to catch a car change inside one drive.
BIG_DRIVE_POINTS = 150

# ---------------------------------------------------------------- step 3: labeling
LABEL_MATCH_M = 150          # a label "belongs" to points within this distance
# Street View opens tilted down toward the car. heading comes from Vali's
# DrivingDirectionAngle (front of the car) when available.
LABEL_PITCH = -60            # -90 = straight down, 0 = horizon
LABEL_FOV = 100              # 10 (zoomed in) to 100 (wide)

# ---------------------------------------------------------------- step 4: map
MAP_THIN_M = 400             # one dot per ~400 m cell on the HTML map (keeps it fast)
MMA_THIN_M = 1000            # spacing for the map-making.app export

# ---------------------------------------------------------------- path A: Vali
VALI_LOCATIONS_JSON = ROOT / "vali" / "kenya-all-locations.json"

# ---------------------------------------------------------------- path B: official API
# Geofabrik "free shapefile" for Kenya. Either the .zip or the unzipped roads .shp.
OSM_ROADS = DATA / "osm" / "kenya-latest-free.shp.zip"
ROAD_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    # add "unclassified", "residential", "track" for a much bigger (slower) run
]
SAMPLE_SPACING_M = 500
SAMPLE_POINTS_CSV = DATA / "sample_points.csv"
API_RAW_CSV = DATA / "api_raw.csv"
API_RADIUS_M = 50
API_WORKERS = 16
