from pathlib import Path

# --- Constants for visualization ---
EARTH_RADIUS_M = 6371e3

# Core File Paths & Settings
OBJ_FOLDER = "./MESHES/"
TEXTURES_FOLDER = "./TEXTURES/"
TEXTURE_CACHES_FOLDER = "./TEXTURE_CACHES/"
RECORDINGS_FOLDER = "./RECORDINGS/"
DEFAULT_TEXTURE = Path(TEXTURES_FOLDER) / "koyuNAE.tif"
DEFAULT_COASTLINES = Path(OBJ_FOLDER) / "countries10m.obj"
COUNTRY_POINTS_FILE = "country_centroids.npy"
PROVINCE_PATH = Path("../natural_earth_vector/10m_cultural/ne_10m_admin_1_states_provinces.shp")
AREAS_CSV_PATH = Path(OBJ_FOLDER) / "province_areas.csv"

# Rendering & Display
LATLONG_EARTH_RES = 1024
WINDOW_SIZE = (2560, 1440)
FULL_SCREEN = False
FRAMERATE = 25
FRAME_PERIOD = 50  # In live view, ms between frames.
FREE_VIEW_LABEL_PERIOD = 500 # In free-camera mode, ms interval to update labels.
FRAME_COUNTER = True # Display frame counter when recording

# Recording
RECORD = False
REC_FILE = "recording.mp4"
COMPRESSION_AMOUNT = 8  # 1=most compression, 10=least

# Trajectory & Vehicle
NUMBER_OF_FRAMES = 600
JUST_DRAW = True
VEHICLE_COLOR = "yellow"
VEHICLE_SIZE_M = 1.1
ALT_MULTIPLIER = 2
PATH_POINT_PERIODS = 4
TRAJ_WIDTH = 2
MILESTONE_COLOR = "green"
MILESTONE_FONT = 17
SIGNAL_WIDTH_MULTI = 1
FREE_CAM = True
CAM_DIR = (EARTH_RADIUS_M * 0.024 * 8, EARTH_RADIUS_M * 0.07 * 8, EARTH_RADIUS_M * 0.06 * 8)

# Labels (Country)
COUNTRY_LABEL_FONT = 17
COUNTRY_LABEL_COLOR = "white"
COUNTRY_LABEL_PERIOD = 3
LABEL_BLIND_DIST = 3 * EARTH_RADIUS_M
LABEL_ABR_DIST = 2 * EARTH_RADIUS_M
LABEL_ADD_REMOVE_OP = 0.3
LABEL_VIS_MULTIPLIER = 0.8
LABEL_ABR_MULTIPLIER = 0.5

# Labels (Province/City)
TOP_PROVINCES = 2000
PROVINCE_LABEL_PERIOD = 7
PROVINCE_COLOR = '#fc5f47'
PROVINCE_BACK_OPACITY = 0.55
MIN_PROVINCE_FONT = 9
MAX_PROVINCE_FONT = 27
PROVINCE_SEARCH_RADIUS = EARTH_RADIUS_M * 0.5
PROVINCE_DIST_SURFACE_MULTIPLIER = 0.3
PROVINCE_MIN_SHOW = 0.12 * EARTH_RADIUS_M
PROVINCE_MAX_SHOW = 1.2 * EARTH_RADIUS_M
PROVINCE_FONT_DIVIDER = 0.9
AREA_ROOT = 0.5

# Labels (On-screen Info)
BASE_DESIBEL_FONT = 14
SHIFT_INFO = 0.031

# Vehicle & Station Labels
LABEL_SIZE_M = 0.9
LABEL_OFFSET_MULTIPLIER = 1
STATION_COLOR = "blue"
STATION_MULTI = 1.1

# Overlays (Borders & Coastlines)
COASTLINE_COLOR = '#d4b75a'
COASTLINE_WIDTH = 4
COUNTRY_MESH = "province_internal_lines.obj"
COUNTRY_MESH_WIDTH = 1.8
COUNTRY_MESH_COLOR = "#ff903b"
MAX_DIST_PROVINCES = 2.2 * EARTH_RADIUS_M

# Ground projection line
PROJ_LINE_COLOR = 'r'
PROJ_LINE_WIDTH = 3
LINE_PERIOD = 10

# Station Signal Strength Colors
COLORS_NUM_STATIONS = {
    0: 'gray',
    1: 'red',
    2: 'yellow',
    3: 'green',
    4: 'blue'
}
DECIBEL_COLORMAP_DICT = {
    6: '#808080',  # Gray
    12: '#FF0000',  # Red
    20: '#FFA500',  # Orange
    30: '#FFFF00',  # Yellow
    40: '#00FF00',  # Green
    100: '#0000FF'  # Blue
}
