# earth_tools.py
import numpy as np
import pyvista as pv
from PIL import Image
from pathlib import Path

import config
from visualizer import TrajectoryVisualizer

def great_circle_path(start_lat, start_lon, end_lat, end_lon, num_points, radius=config.EARTH_RADIUS_M, max_altitude_m=1000):
    """
    Calculates a great-circle path between two points on a sphere.
    This is a standalone utility function.
    """
    u = np.array(TrajectoryVisualizer.spherical_to_cartesian(start_lat, start_lon, 0, radius=1.0))
    v = np.array(TrajectoryVisualizer.spherical_to_cartesian(end_lat, end_lon, 0, radius=1.0))
    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)
    omega = np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))

    lats, lons, alts = [], [], []
    ts = np.linspace(0, 1, num_points)
    altitude_profile = max_altitude_m * np.sin(np.linspace(0, np.pi, num_points))

    for t, alt in zip(ts, altitude_profile):
        if np.isclose(omega, 0):
            w = u
        else:
            w = (np.sin((1 - t) * omega) / np.sin(omega)) * u + \
                (np.sin(t * omega) / np.sin(omega)) * v
        w /= np.linalg.norm(w)

        x, y, z = w * (radius + alt)
        lon = np.arctan2(y, x)
        hyp = np.sqrt(x ** 2 + y ** 2)
        lat = np.arctan2(z, hyp)

        lats.append(np.rad2deg(lat))
        lons.append(np.rad2deg(lon))
        alts.append(alt)

    return np.array(lats), np.array(lons), np.array(alts)


class EarthTools:
    """
    Manages resources and data generation for the earth trajectory visualization.
    It loads heavy resources (textures, meshes) only once.
    """

    def __init__(self, texture_file=config.DEFAULT_TEXTURE, coastlines_file=config.DEFAULT_COASTLINES):
        """Initializes the toolset by loading resources."""
        print("Initializing EarthTools: Loading texture and coastlines...")
        self.texture_file = texture_file
        self.coastlines_file = coastlines_file
        self.texture_cache_folder = Path(config.TEXTURE_CACHES_FOLDER)

        self.earth_texture = self._load_texture()
        self.coastlines_mesh = self._load_coastlines()

        self.lats = None
        self.lons = None
        self.alts = None
        self.station_data = None
        self.milestones = None
        
        print("EarthTools initialized successfully.")

    def _load_texture(self):
        """Loads the Earth texture, using a NumPy cache for speed."""
        Image.MAX_IMAGE_PIXELS = None
        cache_path = self.texture_cache_folder / self.texture_file.with_suffix(".npy").name
        self.texture_cache_folder.mkdir(parents=True, exist_ok=True)

        if cache_path.exists():
            print(f"Loading texture from cache: {cache_path}")
            texture_data = np.load(cache_path)
        else:
            print(f"Loading texture from image file: {self.texture_file}")
            if not self.texture_file.exists():
                print(f"ERROR: Texture file not found at {self.texture_file}")
                return None
            with Image.open(self.texture_file) as img:
                texture_data = np.array(img)
            np.save(cache_path, texture_data)
            print(f"Saved texture to cache: {cache_path}")

        return pv.Texture(texture_data)

    def _load_coastlines(self):
        """Loads the coastlines mesh."""
        if self.coastlines_file.exists():
            print(f"Loading coastlines from: {self.coastlines_file}")
            return pv.read(self.coastlines_file)
        else:
            print(f"WARNING: Coastlines file not found at {self.coastlines_file}")
            return None

    def generate_trajectory_data(self, start_lat, start_lon, end_lat, end_lon, num_points=750, max_altitude_m=120000):
        """Generates a great-circle trajectory and stores it in the instance."""
        print(f"Generating trajectory from ({start_lat}, {start_lon}) to ({end_lat}, {end_lon})")
        self.lats, self.lons, self.alts = great_circle_path(
            start_lat, start_lon, end_lat, end_lon,
            num_points, max_altitude_m=max_altitude_m
        )

    def generate_station_data(self, num_stations=5, desibel_multiplier=20000):
        """Generates randomized station data based on the current trajectory."""
        if self.lats is None:
            print("Error: Generate trajectory data first.")
            return

        num_points = len(self.lats)
        station_names = [f"Base {i + 1}" for i in range(num_stations)]
        anchor_idx = np.random.randint(0, num_points, size=num_stations)
        station_lats = self.lats[anchor_idx] + np.random.uniform(-1.5, 1.5, size=num_stations)
        station_lons = self.lons[anchor_idx] + np.random.uniform(-1.5, 1.5, size=num_stations)
        stations = np.column_stack([station_lats, station_lons])

        def haversine(lat1, lon1, lat2, lon2):
            R = config.EARTH_RADIUS_M
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
            return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        distances = np.zeros((num_points, num_stations))
        for i, (slat, slon) in enumerate(stations):
            distances[:, i] = haversine(self.lats, self.lons, slat, slon)
        strength = np.clip(100 * (1 - distances / desibel_multiplier), 0, 100)
        self.station_data = [stations, station_names, strength]
        self.milestones = [(num_points // 10, "Takeoff"), (num_points // 2, "Apex")]
        print("Generated new station data and milestones.")