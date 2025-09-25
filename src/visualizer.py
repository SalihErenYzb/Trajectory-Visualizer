import math
import time
from collections import deque
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyvista as pv
import unicodedata2
from matplotlib.colors import hex2color
from pyvista import examples
from scipy.spatial import KDTree

import config


class TrajectoryVisualizer:
    """
    A class to create and manage a 3D Earth trajectory visualization.
    """

    def __init__(self, **kwargs):
        """
        Initializes the visualizer.

        Args:
            **kwargs: Configuration overrides. See config.py for options.
        """
        self.config = {}
        for key, value in config.__dict__.items():
            if not key.startswith('__'):
                self.config[key] = value
        self.config.update(kwargs)

        # --- Internal State ---
        self.plotter = None
        self.frame_counter = None
        self.labels = []
        self.centroids = np.load(
            self.config['OBJ_FOLDER'] + self.config['COUNTRY_POINTS_FILE'],
            allow_pickle=True
        )
        self.city_set = set()
        self.city_label_map = {}
        self.city_country_map = {}
        self.city_positions = {}
        self.city_importance_m = {}
        self.abr_name = {}
        self.name_abr = {}
        self.city_kdtree = None
        self.city_names_in_kdtree_order = []
        self.country_mesh = None
        self.country_actor = None
        self.city_kdtree_rest = None
        self.city_names_rest_order = []
        self.city_positions_rest = {}
        self.city_label_dynamic = {}
        self.top_rank = 0.0

        self.city_df, self.city_df_rest = self._load_and_prepare_cities(
            self.config['PROVINCE_PATH']
        )

    @staticmethod
    def get_interpolated_color(db_value, colormap_dict):
        """Calculates an interpolated color for a given decibel value."""
        sorted_levels = sorted(colormap_dict.keys())

        if db_value <= sorted_levels[0]:
            return hex2color(colormap_dict[sorted_levels[0]])
        if db_value >= sorted_levels[-1]:
            return hex2color(colormap_dict[sorted_levels[-1]])

        lower_db, upper_db = 0, 0
        for i in range(len(sorted_levels) - 1):
            if sorted_levels[i] <= db_value < sorted_levels[i + 1]:
                lower_db = sorted_levels[i]
                upper_db = sorted_levels[i + 1]
                break

        lower_color_rgb = np.array(hex2color(colormap_dict[lower_db]))
        upper_color_rgb = np.array(hex2color(colormap_dict[upper_db]))

        range_db = upper_db - lower_db
        if range_db == 0:
            return tuple(lower_color_rgb)

        alpha = (db_value - lower_db) / range_db
        interpolated_color = lower_color_rgb * (1 - alpha) + upper_color_rgb * alpha
        return tuple(interpolated_color)

    @staticmethod
    def _sphere_with_texture_map(radius=1.0, lat_resolution=100, lon_resolution=100):
        """Creates a sphere mesh with texture coordinates."""
        theta, phi = np.mgrid[0: np.pi: lat_resolution * 1j, 0: 2 * np.pi: lon_resolution * 1j]
        x = -radius * np.sin(theta) * np.cos(phi)
        y = -radius * np.sin(theta) * np.sin(phi)
        z = radius * np.cos(theta)
        sphere = pv.StructuredGrid(x, y, z)
        texture_coords = np.empty((sphere.n_points, 2))
        texture_coords[:, 0] = phi.ravel('F') / phi.max()
        texture_coords[:, 1] = theta[::-1, :].ravel('F') / theta.max()
        sphere.active_texture_coordinates = texture_coords
        return sphere.extract_surface(pass_pointid=False, pass_cellid=False)

    @staticmethod
    def spherical_to_cartesian(lat, lon, alt, radius):
        """Converts spherical coordinates to Cartesian."""
        lat_rad = np.deg2rad(lat)
        lon_rad = np.deg2rad(lon)
        r_total = radius + alt
        x = r_total * np.cos(lat_rad) * np.cos(lon_rad)
        y = r_total * np.cos(lat_rad) * np.sin(lon_rad)
        z = r_total * np.sin(lat_rad)
        return x, y, z

    def _load_country_meshes(self):
        print("Loading country meshes...")
        self.country_mesh = pv.read(self.config['OBJ_FOLDER'] + self.config['COUNTRY_MESH'])
        self.country_actor = self.plotter.add_mesh(self.country_mesh,
                                                  line_width=self.config['COUNTRY_MESH_WIDTH'],
                                                  color=self.config['COUNTRY_MESH_COLOR'],
                                                  opacity=0.8)
        self.country_actor.SetVisibility(False)

    def _update_visible_countries(self):
        """Toggles visibility of province borders based on camera distance."""
        max_dist = self.config['MAX_DIST_PROVINCES']
        if np.linalg.norm(self.plotter.camera.position) < max_dist:
            self.country_actor.SetVisibility(True)
        else:
            self.country_actor.SetVisibility(False)

    @staticmethod
    def _normalize_str_col(s):
        return s.astype(str).apply(lambda x: unicodedata2.normalize("NFC", x))

    @staticmethod
    def _ascii_fold(s):
        return s.astype(str).apply(lambda x: unicodedata2.normalize("NFKD", x)
                                  .encode("ascii", "ignore").decode("ascii").lower())

    def _load_and_prepare_cities(self, shp_path):
        """Loads and processes province/city data for labeling."""
        gdf = gpd.read_file(shp_path, encoding="utf-8")
        for col in ["admin", "name"]:
            if col in gdf.columns:
                gdf[col] = self._normalize_str_col(gdf[col])

        areas = pd.read_csv(self.config['AREAS_CSV_PATH'], encoding="utf-8-sig")
        for col in ["admin", "name"]:
            if col in areas.columns:
                areas[col] = self._normalize_str_col(areas[col])

        areas["name_fold"] = self._ascii_fold(areas["name"])
        gdf["name_fold"] = self._ascii_fold(gdf["name"])

        merged = gdf.merge(areas[["admin", "name", "area_km2", "name_fold"]],
                           on=["admin", "name"], how="left")

        missing_mask = merged["area_km2"].isna()
        if missing_mask.any():
            fallback = gdf[missing_mask].merge(
                areas[["admin", "name", "area_km2", "name_fold"]],
                left_on=["admin", "name_fold"],
                right_on=["admin", "name_fold"],
                how="left",
                suffixes=("", "_areas")
            )
            merged.loc[missing_mask, "area_km2"] = fallback["area_km2"].values

        merged["area_km2"] = merged["area_km2"].fillna(0)
        best_cities = merged.nlargest(self.config['TOP_PROVINCES'], "area_km2")
        turkiye_cities = merged.loc[
            merged["admin"].fillna("").str.lower().str.contains("turkey|türkiye")
        ]
        top_cities = pd.concat([best_cities, turkiye_cities]).drop_duplicates("name")
        rest_cities = merged[~merged["name"].isin(top_cities["name"])]

        return top_cities, rest_cities

    def _create_city_labels(self):
        """Pre-creates label actors for major cities/provinces."""
        for _, row in self.city_df.iterrows():
            lat, lon = row['latitude'], row['longitude']
            name = row['name_tr']
            x, y, z = self.spherical_to_cartesian(lat, lon, alt=800, radius=self.config['EARTH_RADIUS_M'])
            pos = np.array([x, y, z])

            label = pv.Label(text=name, position=(x, y, z))
            label.prop.font_size = 10
            label.prop.justification_vertical = "center"
            label.prop.justification_horizontal = "center"
            label.prop.color = self.config['PROVINCE_COLOR']
            label.prop.background_color = 'black'
            label.prop.background_opacity = self.config['PROVINCE_BACK_OPACITY']
            label.prop.opacity = 1.0
            label.SetVisibility(False)
            self.plotter.add_actor(label)

            self.city_label_map[name] = label
            self.city_country_map[name] = row['admin']
            self.city_positions[name] = pos
            self.city_importance_m[name] = min(row['area_km2'] / 10000, 50)

        for key in self.city_importance_m.keys():
            self.city_importance_m[key] **= self.config['AREA_ROOT']
            self.top_rank = max(self.top_rank, self.city_importance_m[key])

        city_points = np.array(list(self.city_positions.values()))
        self.city_names_in_kdtree_order = list(self.city_positions.keys())
        self.city_kdtree = KDTree(city_points)

        # ---- Build KD-tree for the rest of the cities for dynamic loading ----
        city_points_rest = []
        # Ensure 'name_tr' column exists or fall back to 'name'
        name_col = 'name_tr' if 'name_tr' in self.city_df_rest.columns else 'name'
        
        for _, row in self.city_df_rest.iterrows():
            lat, lon = row['latitude'], row['longitude']
            x, y, z = self.spherical_to_cartesian(lat, lon, alt=800, radius=self.config['EARTH_RADIUS_M'])
            name = row[name_col]
            self.city_positions_rest[name] = np.array([x, y, z])
            city_points_rest.append(self.city_positions_rest[name])
        
        if city_points_rest:
            self.city_names_rest_order = list(self.city_positions_rest.keys())
            self.city_kdtree_rest = KDTree(np.array(city_points_rest))


    def _city_opacity_manager(self):
        """Manages the visibility and font size of city labels based on camera position."""
        if self.city_kdtree is None:
            return

        cam = self.plotter.camera
        cam_pos = np.array(cam.position)
        dist_from_center = np.linalg.norm(cam_pos)
        dist_to_surface = dist_from_center - self.config['EARTH_RADIUS_M']

        self._update_visible_countries()

        search_radius = self.config['PROVINCE_SEARCH_RADIUS']
        nearby_indices = self.city_kdtree.query_ball_point(np.array(cam.focal_point), r=search_radius)
        visible_cities_now = set()

        if dist_from_center > self.config['EARTH_RADIUS_M']:
            term = (dist_to_surface * self.config['PROVINCE_DIST_SURFACE_MULTIPLIER'] + self.config['EARTH_RADIUS_M'])**2 - self.config['EARTH_RADIUS_M']**2
            length_of_pov = math.sqrt(max(0, term))
            angle = np.arcsin(length_of_pov / dist_from_center)
        else:
            angle = np.pi

        min_font_rank, max_font_rank = 0.0, self.top_rank
        min_vis_dist, max_vis_dist = self.config['PROVINCE_MIN_SHOW'], self.config['PROVINCE_MAX_SHOW']

        def rank_to_threshold(rank):
            alpha = min(1, (rank - min_font_rank) / (max_font_rank - min_font_rank))
            return min_vis_dist + alpha * (max_vis_dist - min_vis_dist)

        for idx in nearby_indices:
            cname = self.city_names_in_kdtree_order[idx]
            city_pos = self.city_positions[cname]

            tmp = np.dot(cam_pos, city_pos) / (dist_from_center * self.config['EARTH_RADIUS_M'])
            label_angle = np.arccos(np.clip(tmp, -1.0, 1.0))

            if label_angle > angle:
                continue

            dist_to_city = np.linalg.norm(city_pos - cam_pos)
            threshold = rank_to_threshold(self.city_importance_m[cname])
            if dist_to_city < threshold:
                visible_cities_now.add(cname)

        cities_to_hide = self.city_set - visible_cities_now
        cities_to_show = visible_cities_now - self.city_set

        for cname in visible_cities_now:
            our_dist = np.linalg.norm(cam.position - self.city_positions[cname])
            font_size = int((self.city_importance_m[cname]) * (((self.config['EARTH_RADIUS_M'] / our_dist)) / self.config['PROVINCE_FONT_DIVIDER']))
            self.city_label_map[cname].prop.font_size = max(self.config['MIN_PROVINCE_FONT'], min(self.config['MAX_PROVINCE_FONT'], font_size))

        for cname in cities_to_hide:
            self.city_label_map[cname].SetVisibility(False)

        for cname in cities_to_show:
            our_dist = np.linalg.norm(cam.position - self.city_positions[cname])
            font_size = int((self.city_importance_m[cname]) * (((self.config['EARTH_RADIUS_M'] / our_dist)) / self.config['PROVINCE_FONT_DIVIDER']))
            self.city_label_map[cname].prop.font_size = max(self.config['MIN_PROVINCE_FONT'], min(self.config['MAX_PROVINCE_FONT'], font_size))
            self.city_label_map[cname].SetVisibility(True)

        self.city_set = visible_cities_now
        

        # SUBTLE BUG HERE TO BE FIXED
        # --- Dynamic close-up city labels ---
        # if self.city_kdtree_rest:
        #     cam_pos = np.array(self.plotter.camera.position)
        #     nearby_indices = self.city_kdtree_rest.query_ball_point(cam_pos, r=self.config['EARTH_RADIUS_M'] * 0.04)

        #     city_candidates = []
        #     for idx in nearby_indices:
        #         cname = self.city_names_rest_order[idx]
        #         city_pos = self.city_positions_rest[cname]
        #         dist_to_cam = np.linalg.norm(city_pos - cam_pos)
        #         city_candidates.append((dist_to_cam, cname, city_pos))

        #     city_candidates.sort(key=lambda x: x[0])

        #     # Add up to 10 closest cities
        #     for dist, cname, city_pos in city_candidates[:10]:
        #         print(city_pos)
        #         # if cname not in self.city_label_dynamic:
        #         #     label = pv.Label(text=cname, position=tuple(city_pos))
        #         #     label.prop.font_size = 14
        #         #     label.prop.color = self.config['PROVINCE_COLOR']
        #         #     label.prop.background_opacity = self.config['PROVINCE_BACK_OPACITY']
        #         #     self.plotter.add_actor(label)
        #         #     self.city_label_dynamic[cname] = label
            
        #     # Remove cities that are too far or exceed the 10 closest
        #     current_labels_with_dist = [
        #         (np.linalg.norm(lbl.position - cam_pos), cname)
        #         for cname, lbl in self.city_label_dynamic.items()
        #     ]
        #     current_labels_with_dist.sort(key=lambda x: x[0])

        #     labels_to_remove = set()
        #     # Keep only the 10 closest
        #     for _, cname in current_labels_with_dist[10:]:
        #         labels_to_remove.add(cname)

        #     # Additionally, remove any of the closest 10 that are too far
        #     # The 0.06 value is from the original code.
        #     for dist, cname in current_labels_with_dist[:10]:
        #         if dist > self.config['EARTH_RADIUS_M'] * 0.06:
        #             labels_to_remove.add(cname)

        #     for cname in labels_to_remove:
        #         if cname in self.city_label_dynamic:
        #             self.plotter.remove_actor(self.city_label_dynamic[cname])
        #             del self.city_label_dynamic[cname]

    def _label_manager(self):
        """Manages fading and abbreviation of country labels."""
        cam_pos = self.plotter.camera.position
        cam_vec_len = np.linalg.norm(cam_pos)
        
        if cam_vec_len == 0: return

        term = cam_vec_len ** 2 - self.config['EARTH_RADIUS_M'] ** 2
        length_of_pov = math.sqrt(max(0, term))
        angle = np.arcsin(length_of_pov / cam_vec_len)
        
        blind = cam_vec_len > self.config['LABEL_BLIND_DIST']
        abr = cam_vec_len > self.config['LABEL_ABR_DIST']
        
        for label in self.labels:
            if blind:
                label.prop.opacity = max(label.prop.opacity - self.config['LABEL_ADD_REMOVE_OP'], 0.0)
                continue

            tmp = np.dot(np.array(cam_pos), np.array(label.position)) / (cam_vec_len * self.config['EARTH_RADIUS_M'])
            label_angle = np.arccos(np.clip(tmp, -1.0, 1.0))
            
            use_abr = abr or label_angle > angle * self.config['LABEL_ABR_MULTIPLIER']
            full_name = self.abr_name.get(label.input, label.input)
            
            new_name = self.name_abr.get(full_name) if use_abr else full_name
            label.input = new_name

            if label_angle < angle * self.config['LABEL_VIS_MULTIPLIER']:
                label.prop.opacity = min(label.prop.opacity + self.config['LABEL_ADD_REMOVE_OP'], 1.0)
            else:
                label.prop.opacity = max(label.prop.opacity - self.config['LABEL_ADD_REMOVE_OP'], 0.0)
                
    def _enforce_focal_on_surface(self, step):
        """Keeps the camera focal point on the Earth's surface for better navigation."""
        camera = self.plotter.camera
        cam_pos = np.array(camera.position, dtype=float)
        fp = np.array(camera.focal_point, dtype=float)
        direction = fp - cam_pos
        norm_dir = np.linalg.norm(direction)

        if norm_dir < 1e-12:
            return

        direction /= norm_dir
        
        radius = self.config['EARTH_RADIUS_M']
        dot = np.dot(cam_pos, direction)
        c = np.dot(cam_pos, cam_pos) - radius ** 2
        disc = dot ** 2 - c

        new_fp = None
        if disc >= 0:
            t1 = -dot + np.sqrt(disc)
            t2 = -dot - np.sqrt(disc)
            t_candidates = [t for t in (t1, t2) if t > 0]
            if t_candidates:
                t = min(t_candidates)
                new_fp = cam_pos + t * direction

        if new_fp is None:
            r = np.linalg.norm(fp)
            new_fp = fp / r * radius if r > 0 else np.array([radius, 0, 0])

        camera.focal_point = tuple(new_fp)

        if step % self.config['COUNTRY_LABEL_PERIOD'] == 0:
            self._label_manager()
        if step % self.config['PROVINCE_LABEL_PERIOD'] == 0:
            self._city_opacity_manager()
            
        self.plotter.render()
        self.plotter.add_timer_event(
            max_steps=1, duration=self.config['FREE_VIEW_LABEL_PERIOD'],
            callback=self._enforce_focal_on_surface
        )

    def run(self, lat_array, lon_array, alt_array, texture_obj, coastlines_mesh, stat_data, milestones):
        """
        Main method to set up and run the visualization.
        """
        stations, station_names, station_strength_data = stat_data
        
        self.plotter = pv.Plotter(window_size=self.config['WINDOW_SIZE'], 
                                  off_screen=self.config['RECORD'], 
                                  title="3D Earth Trajectory Visualizer")
        self.plotter.iren.initialize()
        self.plotter.background_color = 'black'
        self.plotter.camera.SetClippingRange(0.01, 1e10)

        self._create_city_labels()
        self._load_country_meshes()

        stations = np.asarray(stations)
        for i in range(len(stations)):
            lat, lon = stations[i]
            x, y, z = self.spherical_to_cartesian(lat, lon, alt=800.0, radius=self.config['EARTH_RADIUS_M'])
            label = pv.Label(text=station_names[i], position=(x, y, z))
            label.prop.font_size = int(15 * self.config['STATION_MULTI'])
            label.prop.color = self.config['STATION_COLOR']
            label.prop.background_opacity = 0.0
            label.prop.justification_horizontal = "center"
            label.prop.justification_vertical = "center"
            self.plotter.add_actor(label)

        if self.config['RECORD']:
            rec_path = Path(self.config['RECORDINGS_FOLDER']) / self.config['REC_FILE']
            rec_path.parent.mkdir(exist_ok=True)
            self.plotter.open_movie(str(rec_path),
                                   framerate=self.config['FRAMERATE'],
                                   quality=self.config['COMPRESSION_AMOUNT'])

        print("Creating Earth mesh...")
        earth = self._sphere_with_texture_map(radius=self.config['EARTH_RADIUS_M'],
                                              lat_resolution=self.config['LATLONG_EARTH_RES'],
                                              lon_resolution=self.config['LATLONG_EARTH_RES'])
        if texture_obj:
            self.plotter.add_mesh(earth, texture=texture_obj, smooth_shading=True)
        else:
            self.plotter.add_mesh(earth, color='grey', smooth_shading=False)

        if coastlines_mesh is not None:
            print("Adding coastlines mesh...")
            self.plotter.add_mesh(coastlines_mesh, color=self.config['COASTLINE_COLOR'],
                                  line_width=self.config['COASTLINE_WIDTH'])
        else:
            print("WARNING: Coastlines mesh not loaded.")

        for name, lat, lon, name_eng, abr in self.centroids:
            if name in ("Dhekelia Kantonu",): continue
            if name == "Kuzey Kıbrıs Türk Cumhuriyeti": name = "KKTC"
            
            x, y, z = self.spherical_to_cartesian(lat, lon, alt=500, radius=self.config['EARTH_RADIUS_M'])
            
            self.abr_name[abr] = name
            self.abr_name[name] = name
            self.name_abr[name] = abr
            self.name_abr[abr] = abr
            
            label = pv.Label(text=name, position=(x, y, z))
            label.prop.font_size = self.config['COUNTRY_LABEL_FONT']
            label.prop.bold = True
            label.prop.justification_horizontal = "center"
            label.prop.background_opacity = 0.0
            label.prop.color = self.config['COUNTRY_LABEL_COLOR']
            
            if name.lower() in ["turkey", "türkiye"]:
                label.prop.font_size = 20
                label.prop.color = '#850516'
            
            self.plotter.add_actor(label)
            self.labels.append(label)

        vehicle = examples.load_airplane()
        vehicle.points -= vehicle.center
        vehicle_actor = self.plotter.add_mesh(vehicle, color=self.config['VEHICLE_COLOR'])
        vehicle_actor.SetScale(5)
        
        traj_x, traj_y, traj_z = self.spherical_to_cartesian(lat_array, lon_array, 
                                                             alt_array * self.config['ALT_MULTIPLIER'], 
                                                             self.config['EARTH_RADIUS_M'])
        trajectory_points = np.vstack((traj_x, traj_y, traj_z)).T
        
        num_frames = self.config['NUMBER_OF_FRAMES']
        animation = self.OrbitAnimation(self, trajectory_points, vehicle_actor, vehicle.points.copy(), vehicle, 
                                        num_frames, stations, station_names, station_strength_data, milestones)
        
        if self.config['JUST_DRAW']:
            animation.draw_full_orbit()
        else:
            if self.config['RECORD']:
                if self.config['FRAME_COUNTER']:
                    self.frame_counter = self.plotter.add_text("0", position='upper_left', color='white', font_size=14)
                for step in range(num_frames):
                    animation.update_frame(step)
                    if step % 5 == 0:
                        print(f"  ... Rendered frame {step + 1} of {num_frames}")
            else:
                animation.update_frame(0)

        print("Starting visualization. Close the window to proceed...")
        self.plotter.show(full_screen=self.config['FULL_SCREEN'])
        self.plotter.close()

    class OrbitAnimation:
        """
        Manages the frame-by-frame animation of the vehicle and related elements.
        """
        def __init__(self, visualizer, orbit_points, vehicle_actor, orig_vehicle_points, vehicle_mesh, 
                     num_frames, stations, station_names, station_strength_data, milestones):
            self.vis = visualizer
            self.plotter = self.vis.plotter
            self.config = self.vis.config
            self.orbit = orbit_points
            self.vehicle_actor = vehicle_actor
            self.orig_points = orig_vehicle_points
            self.vehiclem = vehicle_mesh
            self.num_frames = num_frames
            
            self.decibel_colormap = self.config['DECIBEL_COLORMAP_DICT']
            self.min_visible_db = sorted(self.decibel_colormap.keys())[0]
            self.min_connection_db = sorted(self.decibel_colormap.keys())[1]

            self.station_names = station_names
            stations_latlon = np.asarray(stations)
            self.n_stations = stations_latlon.shape[0]
            
            self.station_positions = np.array([
                self.vis.spherical_to_cartesian(lat, lon, alt=800.0, radius=self.config['EARTH_RADIUS_M'])
                for lat, lon in stations_latlon
            ])

            self._prepare_interpolated_data(station_strength_data)
            self._setup_actors(milestones)

        def _prepare_interpolated_data(self, station_strength_data):
            """Pre-interpolates trajectory and signal data for smooth animation."""
            norm = np.linalg.norm(self.orbit, axis=1, keepdims=True)
            self.projection_points = self.orbit / norm * self.config['EARTH_RADIUS_M'] * 1.00005
            
            orig_len = self.orbit.shape[0]
            x_old = np.linspace(0, orig_len - 1, orig_len)
            x_new = np.linspace(0, orig_len - 1, self.num_frames)

            self.orbit_interp = np.vstack([np.interp(x_new, x_old, self.orbit[:, i]) for i in range(3)]).T
            self.projection_interp = np.vstack([np.interp(x_new, x_old, self.projection_points[:, i]) for i in range(3)]).T

            station_strength_orig = station_strength_data[:, :self.n_stations]
            self.station_strength_interp_float = np.vstack([
                np.interp(x_new, x_old, station_strength_orig[:, i]) for i in range(self.n_stations)
            ]).T

            self.step_colors = []
            for step in range(self.num_frames):
                colors = [
                    self.vis.get_interpolated_color(self.station_strength_interp_float[step, i], self.decibel_colormap)
                    if self.station_strength_interp_float[step, i] > self.min_visible_db else (0,0,0)
                    for i in range(self.n_stations)
                ]
                self.step_colors.append(colors)

        def _setup_actors(self, milestones):
            """Initializes all PyVista actors for the animation."""
            self.label = pv.Label("Vehicle")
            self.label.prop.color = "white"
            self.label.prop.background_color = "black"
            self.label.prop.background_opacity = 0.75
            self.label.prop.justification_vertical = "center"
            self.plotter.add_actor(self.label)
            
            # Ground path actor
            path_period = self.config['PATH_POINT_PERIODS']
            num_spline_points = (self.projection_interp.shape[0] + path_period - 1) // path_period + 1
            self.ground_path = pv.Spline(self.projection_interp[:1], num_spline_points)
            self.plotter.add_mesh(self.ground_path, color="blue", line_width=5)

            # Trajectory line segments
            spline_points = [self.orbit_interp[i] for i in range(0, self.num_frames, path_period)]
            if self.num_frames % path_period != 1:
                spline_points.append(self.orbit_interp[-1])

            self.spline_actors = []
            for i in range(len(spline_points) - 1):
                frame_idx = min(i * path_period, self.num_frames - 1)
                count = int(np.sum(self.station_strength_interp_float[frame_idx] >= self.min_connection_db))
                color = self.config['COLORS_NUM_STATIONS'][min(count, 4)]
                actor = self.plotter.add_mesh(pv.Line(spline_points[i], spline_points[i+1]), 
                                              color=color, line_width=self.config['TRAJ_WIDTH'])
                actor.SetVisibility(False)
                self.spline_actors.append(actor)
                
            # Station signal lines
            self.station_line_actors = [
                self.plotter.add_mesh(pv.Line((0,0,0), (0,0,0)), color="red")
                for _ in range(self.n_stations)
            ]

            # Milestone labels
            multiplier = (self.num_frames - 1) / (self.orbit.shape[0] - 1) if self.orbit.shape[0] > 1 else 1
            self.milestones = [(int(multiplier * i[0]), i[1]) for i in milestones]
            self.milestone_labels = []
            for frame_idx, text in self.milestones:
                label = pv.Label(text, position=self.orbit_interp[frame_idx])
                label.prop.font_size=self.config['MILESTONE_FONT']
                label.prop.color=self.config['MILESTONE_COLOR']
                label.prop.background_opacity = 0.0
                label.prop.opacity = 0.0
                self.plotter.add_actor(label)
                self.milestone_labels.append(label)

            # Top 5 dB info text actors
            self.db_info_actors = []
            for i in range(5):
                pos = (0.03, 0.94 - self.config['SHIFT_INFO'] * i)
                actor = self.plotter.add_text("", position=pos, viewport=True,
                                              color="yellow", shadow=False)
                actor.prop.font_size=self.config['BASE_DESIBEL_FONT']
                actor.prop.background_color = "#333030"
                actor.prop.background_opacity = 0.8
                self.db_info_actors.append(actor)

            # Projection lines from vehicle to surface
            self.projection_lines = []
            self.line_period = self.config['LINE_PERIOD']
            for _ in range(0, self.num_frames, self.line_period):
                line_mesh = pv.Line((0, 0, 0), (0, 0, 0))
                self.plotter.add_mesh(
                    line_mesh,
                    color=self.config['PROJ_LINE_COLOR'],
                    line_width=self.config['PROJ_LINE_WIDTH']
                )
                self.projection_lines.append(line_mesh)

        def draw_full_orbit(self):
            """Draws the entire trajectory at once without animation."""
            self.ground_path.points = self.projection_interp
            for milestone_label in self.milestone_labels:
                milestone_label.prop.opacity = 1.0
                milestone_label.prop.background_opacity = 0.5
            for actor in self.spline_actors:
                actor.SetVisibility(True)
            self.label.prop.opacity = 0.0

            self.plotter.add_timer_event(max_steps=1, duration=5, callback=self.vis._enforce_focal_on_surface)
            mid_point = self.orbit_interp[self.num_frames // 2]
            self.plotter.camera.position = (mid_point[0] * 2, mid_point[1] * 2, mid_point[2] * 2)

        def update_frame(self, step):
            """Updates all animated elements for a single frame."""
            if step >= self.num_frames:
                return

            new_pos = self.orbit_interp[step]
            old_pos = self.vehicle_actor.position
            self.vehicle_actor.position = new_pos

            # Update vehicle orientation
            fwd = self.orbit_interp[step + 1] - new_pos if step < self.num_frames - 1 else new_pos - self.orbit_interp[step - 1]
            fwd /= np.linalg.norm(fwd)
            world_up = new_pos / np.linalg.norm(new_pos)
            right = np.cross(fwd, world_up)
            right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            
            R = np.column_stack((right, -fwd, up))
            self.vehiclem.points = (R @ self.orig_points.T).T

            # Update camera
            if not self.config['FREE_CAM'] or self.config['RECORD'] or step == 0:
                cam_offset = fwd * self.config['CAM_DIR'][0] + right * self.config['CAM_DIR'][1] + up * self.config['CAM_DIR'][2]
                self.plotter.camera_position = [cam_offset + new_pos, new_pos, up]
            else:
                self.plotter.camera.position += new_pos - old_pos
                self.plotter.camera.focal_point = new_pos

            # Update vehicle and label size
            dist = np.linalg.norm(np.array(self.plotter.camera.position) - new_pos)
            self.vehicle_actor.SetScale(max(7, min(500, (dist / 10000) ** 0.75)) * self.config['VEHICLE_SIZE_M'])
            self.label.prop.font_size = int(max(10, min(17, (dist / 10000) ** 0.66)) * self.config['LABEL_SIZE_M'])
            
            # Update altitude label
            alt_km = (np.linalg.norm(new_pos) - self.config['EARTH_RADIUS_M']) / 1000.0
            self.label.input = f"Altitude: {alt_km:.1f} km"
            self.label.position = new_pos + (up + fwd) * 700 * self.vehicle_actor.scale[0] * self.config['LABEL_OFFSET_MULTIPLIER']

            # Update trajectory spline
            path_period = self.config['PATH_POINT_PERIODS']
            if step > 0:
                actor_idx = (step - 1) // path_period
                if actor_idx < len(self.spline_actors):
                    self.spline_actors[actor_idx].SetVisibility(True)
            point_idx = (step + path_period -1) // path_period
            if point_idx < self.ground_path.n_points:
                self.ground_path.points[point_idx] = self.projection_interp[step]
            
            # Update station lines
            for i in range(self.n_stations):
                strength_db = self.station_strength_interp_float[step, i]
                if strength_db <= self.min_visible_db:
                    self.station_line_actors[i].SetVisibility(False)
                else:
                    self.station_line_actors[i].SetVisibility(True)
                    self.station_line_actors[i].GetMapper().SetInputData(pv.Line(self.station_positions[i], new_pos))
                    self.station_line_actors[i].prop.color = self.step_colors[step][i]
                    self.station_line_actors[i].prop.line_width = max(1, (strength_db / 20.0) * self.config['SIGNAL_WIDTH_MULTI'])

            # Update dB info text
            current_dbs = self.station_strength_interp_float[step, :]
            top_indices = np.argsort(current_dbs)[::-1][:5]
            for i, station_idx in enumerate(top_indices):
                db_value = current_dbs[station_idx]
                if db_value <= self.min_visible_db:
                    self.db_info_actors[i].input = ""
                else:
                    self.db_info_actors[i].input = f"{i + 1}) {self.station_names[station_idx]}: {db_value:.1f} dB"
                    self.db_info_actors[i].prop.color = self.vis.get_interpolated_color(db_value, self.decibel_colormap)

            # Update label managers
            if step % self.config['COUNTRY_LABEL_PERIOD'] == 0:
                self.vis._label_manager()
            if step % self.config['PROVINCE_LABEL_PERIOD'] == 0:
                self.vis._city_opacity_manager()

            # Update projection line
            if step % self.line_period == 0:
                line_index = step // self.line_period
                if line_index < len(self.projection_lines):
                    self.projection_lines[line_index].points = np.array([new_pos, self.projection_interp[step]])

            # Trigger milestones
            for frame_idx, text in self.milestones:
                if frame_idx == step:
                    label = next((lbl for lbl in self.milestone_labels if lbl.input == text), None)
                    if label:
                        label.prop.background_opacity = 0.7
                        label.prop.opacity = 1.0

            # Continue animation
            if self.config['RECORD']:
                if self.config['FRAME_COUNTER']:
                    self.vis.frame_counter.set_text(position="upper_left", text=f"{step}")
                self.plotter.write_frame()
            else:
                self.plotter.add_timer_event(max_steps=1, duration=self.config['FRAME_PERIOD'],
                                             callback=lambda s, step=step: self.update_frame(step + 1))
            
            if step == self.num_frames - 1:
                self.plotter.add_timer_event(max_steps=1, duration=500, callback=self.vis._enforce_focal_on_surface)