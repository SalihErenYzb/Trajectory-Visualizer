import pyvista as pv
import geopandas as gpd
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, MultiPolygon

EARTH_RADIUS_M = 6371e3


def spherical_to_cartesian(lat, lon, alt, radius):
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    r_total = radius + alt
    x = r_total * np.cos(lat_rad) * np.cos(lon_rad)
    y = r_total * np.cos(lat_rad) * np.sin(lon_rad)
    z = r_total * np.sin(lat_rad)
    return x, y, z


def merge_meshes_binary(mesh_list):
    meshes = mesh_list
    round_num = 0
    while len(meshes) > 1:
        new_meshes = []
        for i in range(0, len(meshes), 2):
            if i + 1 < len(meshes):
                merged = meshes[i].merge(meshes[i + 1])
                new_meshes.append(merged)
            else:
                new_meshes.append(meshes[i])
        meshes = new_meshes
        round_num += 1
        print(f"Merge round {round_num}: {len(meshes)} meshes remain")
    return meshes[0]


# ---- INPUT / OUTPUT ----
COUNTRIES_SHP_FILE = Path("..\\..\\natural_earth_vector\\10m_cultural\\ne_10m_admin_0_countries_tur.shp")
# COUNTRIES_SHP_FILE = Path("..\\..\\natural_earth_vector\\ne_10m_populated_places\\ne_10m_populated_places.shp")
# COUNTRIES_SHP_FILE = Path("..\\natural_earth_vector\\ne_10m_admin_1_states_provinces\\ne_10m_admin_1_states_provinces.shp")


OUTPUT_FILE = Path("../MESHES/countries10m.obj")
COUNTRY_POINTS_FILE = Path("../MESHES/country_centroids.npy")  # name + lat/lon

# ---- Build mesh ----
if not OUTPUT_FILE.exists():
    print("Building countries mesh...")
    world = gpd.read_file(COUNTRIES_SHP_FILE, encoding='utf-8')
    print(world.head())

    country_meshes = []
    centroid_list = []  # list to store (name, lat, lon)
    print(f"Found {len(world.geometry)} geometries")

    for i, row in world.iterrows():
        geom = row.geometry
        country_name = row['NAME_TR'] if 'NAME_TR' in row else f"Country_{i}"
        country_name_eng = row['NAME'] if 'NAME' in row else f"Country_{i}"
        country_abr =  row['ADM0_A3_TR'] if 'ADM0_A3_TR' in row else f"Country_{i}"
        if geom.is_empty:
            continue
        # Unify MultiPolygons and Polygons
        if isinstance(geom, MultiPolygon):
            polys = geom.geoms
        elif isinstance(geom, Polygon):
            polys = [geom]
        else:
            continue

        # Compute centroid (mean of all polygons)
        centroid = geom.centroid
        centroid_list.append((country_name, centroid.y, centroid.x,country_name_eng,country_abr))  # lat, lon

        for poly in polys:
            # Exterior ring
            lon, lat = poly.exterior.xy
            x, y, z = spherical_to_cartesian(np.array(lat), np.array(lon), 300, EARTH_RADIUS_M)
            pts = np.column_stack([x, y, z])
            lines = pv.lines_from_points(pts, close=True)
            country_meshes.append(lines)

            # Interior holes
            for interior in poly.interiors:
                lon, lat = interior.xy
                x, y, z = spherical_to_cartesian(np.array(lat), np.array(lon), 300, EARTH_RADIUS_M)
                pts = np.column_stack([x, y, z])
                holes = pv.lines_from_points(pts, close=True)
                country_meshes.append(holes)

    # ---- Merge ----
    print("Starting merge...")
    combined = merge_meshes_binary(country_meshes)
    print(f"Saving combined countries mesh to {OUTPUT_FILE}...")
    combined.save(OUTPUT_FILE)
    # ---- Save centroids ----
    print(f"Saving country centroids to {COUNTRY_POINTS_FILE}...")
    np.save(COUNTRY_POINTS_FILE, np.array(centroid_list, dtype=object))

else:
    print(f"Countries mesh file already exists: {OUTPUT_FILE}")
