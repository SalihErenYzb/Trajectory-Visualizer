import pyvista as pv
import geopandas as gpd
import pandas as pd
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from pyproj import Geod
import unicodedata2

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
    while len(meshes) > 1:
        new_meshes = []
        for i in range(0, len(meshes), 2):
            if i + 1 < len(meshes):
                merged = meshes[i].merge(meshes[i + 1])
                new_meshes.append(merged)
            else:
                new_meshes.append(meshes[i])
        meshes = new_meshes
    return meshes[0]

# --- Paths ---
PROVINCES_SHP_FILE = Path("..\\..\\natural_earth_vector\\10m_cultural\\ne_10m_admin_1_states_provinces.shp")
OUTPUT_FOLDER = Path("../MESHES")
OUTPUT_FOLDER.mkdir(exist_ok=True)

# --- Load provinces shapefile ---
print("Reading provinces shapefile...")
provinces = gpd.read_file(PROVINCES_SHP_FILE, encoding='utf-8')

# --- Calculate geodesic area (WGS84 ellipsoid) ---
print("Calculating province areas...")
geod = Geod(ellps="WGS84")
provinces["area_m2"] = provinces.geometry.apply(lambda geom: abs(geod.geometry_area_perimeter(geom)[0]))
provinces["area_km2"] = provinces["area_m2"] / 1e6

# Normalize textual columns to NFC so unicode comparisons are stable
for col in ["admin", "name"]:
    provinces[col] = provinces[col].astype(str).apply(lambda s: unicodedata2.normalize("NFC", s))

# Save CSV with UTF-8 BOM (good for Excel on Windows)
areas_csv = OUTPUT_FOLDER / "province_areas.csv"
provinces[["admin", "name", "area_km2"]].to_csv(areas_csv, index=False, encoding="utf-8-sig")
print(f"Saved province areas (CSV utf-8-sig) to {areas_csv}")




# --- Densify geometries ---
print("Densifying geometries...")
MAX_SEGMENT_DEGREES = 1.0
provinces.geometry = provinces.geometry.segmentize(max_segment_length=MAX_SEGMENT_DEGREES)

# --- Convert provinces to per-country meshes ---
country_mesh_map = {}
for i, row in provinces.iterrows():
    geom = row.geometry
    if geom.is_empty:
        continue

    country_name = row.get("admin", f"Country_{i}")
    province_name = row.get("name", f"Province_{i}")

    if isinstance(geom, MultiPolygon):
        polys = geom.geoms
    elif isinstance(geom, Polygon):
        polys = [geom]
    else:
        continue

    meshes = []
    for poly in polys:
        lon, lat = poly.exterior.xy
        pts = np.column_stack(spherical_to_cartesian(np.array(lat), np.array(lon), 300, EARTH_RADIUS_M))
        meshes.append(pv.lines_from_points(pts, close=True))

        for interior in poly.interiors:
            lon, lat = interior.xy
            pts = np.column_stack(spherical_to_cartesian(np.array(lat), np.array(lon), 300, EARTH_RADIUS_M))
            meshes.append(pv.lines_from_points(pts, close=True))

    if meshes:
        merged = merge_meshes_binary(meshes)
        if country_mesh_map.get(country_name):
            country_mesh_map[country_name] = merge_meshes_binary([country_mesh_map[country_name], merged])
        else:
            country_mesh_map[country_name] = merged

# --- Merge and save whole mesh ---
whole_mesh = merge_meshes_binary(list(country_mesh_map.values()))
whole_mesh.save(OUTPUT_FOLDER / "whole_mesh.obj")
print("All countries saved successfully!")
