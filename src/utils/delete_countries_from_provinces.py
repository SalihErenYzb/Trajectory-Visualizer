


# EXTRA
import numpy as np
import pyvista as pv
# Load or compute your country mesh
country_mesh = pv.read("../MESHES/countries10m.obj")  # or from your first script

province_mesh = pv.read("../MESHES/whole_mesh.obj")

# Find points close to country borders
tolerance = 1e3 // 2  # 1 km tolerance, adjust if needed

province_points = province_mesh.points
country_points = country_mesh.points

# Compute distances between province points and country points
# (you could use scipy.spatial.cKDTree for speed)
from scipy.spatial import cKDTree

tree = cKDTree(country_points)
distances, _ = tree.query(province_points, distance_upper_bound=tolerance)

# Mark province points that are far from any country border
mask = np.isfinite(distances) & (distances < tolerance)

# Remove lines that use mostly "country border" points
cells = province_mesh.lines.reshape(-1, 3)  # each line is [2, p1, p2]
keep_lines = []
for line in cells:
    _, p1, p2 = line
    if not (mask[p1] and mask[p2]):  # keep only if NOT both close to country border
        keep_lines.append(line)

if keep_lines:
    keep_lines = np.array(keep_lines).flatten()
    filtered_mesh = pv.PolyData(province_mesh.points, lines=keep_lines)
else:
    filtered_mesh = province_mesh  # fallback, nothing removed

filtered_mesh.save("../MESHES/province_internal_lines.obj")
print("Saved province mesh without country borders!")
