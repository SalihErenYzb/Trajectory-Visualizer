import geopandas as gpd
from PIL import Image, ImageDraw
import numpy as np

# 1. Load your shapefile
world = gpd.read_file("..\\..\\natural_earth_vector\\10m_cultural\\ne_10m_admin_0_countries_usa.shp")

# 2. Choose output texture size
width, height = 4096*1, 2048*1   # 2:1 aspect ratio (lon/lat)
background_color = (0, 0, 0) # black oceans

# 3. Create a blank image
img = Image.new("RGB", (width, height), background_color)
draw = ImageDraw.Draw(img)

# 4. Paint each country
for idx, row in world.iterrows():
    geom = row.geometry
    color = tuple(np.random.randint(0, 255, size=3))  # random color per country
    if geom.geom_type == "Polygon":
        geoms = [geom]
    else:  # MultiPolygon
        geoms = geom.geoms
    for poly in geoms:
        # Convert lon/lat → pixel coordinates
        x, y = poly.exterior.xy
        px = (np.array(x) + 180) * (width / 360)      # lon: -180..180 → 0..width
        py = (90 - np.array(y)) * (height / 180)      # lat: 90..-90 → 0..height (flip Y)
        points = list(zip(px, py))
        draw.polygon(points, fill=color)

# 5. Save or convert to NumPy
img.save("../TEXTURES/countries_texture.png")
texture_data = np.array(img)  # for pv.Texture
