# main_runner.py
# THIS IS EXAMPLE CODE TO ILLUSTRATE THE SOFTWARE


# Import your original, unchanged visualization script as a module
import time
from pathlib import Path
from earth_tools import EarthTools
from visualizer import TrajectoryVisualizer


def run_simulation():
    """Main function to run trajectory visualizations."""

    # --- Step 1: Initialize the tools ONCE ---
    # This loads the texture and coastlines, which is slow. We only do it once.
    start_time = time.time()
    earth_tools = EarthTools(
        texture_file=Path("./TEXTURES/NAElowbrights.tif"),
        coastlines_file=Path("./MESHES/countries10m.obj")
    )
    print(f"Initializing EarthTools took {time.time() - start_time:.2f} seconds.")

    # --- Step 2: Run the FIRST visualization ---
    print("\n--- RUNNING FIRST TRAJECTORY: ISTANBUL -> KAZAKHSTAN ---")

    # A) Generate the data using the tool's methods
    earth_tools.generate_trajectory_data(
        start_lat=-89.0, start_lon=-179.0, end_lat=89.0, end_lon=179.0,
        num_points=1500, max_altitude_m=640000
    )
    earth_tools.generate_station_data(num_stations=15, desibel_multiplier=2000000)
    earth_tools.milestones = [(15, "Takeoff"), (750, "Apex")]

    # B) Set the desired configs for this run by passing them to the visualizer
    configs_run1 = {
        'ALT_MULTIPLIER': 3,
        'NUMBER_OF_FRAMES': 14,
        'JUST_DRAW': False,
        'FREE_CAM': False,
        'VEHICLE_COLOR': "aqua",
        'RECORD': True,
        'REC_FILE': "recording3.mp4",
        'WINDOW_SIZE': (2560, 1440),
        'FRAME_PERIOD': 1,
        'PROVINCE_BACK_OPACITY': 0.0
    }

    # C) Create a visualizer instance and run the simulation
    start_time = time.time()
    visualizer1 = TrajectoryVisualizer(**configs_run1)
    # visualizer1.run(
    #     lat_array=earth_tools.lats,
    #     lon_array=earth_tools.lons,
    #     alt_array=earth_tools.alts,
    #     texture_obj=earth_tools.earth_texture,
    #     coastlines_mesh=earth_tools.coastlines_mesh,
    #     stat_data=earth_tools.station_data,
    #     milestones=earth_tools.milestones,
    # )
    print(f"Running first animation took {time.time() - start_time:.2f} seconds.")

    # --- Step 3: Run the SECOND visualization with DIFFERENT settings ---
    print("\n--- RUNNING SECOND TRAJECTORY: LONDON -> NEW YORK ---")

    # A) Generate completely new data
    earth_tools.generate_trajectory_data(
        start_lat=51.5, start_lon=-0.12, end_lat=40.7, end_lon=-74.0,
        num_points=800
    )
    earth_tools.generate_station_data(num_stations=7, desibel_multiplier=2000000)

    # B) Change the configs for the second run
    configs_run2 = {
        'JUST_DRAW': False,
        'FREE_CAM': True,
        'VEHICLE_COLOR': "#00ffdd",
        'MILESTONE_COLOR': "red",
        'RECORD': False,
        'NUMBER_OF_FRAMES': 4
    }

    # C) Create a new visualizer instance and run it
    start_time = time.time()
    visualizer2 = TrajectoryVisualizer(**configs_run2)
    visualizer2.run(
        lat_array=earth_tools.lats,
        lon_array=earth_tools.lons,
        alt_array=earth_tools.alts,
        texture_obj=earth_tools.earth_texture,
        coastlines_mesh=earth_tools.coastlines_mesh,
        stat_data=earth_tools.station_data,
        milestones=earth_tools.milestones,
    )
    print(f"Running second animation took {time.time() - start_time:.2f} seconds.")

    print("\n--- All visualizations complete. ---")

if __name__ == "__main__":
    run_simulation()