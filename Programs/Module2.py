# Outage map matching
# ============================================================
# M3 — GNSS OUTAGE + OSM MAP MATCHING
# SIH DEMONSTRATION VERSION (OPTIMIZED)
#
# Key changes from the original version:
#   1. Graph is downloaded via graph_from_point with a radius
#      (instead of graph_from_place for a whole city) AND is
#      cached to a local .graphml file so repeat runs are instant.
#   2. Map-matching uses a Shapely STRtree spatial index instead
#      of a brute-force O(N x M) distance loop. This is the part
#      that was making the script "hang" — with a full-city graph
#      you could easily be doing 8M+ pure-Python distance calls.
#
# Install dependencies before running (not done automatically,
# since this is a plain .py script, not a notebook):
#   pip install osmnx geopandas shapely folium matplotlib
# ============================================================

import os
import json
import numpy as np
WEB_MODE = os.environ.get("PROGRAM_HUB_WEB") == "1"

if not WEB_MODE:
    import matplotlib.pyplot as plt
import osmnx as ox
import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree
import shapely

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

np.random.seed(42)

# Center point for the corridor (pick a point near a road you like)
# Default: MG Road area, Bengaluru
CENTER_LAT = 12.9756
CENTER_LON = 77.6068
GRAPH_RADIUS_M = 3000          # only pull a 3 km radius, not the whole city
GRAPH_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m3_osm_graph.graphml")

# Switches in ProgramHub. When run by itself, the module simulates an outage.
GNSS_AVAILABLE = os.environ.get("PROGRAM_HUB_GNSS") == "1"
MAP_MATCHING = os.environ.get("PROGRAM_HUB_MATCHING", "1") == "1"

# Simulation parameters
GNSS_WEIGHT = 0.1                          # how much one GNSS reading corrects the estimate
OUTAGE_DRIFT_M = np.array([25.0, 18.0])    # east and north drift built up over an outage
N = 420
GNSS_OUTAGE_START = 150
GNSS_OUTAGE_END = 290


def main():
    print("============================================================")
    print(" M3 GNSS OUTAGE & OSM MAP-MATCHING ENGINE")
    print("============================================================")

    # ------------------------------------------------------------
    # 2. DOWNLOAD (OR LOAD CACHED) OSM ROAD NETWORK
    # ------------------------------------------------------------

    if os.path.exists(GRAPH_CACHE_FILE):
        print(f"Loading cached OSM graph from '{GRAPH_CACHE_FILE}'...")
        G = ox.load_graphml(GRAPH_CACHE_FILE)
    else:
        print(f"Downloading OSM road network "
              f"({GRAPH_RADIUS_M} m radius around "
              f"{CENTER_LAT}, {CENTER_LON})...")
        G = ox.graph_from_point(
            (CENTER_LAT, CENTER_LON),
            dist=GRAPH_RADIUS_M,
            network_type="drive",
            simplify=True
        )
        ox.save_graphml(G, GRAPH_CACHE_FILE)
        print(f"Graph cached to '{GRAPH_CACHE_FILE}' for future runs.")

    nodes, edges = ox.graph_to_gdfs(G)

    # Project to meters (UTM zone 43N covers Bengaluru)
    edges_proj = edges.to_crs(epsg=32643)

    print(f"OSM road segments loaded : {len(edges_proj):,}")

    # ------------------------------------------------------------
    # 3. SELECT A REALISTIC ROAD CORRIDOR
    # ------------------------------------------------------------

    edges_proj["length_m"] = edges_proj.geometry.length

    candidate_edges = edges_proj[
        edges_proj["length_m"] > 150
    ].sort_values("length_m", ascending=False)

    if len(candidate_edges) == 0:
        raise RuntimeError(
            "No road segments longer than 150 m found. "
            "Try increasing GRAPH_RADIUS_M or changing the center point."
        )

    main_edge = candidate_edges.iloc[0]
    base_line = main_edge.geometry

    if base_line.geom_type == "MultiLineString":
        base_line = max(base_line.geoms, key=lambda x: x.length)

    coords = np.array(base_line.coords)

    # ------------------------------------------------------------
    # 4. CREATE A CONTINUOUS GROUND-TRUTH TRAJECTORY
    # ------------------------------------------------------------

    distances = np.linspace(0, base_line.length, N)
    truth_points = [base_line.interpolate(d) for d in distances]
    truth_xy = np.array([[p.x, p.y] for p in truth_points])

    # ------------------------------------------------------------
    # 5. GNSS MEASUREMENTS
    # ------------------------------------------------------------

    gnss_xy = truth_xy + np.random.normal(0, 4, size=(N, 2))
    if not GNSS_AVAILABLE:
        gnss_xy[GNSS_OUTAGE_START:GNSS_OUTAGE_END] = np.nan
    has_gnss = ~np.isnan(gnss_xy[:, 0])

    # ------------------------------------------------------------
    # 6. DEAD RECKONING, CORRECTED BY GNSS WHENEVER IT IS AVAILABLE
    # ------------------------------------------------------------

    outage_length = GNSS_OUTAGE_END - GNSS_OUTAGE_START
    dr_xy = np.zeros_like(truth_xy)
    dr_xy[0] = truth_xy[0]

    for i in range(1, N):
        true_step = truth_xy[i] - truth_xy[i - 1]
        drift = np.random.normal(0, 1.8, 2)
        if not has_gnss[i]:
            # Sensors also drift steadily in one direction during an outage
            drift = drift + OUTAGE_DRIFT_M / outage_length
        dr_xy[i] = dr_xy[i - 1] + true_step + drift

        if has_gnss[i]:
            # A small correction each time smooths out the GNSS noise. After an
            # outage, the same step pulls the estimate back into place.
            dr_xy[i] = (1 - GNSS_WEIGHT) * dr_xy[i] + GNSS_WEIGHT * gnss_xy[i]

    # ------------------------------------------------------------
    # 7. OSM MAP MATCHING (FAST — SPATIAL INDEX)
    # ------------------------------------------------------------

    road_geometries = list(edges_proj.geometry)
    tree = STRtree(road_geometries)

    # Shapely 2.x STRtree.nearest() returns an index (int).
    # Shapely 1.x STRtree.nearest() returns the geometry itself.
    SHAPELY_V2 = shapely.__version__.startswith("2")

    matched_xy = dr_xy.copy()

    print("Running M3 map-matching engine..." if MAP_MATCHING else "Map matching is switched off.")
    for i, (x, y) in enumerate(dr_xy if MAP_MATCHING else []):
        point = Point(x, y)
        result = tree.nearest(point)

        if SHAPELY_V2 or isinstance(result, (int, np.integer)):
            nearest_road = road_geometries[int(result)]
        else:
            nearest_road = result

        snapped = nearest_road.interpolate(nearest_road.project(point))
        matched_xy[i] = [snapped.x, snapped.y]

    # ------------------------------------------------------------
    # 8. ERROR METRICS
    # ------------------------------------------------------------

    dr_error = np.linalg.norm(dr_xy - truth_xy, axis=1)
    matched_error = np.linalg.norm(matched_xy - truth_xy, axis=1)

    outage_dr_error = np.mean(dr_error[GNSS_OUTAGE_START:GNSS_OUTAGE_END])
    outage_matched_error = np.mean(matched_error[GNSS_OUTAGE_START:GNSS_OUTAGE_END])

    improvement = (1 - outage_matched_error / outage_dr_error) * 100

    if WEB_MODE:
        road_features = []
        for geometry in edges_proj.geometry:
            geometries = geometry.geoms if geometry.geom_type == "MultiLineString" else [geometry]
            for line in geometries:
                road_features.append({
                    "type": "Feature",
                    "properties": {"kind": "road"},
                    "geometry": {"type": "LineString", "coordinates": np.asarray(line.coords).tolist()},
                })

        def line_feature(points, name, color):
            return {
                "type": "Feature",
                "properties": {"name": name, "color": color},
                "geometry": {"type": "LineString", "coordinates": points.tolist()},
            }

        payload = {
            "module": "Module3",
            "scenario": os.environ.get("PROGRAM_HUB_SCENARIO", "Stationary"),
            "gnss_active": GNSS_AVAILABLE,
            "matching_active": MAP_MATCHING,
            "geojson": {
                "type": "FeatureCollection",
                "features": [
                    line_feature(truth_xy, "Ground truth", "#59d6ce"),
                    line_feature(dr_xy, "Dead reckoning", "#f4a261"),
                ] + ([line_feature(matched_xy, "Map matched", "#d7f25c")] if MAP_MATCHING else []),
                "roads": road_features,
            },
            "dr_error": dr_error.tolist(),
            "matched_error": matched_error.tolist(),
            "outage_start": 0 if GNSS_AVAILABLE else GNSS_OUTAGE_START,
            "outage_end": 0 if GNSS_AVAILABLE else GNSS_OUTAGE_END,
            "outage_dr_error": float(outage_dr_error),
            "matched_error_mean": float(outage_matched_error),
            "improvement": float(improvement),
        }
        print("PROGRAM_HUB_RESULT:" + json.dumps(payload))
        return

    # ------------------------------------------------------------
    # 9. SIH-STYLE DASHBOARD
    # ------------------------------------------------------------

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1], width_ratios=[3, 1], hspace=0.25, wspace=0.05)

    # ============================================================
    # MAP
    # ============================================================

    ax = fig.add_subplot(gs[0, 0])

    for geom in edges_proj.geometry:
        if geom.geom_type == "LineString":
            x, y = geom.xy
            ax.plot(x, y, linewidth=0.45, alpha=0.35, color="gray")

    ax.plot(truth_xy[:, 0], truth_xy[:, 1], linewidth=3, label="GROUND TRUTH")
    ax.plot(dr_xy[:, 0], dr_xy[:, 1], linestyle="--", linewidth=2, label="DEAD RECKONING")
    ax.plot(matched_xy[:, 0], matched_xy[:, 1], linewidth=3, label="M3 MAP-MATCHED")

    ax.scatter(gnss_xy[has_gnss, 0], gnss_xy[has_gnss, 1], s=8, alpha=0.5, label="GNSS")

    ax.scatter(
        truth_xy[GNSS_OUTAGE_START, 0], truth_xy[GNSS_OUTAGE_START, 1],
        s=180, marker="o", label="GNSS OUTAGE START", zorder=10
    )
    ax.scatter(
        truth_xy[GNSS_OUTAGE_END, 0], truth_xy[GNSS_OUTAGE_END, 1],
        s=180, marker="s", label="GNSS RECOVERY", zorder=10
    )

    ax.set_title("M3: GNSS-Denied Navigation using OSM Map Matching",
                 fontsize=18, fontweight="bold")
    ax.set_xlabel("Eastings (m)")
    ax.set_ylabel("Northings (m)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(alpha=0.15)
    ax.set_aspect("equal", adjustable="datalim")
    # Show the corridor rather than the whole city
    ax.set_xlim(truth_xy[:, 0].min() - 100, truth_xy[:, 0].max() + 100)
    ax.set_ylim(truth_xy[:, 1].min() - 100, truth_xy[:, 1].max() + 100)
    ax.ticklabel_format(useOffset=False, style="plain")

    # ============================================================
    # ERROR GRAPH
    # ============================================================

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(dr_error, linestyle="--", linewidth=2, label="Dead-Reckoning Error")
    ax2.plot(matched_error, linewidth=2, label="M3 Map-Matched Error")
    ax2.axvspan(GNSS_OUTAGE_START, GNSS_OUTAGE_END, alpha=0.15, label="GNSS OUTAGE")
    ax2.set_title("Position Error During GNSS Outage", fontweight="bold")
    ax2.set_xlabel("Time / Samples")
    ax2.set_ylabel("Position Error (m)")
    ax2.legend()
    ax2.grid(alpha=0.2)

    # ============================================================
    # M3 STATUS PANEL
    # ============================================================

    ax3 = fig.add_subplot(gs[:, 1])
    ax3.axis("off")

    status_text = f"""
M3 NAVIGATION ENGINE

SYSTEM STATUS
------------------------

GNSS STATUS       : OUTAGE SIMULATED
MAP SOURCE        : OpenStreetMap
POSITION SOURCE   : DR + OSM

OUTAGE INTERVAL
Start             : {GNSS_OUTAGE_START}
Recovery          : {GNSS_OUTAGE_END}

PERFORMANCE
------------------------

DR Error          : {outage_dr_error:.2f} m
M3 Error          : {outage_matched_error:.2f} m

ERROR REDUCTION
                  : {improvement:.1f} %

MODE
------------------------

GNSS AVAILABLE
       |
GNSS OUTAGE DETECTED
       |
DEAD RECKONING
       |
OSM MAP MATCHING
       |
ROAD-CONSTRAINED POSE
       |
GNSS RECOVERY
       |
POSITION RE-SYNC
"""

    ax3.text(
        0.02, 0.98, status_text,
        transform=ax3.transAxes,
        fontsize=11,
        verticalalignment="top",
        family="monospace"
    )

    dashboard = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m3_dashboard.png")
    plt.savefig(dashboard, dpi=100, bbox_inches="tight")
    print(f"\nDashboard saved to '{dashboard}'")
    plt.show()

    # ------------------------------------------------------------
    # 10. FINAL SIH RESULT
    # ------------------------------------------------------------

    print("\n============================================================")
    print("                    M3 RESULT")
    print("============================================================")
    print(f"GNSS outage duration       : {GNSS_OUTAGE_END - GNSS_OUTAGE_START} samples")
    print(f"Dead-reckoning error       : {outage_dr_error:.2f} m")
    print(f"M3 map-matched error       : {outage_matched_error:.2f} m")
    print(f"Error reduction            : {improvement:.1f}%")

    print("\nM3 PIPELINE:")
    print("GNSS -> OUTAGE DETECTION -> DEAD RECKONING")
    print("    -> OSM MAP MATCHING -> ROAD-CONSTRAINED POSITION")
    print("    -> GNSS RECOVERY -> RE-SYNCHRONIZATION")

    print("\n============================================================")
    print(" M3 PROCESSING COMPLETE")
    print("============================================================")


if __name__ == "__main__":
    main()
