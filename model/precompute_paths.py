from __future__ import annotations
from pathlib import Path
import pickle, geopandas as gpd, osmnx as ox, networkx as nx
from geopy.distance import geodesic

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
CACHE= Path(__file__).resolve().parents[1] / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

def convert_to_simple_graph(G_multi):
    """
    Converts a MultiGraph to a simple Graph by keeping the shortest edge between each pair of nodes.
    """
    G_simple = nx.Graph()

    for u, v, data in G_multi.edges(data=True):
        w = data.get("length", 1.0)
        if G_simple.has_edge(u, v):
            if w < G_simple[u][v]['length']:
                G_simple[u][v]['length'] = w
        else:
            G_simple.add_edge(u, v, length=w)

    return G_simple


def map_districts_to_osm_nodes(districts, districts_gdf, nodes_gdf, district_name_col="HRRP_DNAME"):
    # Ensure same projection
    districts_gdf = districts_gdf.to_crs(epsg=32644)
    nodes_gdf = nodes_gdf.to_crs(epsg=32644)

    # Perform spatial join
    joined = gpd.sjoin(nodes_gdf, districts_gdf, predicate="within", how="inner")

    # If 'index' not present, use nodes_gdf.index.name
    node_id_col = nodes_gdf.index.name if nodes_gdf.index.name else nodes_gdf.index

    # Group by district name
    zone_to_nodes = (
        joined.groupby(district_name_col, group_keys=False)
        .apply(lambda df: df.index.to_list(), include_groups=False)
        .to_dict())

    # Build node to zone
    node_to_zone = {node_id: districts.index(row[district_name_col]) for node_id, row in joined.iterrows()}

    return zone_to_nodes, node_to_zone

def compute_zone_paths(G_simple, depot_nodes, target_nodes, node_to_zone, k=5):
    """
    Compute shortest path and top-k alternative paths between depot and target zone.
    Returns (min_dist_km, shortest_path, alt_paths_list).
    """
    min_dist, min_path = None, None
    alt_paths = []

    try:
        # Compute top-k alternative paths
        paths_gen = nx.shortest_simple_paths(G_simple, depot_nodes[0], target_nodes[0], weight='length')
        for count, path in enumerate(paths_gen):
            dist = sum(G_simple[u][v]['length'] for u, v in zip(path[:-1], path[1:]))
            alt_paths.append((dist, path))

            if min_dist is None or dist < min_dist:
                min_dist = dist
                min_path = path

            if count + 1 >= k:  # stop after k paths
                break

    except nx.NetworkXNoPath:
        return None, None, []

    # Sort alt paths by distance
    alt_paths.sort(key=lambda x: x[0])
    alt_paths_only = [p for _, p in alt_paths]

    return (min_dist / 1000.0 if min_dist is not None else None), min_path, alt_paths_only

def main():
    districts = gpd.read_file(DATA / "31adist_polbnda_adm3_mofald_hrrp_wgs84/31Adist_polbnda_adm3_MoFALD_HRRP_wgs84.shp")
    target = ["Kathmandu","Bhaktapur","Lalitpur","Gorkha","Sindhupalchok","Rasuwa","Nuwakot","Dhading","Kavrepalanchok","Makwanpur","Chitawan","Tanahu"]
    gdf = districts[districts["HRRP_DNAME"].isin(target)].to_crs(epsg=4326)

    nodes = gpd.read_file(DATA / "osm_nodes.geojson")
    edges = gpd.read_file(DATA / "osm_edges.geojson")
    G = ox.load_graphml(filepath=DATA / "road_network.graphml")
    G_proj = ox.project_graph(G, to_crs='EPSG:32644')
    nodes_proj, _ = ox.graph_to_gdfs(G_proj, nodes=True, edges=True)
    G_simple = convert_to_simple_graph(G_proj)

    names = list(gdf["HRRP_DNAME"])
    zone_to_nodes, node_to_zone = map_districts_to_osm_nodes(names, gdf, nodes_proj)
    depot_name = "Kathmandu"; depot_nodes = zone_to_nodes[depot_name]

    # zone centers
    centroids = gdf.to_crs(epsg=32644).geometry.centroid.to_crs(epsg=4326)
    zones_cords = {i:(p.x,p.y) for i,p in enumerate(centroids)}
    name_to_index = {name:i for i,name in enumerate(names)}

    road_cache, alt_cache, air_cache = {}, {}, {}
    for z, name in enumerate(names):
        m, path, alts = compute_zone_paths(G_simple, depot_nodes, zone_to_nodes[name],node_to_zone, k=5)
        alt_cache[z] = alts; road_cache[z] = m
        depot_coords = zones_cords[name_to_index[depot_name]]
        target_coords= zones_cords[z]
        air_cache[z] = geodesic(depot_coords[::-1], target_coords[::-1]).km

    with open(CACHE/"precompute.pkl", "wb") as f:
        pickle.dump(dict(
            filtered_districts_gdf=gdf,
            zones_cords=zones_cords,
            zone_to_nodes=zone_to_nodes,
            node_to_zone=node_to_zone,
            road_cache=road_cache,
            alt_cache=alt_cache,
            air_cache=air_cache,
            names=names,
            depot=depot_name
        ), f)
    print("Saved:", CACHE/"precompute.pkl")

if __name__ == "__main__":
    main()