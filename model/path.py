# model/paths.py
from pathlib import Path
ROOT  = Path(__file__).resolve().parents[1]
DATA  = ROOT / "data" / "raw"
CACHE = ROOT / "cache"

SHAPEFILE = DATA / "31adist_polbnda_adm3_mofald_hrrp_wgs84/31Adist_polbnda_adm3_MoFALD_HRRP_wgs84.shp"
NODES     = DATA / "osm_nodes.geojson"
EDGES     = DATA / "osm_edges.geojson"
GRAPHML   = DATA / "road_network.graphml"