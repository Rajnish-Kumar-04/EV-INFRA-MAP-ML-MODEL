"""Project-wide constants (paths and fixed column groups). Tunable values live in config/*.yaml."""
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT_DIR, "config", "config.yaml")
MODEL_CONFIG_PATH = os.path.join(ROOT_DIR, "config", "model.yaml")

EARTH_RADIUS_KM = 6371.0088

# Columns that are constant within a district (district attributes repeated on every row)
DISTRICT_COLS = [
    "total_district_ev_registrations", "ev_cagr_pct", "est_district_2w_evs",
    "est_district_3w_evs", "est_district_4w_evs", "est_district_commercial_evs",
    "weighted_ev_demand", "population", "population_density",
    "urban_population_share", "district_gdp",
]

# Vehicle classes: (dataset column, model.yaml weight key, dc_share key)
VEHICLE_CLASSES = [
    ("est_district_2w_evs", "two_wheeler_weight", "two_wheeler", "2W"),
    ("est_district_3w_evs", "three_wheeler_weight", "three_wheeler", "3W"),
    ("est_district_4w_evs", "four_wheeler_weight", "four_wheeler", "4W"),
    ("est_district_commercial_evs", "commercial_weight", "commercial", "Commercial"),
]

# Output files (data/processed)
EXISTING_CSV = "existing_chargers.csv"
CANDIDATES_CSV = "candidate_sites.csv"
MASTER_DISTRICT_CSV = "master_district.csv"
GAP_CSV = "gap_analysis.csv"
RECOMMENDED_CSV = "recommended_sites.csv"
FORECAST_CSV = "district_forecast.csv"
CORRIDOR_CSV = "corridor_gaps.csv"
