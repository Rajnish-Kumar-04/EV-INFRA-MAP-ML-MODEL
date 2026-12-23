"""
STEP 3 - Feature engineering.

District level : evs_per_charger_district, chargers_per_100k_pop, area_sqkm, demand_density,
                 highway_km_in_district (+ forecast/gap columns added later by M1/M2/M4)
Site level     : nearest_existing_charger_km, nearest_dc_charger_km, existing_chargers_within_5km,
                 poi_density_1km, + district features merged on
"""
import numpy as np
import pandas as pd

from src.logger import logger
from src.utils import load_config, make_tree, nearest_km, count_within_km


def district_features(d, cfg=None):
    cfg = cfg or load_config()
    use_syn = cfg["enrichment"]["include_synthetic_in_analysis"]
    chargers = d.chargers_total if use_syn else d.chargers_verified
    d = d.copy()
    d["chargers_in_analysis"] = chargers
    d["evs_per_charger_district"] = (d.total_district_ev_registrations / chargers.clip(lower=1)).round(1)
    d["evs_per_charger_verified"] = (d.total_district_ev_registrations / d.chargers_verified.clip(lower=1)).round(1)
    d["chargers_per_100k_pop"] = (chargers / d.population * 1e5).round(2)
    d["demand_density"] = (d.weighted_ev_demand / d.area_sqkm).round(2)     # weighted EVs per km²
    d["ev_per_1000_pop"] = (d.total_district_ev_registrations / d.population * 1000).round(2)
    return d


def site_features(sites, existing, candidates_all, districts, cfg=None):
    """Spatial features for any set of points (candidate sites or existing chargers)."""
    cfg = cfg or load_config()
    a = cfg["analysis"]
    use_syn = cfg["enrichment"]["include_synthetic_in_analysis"]
    ex = existing if use_syn else existing[existing.is_verified == 1]
    s = sites.copy()
    lat, lon = s.latitude.values, s.longitude.values

    t_all = make_tree(ex.latitude, ex.longitude)
    s["nearest_existing_charger_km"], _ = nearest_km(t_all, lat, lon)
    s["existing_chargers_within_5km"] = count_within_km(t_all, lat, lon, a["coverage_radius_km"])
    dc = ex[ex.has_dc == 1]
    s["nearest_dc_charger_km"], _ = nearest_km(make_tree(dc.latitude, dc.longitude), lat, lon)
    ver = existing[existing.is_verified == 1]
    s["nearest_verified_charger_km"], _ = nearest_km(make_tree(ver.latitude, ver.longitude), lat, lon)
    # POI density: candidate sites are OSM POIs (bus stops, banks, malls, fuel stations...),
    # so the count of ALL (uncapped) candidates within 1 km is a free activity proxy.
    s["poi_density_1km"] = count_within_km(make_tree(candidates_all.latitude, candidates_all.longitude),
                                           lat, lon, a["poi_radius_km"])
    for c in ["nearest_existing_charger_km", "nearest_dc_charger_km", "nearest_verified_charger_km"]:
        s[c] = s[c].round(2)

    keep = ["district", "evs_per_charger_district", "chargers_per_100k_pop", "demand_density", "area_sqkm",
            "highway_km_in_district", "urban_population_share", "population_density", "ev_cagr_pct",
            "weighted_ev_demand", "total_district_ev_registrations"]
    s = s.merge(districts[keep], on="district", how="left")
    logger.info(f"Site features built for {len(s):,} points")
    return s
