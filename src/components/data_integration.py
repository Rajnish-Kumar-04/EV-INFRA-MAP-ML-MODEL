"""
STEP 2c - Integration: spatial join of chargers/candidates to districts and a merged
district master table (supply side + demand side + geometry side in one row per district).
"""
import pandas as pd

from src.logger import logger


def district_supply(existing):
    """Charger counts per district, kept separately for verified and synthetic rows."""
    g = existing.assign(points=existing.connector_count.fillna(1))
    agg = g.groupby("district").agg(
        chargers_total=("station_id", "size"),
        chargers_verified=("is_verified", "sum"),
        dc_chargers_total=("has_dc", "sum"),
        charging_points_total=("points", "sum"),
    )
    v = g[g.is_verified == 1].groupby("district").agg(dc_chargers_verified=("has_dc", "sum"),
                                                      charging_points_verified=("points", "sum"))
    agg = agg.join(v, how="left").fillna(0)
    agg["chargers_synthetic"] = agg.chargers_total - agg.chargers_verified
    return agg.reset_index()


def integrate(existing, candidates, districts, highway_km):
    d = districts.copy()
    d["highway_km_in_district"] = d.district.map(highway_km).fillna(0.0)
    d = d.merge(district_supply(existing), on="district", how="left")
    cnt_cols = ["chargers_total", "chargers_verified", "chargers_synthetic", "dc_chargers_total",
                "dc_chargers_verified", "charging_points_total", "charging_points_verified"]
    d[cnt_cols] = d[cnt_cols].fillna(0).astype(int)
    d["candidate_sites"] = d.district.map(candidates.district.value_counts()).fillna(0).astype(int)
    logger.info(f"Integrated master table: {len(d)} districts, {d.chargers_total.sum():,} chargers "
                f"({d.chargers_verified.sum():,} verified), {d.candidate_sites.sum():,} candidates")
    return d
