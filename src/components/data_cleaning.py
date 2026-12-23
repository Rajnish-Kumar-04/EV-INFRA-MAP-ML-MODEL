"""
STEP 2a - Cleaning.

Fixes known problems 1 and 4:
  * split rows into EXISTING chargers vs CANDIDATE sites (candidates are never chargers)
  * standardise names / charger types
  * move 'Mumbai City' rows that fall inside the Mumbai Suburban polygon -> 'Mumbai Suburban'
  * add the missing 36th district (Mumbai Suburban) with clearly flagged imputed values
  * 50 m de-duplication
  * cap candidates per district so Mumbai/Pune/Thane don't dominate
"""
import re

import numpy as np
import pandas as pd

from src.components.data_ingestion import assign_district
from src.constant import DISTRICT_COLS
from src.logger import logger
from src.utils import load_config, p, dedup_within_m


# ------------------------------------------------------------------ text helpers
def clean_name(s):
    s = re.sub(r"\s+", " ", str(s)).strip(" ,.-")
    return s.title() if s.isupper() or s.islower() else s


def normalise_charger_type(s):
    s = str(s).upper()
    has_ac, has_dc = "AC" in s, "DC" in s
    return "AC + DC" if (has_ac and has_dc) else ("DC Fast" if has_dc else "AC")


def standardise(df):
    df = df.copy()
    df["station_name"] = df.station_name.map(clean_name)
    df["address"] = df.address.map(clean_name)
    df["district"] = df.district.str.strip()
    df["charger_type_raw"] = df.charger_type
    df["charger_type"] = df.charger_type.map(normalise_charger_type)
    df["has_dc"] = df.charger_type.ne("AC").astype(int)
    df["has_ac"] = df.charger_type.ne("DC Fast").astype(int)
    df["last_verified_date"] = pd.to_datetime(df.last_verified_date, errors="coerce")
    df["n_sources"] = df.source_names.str.split(";").map(len)
    return df


# ------------------------------------------------------------------ district fixes
def fix_districts(df, polygons):
    """Re-label Mumbai City points that sit inside the Mumbai Suburban polygon."""
    df = df.copy()
    df["district_original"] = df.district
    df["district_polygon"] = assign_district(df.latitude.values, df.longitude.values, polygons)
    move = df.district.eq("Mumbai City") & df.district_polygon.eq("Mumbai Suburban")
    df.loc[move, "district"] = "Mumbai Suburban"
    logger.info(f"Re-labelled {move.sum():,} 'Mumbai City' rows -> 'Mumbai Suburban' (point-in-polygon)")
    return df


def build_district_table(df, area_df, cfg):
    """One row per district (36). Mumbai Suburban values imputed from Mumbai City per-capita ratios."""
    # district attributes come from the ORIGINAL labels (relabelled Mumbai Suburban rows still
    # carry Mumbai City's numbers, which must not be copied to the new district)
    d = df.groupby("district_original")[DISTRICT_COLS].first().reset_index().rename(columns={"district_original": "district"})
    d["district_data_origin"] = "dataset"
    if "Mumbai Suburban" not in set(d.district):
        ms = pd.read_csv(p(cfg["paths"]["raw_missing_district"])).iloc[0]
        mc = d.set_index("district").loc["Mumbai City"]
        ratio = ms.population / mc.population
        row = {"district": "Mumbai Suburban", "population": int(ms.population),
               "urban_population_share": float(ms.urban_population_share),
               "ev_cagr_pct": mc.ev_cagr_pct,
               "district_data_origin": "imputed"}
        for c in ["total_district_ev_registrations", "est_district_2w_evs", "est_district_3w_evs",
                  "est_district_4w_evs", "est_district_commercial_evs", "district_gdp"]:
            row[c] = int(round(mc[c] * ratio))
        # same weights the dataset uses for weighted_ev_demand (0.2, 0.2, 1.0, 2.5 - see audit)
        row["weighted_ev_demand"] = round(0.2 * row["est_district_2w_evs"] + 0.2 * row["est_district_3w_evs"]
                                          + 1.0 * row["est_district_4w_evs"] + 2.5 * row["est_district_commercial_evs"], 1)
        area = area_df.set_index("district").loc["Mumbai Suburban", "area_sqkm"]
        row["population_density"] = round(row["population"] / area, 1)
        d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
        logger.info(f"Added missing district Mumbai Suburban (imputed, x{ratio:.2f} Mumbai City per-capita)")
    return d.merge(area_df, on="district", how="left")


# ------------------------------------------------------------------ main cleaning
def confidence_for_dataset_rows(df, cfg):
    c = cfg["confidence"]
    now = pd.Timestamp.today()
    age_y = (now - df.last_verified_date).dt.days / 365.25
    score = (c["single_source"] + c["multi_source_bonus"] * (df.n_sources > 1)
             + c["recent_bonus"] * (age_y <= c["recent_years"]) - c["stale_penalty"] * (age_y > c["stale_years"]))
    return score.clip(0, 1).round(2)


def clean(raw, polygons, area_df, cfg=None):
    cfg = cfg or load_config()
    cc = cfg["cleaning"]
    df = fix_districts(standardise(raw), polygons)
    districts = build_district_table(df, area_df, cfg)
    df = df.drop(columns=DISTRICT_COLS)          # district attributes live in the district table now

    is_existing = df.operational_status.isin(cc["existing_status_values"])
    existing = df[is_existing].copy()
    candidates = df[~is_existing].copy()

    # ---- existing chargers: dedup 50 m (prefer multi-source + most recently verified)
    existing["data_origin"] = "dataset_verified"
    existing["confidence_score"] = confidence_for_dataset_rows(existing, cfg)
    existing, n_dup_e = dedup_within_m(existing, cc["dedup_radius_m"], order=["n_sources", "last_verified_date"])

    # ---- candidates: drop the ones sitting on an existing charger, then dedup 50 m
    from src.utils import make_tree, nearest_km
    d_exist, _ = nearest_km(make_tree(existing.latitude, existing.longitude), candidates.latitude, candidates.longitude)
    on_existing = d_exist * 1000 < cc["dedup_radius_m"]
    candidates = candidates[~on_existing]
    candidates, n_dup_c = dedup_within_m(candidates, cc["dedup_radius_m"], order=["traffic_or_activity_proxy"])
    candidates["data_origin"] = "dataset_candidate"
    candidates["confidence_score"] = cfg["confidence"]["candidate"]
    candidates["candidate_type"] = candidates.operational_status.str.extract(r"\((.*)\)")[0].fillna("Candidate")

    stats = {"existing_after_dedup": len(existing), "existing_dups_removed": n_dup_e,
             "candidates_on_existing_removed": int(on_existing.sum()),
             "candidates_after_dedup": len(candidates), "candidate_dups_removed": n_dup_c}
    logger.info(f"Cleaning stats: {stats}")
    return existing, candidates, districts, stats


def cap_candidates(candidates, cfg=None):
    """Balance: keep at most N candidates per district, stratified by site_type
    (inside each district we keep the highest-traffic sites of each type)."""
    cfg = cfg or load_config()
    cap = cfg["cleaning"]["max_candidates_per_district"]
    out = []
    for dist, g in candidates.groupby("district"):
        if len(g) <= cap:
            out.append(g)
            continue
        share = g.site_type.value_counts(normalize=True)
        quota = (share * cap).round().astype(int).clip(lower=1)
        parts = [g[g.site_type == t].nlargest(q, "traffic_or_activity_proxy") for t, q in quota.items()]
        out.append(pd.concat(parts).head(cap))
    capped = pd.concat(out, ignore_index=True)
    logger.info(f"Candidate cap {cap}/district: {len(candidates):,} -> {len(capped):,}")
    return capped
