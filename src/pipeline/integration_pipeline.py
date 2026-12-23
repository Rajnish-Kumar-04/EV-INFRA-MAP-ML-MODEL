"""
Integration pipeline = steps 1-3:
ingest -> audit -> clean -> enrich -> integrate -> feature engineering.

Run:  python -m src.pipeline.integration_pipeline
Outputs (data/processed): existing_chargers.csv, candidate_sites.csv, master_district.csv (pre-model)
         (data/interim):  candidates_all_dedup.csv, enrichment_report.json
         (static/geo):    districts.geojson, highways.geojson
"""
import os

import numpy as np

from src.components import data_ingestion as ing
from src.components.data_cleaning import clean, cap_candidates
from src.components.data_enrichment import enrich, highway_km_by_district
from src.components.data_integration import integrate
from src.components.feature_engineering import district_features, site_features
from src.constant import EXISTING_CSV, CANDIDATES_CSV, MASTER_DISTRICT_CSV
from src.logger import logger
from src.utils import load_config, p, save_json


def run(cfg=None):
    cfg = cfg or load_config()
    proc, interim = p(cfg["paths"]["processed_dir"]), p(cfg["paths"]["interim_dir"])
    os.makedirs(proc, exist_ok=True)
    os.makedirs(interim, exist_ok=True)

    audit = ing.run_audit(cfg)
    raw = ing.load_raw_dataset(cfg)
    area_df, polygons = ing.build_district_boundaries(cfg)
    corridors = ing.build_corridors(cfg)

    existing, candidates_all, districts, clean_stats = clean(raw, polygons, area_df, cfg)
    hw_km = highway_km_by_district(corridors, polygons)
    districts["highway_km_in_district"] = districts.district.map(hw_km).fillna(0.0)
    candidates_all.to_csv(os.path.join(interim, "candidates_all_dedup.csv"), index=False)

    existing, enrich_report = enrich(existing, candidates_all, districts, polygons, cfg)
    candidates = cap_candidates(candidates_all, cfg)

    master = integrate(existing, candidates, districts.drop(columns=["highway_km_in_district"]), hw_km)
    master = district_features(master, cfg)
    candidates = site_features(candidates, existing, candidates_all, master, cfg)

    existing.to_csv(os.path.join(proc, EXISTING_CSV), index=False)
    candidates.to_csv(os.path.join(proc, CANDIDATES_CSV), index=False)
    master.to_csv(os.path.join(proc, MASTER_DISTRICT_CSV), index=False)
    save_json({"cleaning": clean_stats, "enrichment": enrich_report,
               "candidates_after_cap": len(candidates)}, os.path.join(interim, "enrichment_report.json"))
    logger.info(f"Integration done: {len(existing):,} chargers "
                f"({int(existing.is_verified.sum()):,} verified), {len(candidates):,} candidate sites, "
                f"{len(master)} districts")
    return existing, candidates, master


if __name__ == "__main__":
    run()
