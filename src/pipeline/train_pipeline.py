"""
Train pipeline = step 4: M1 forecast -> M2 requirement & gaps -> M4 typology ->
M3 site ranker -> M5 optimiser -> explanations.

Run:  python -m src.pipeline.train_pipeline      (after the integration pipeline)
Outputs: data/processed/{master_district, gap_analysis, recommended_sites, district_forecast,
         corridor_gaps, candidate_sites}.csv, static/geo/{highway_gaps, demand_grid}.geojson,
         artifacts/{forecast, site_ranker, district_kmeans}.pkl, artifacts/metrics.json, shap.png
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from src.components import data_ingestion as ing
from src.components.district_clustering import cluster_districts
from src.components.feature_engineering import site_features
from src.components.forecasting import forecast
from src.components.gap_analysis import corridor_gaps, district_gap
from src.components.location_optimizer import build_demand_nodes, optimise
from src.components.recommender import explain_sites, district_reason
from src.components.site_ranker import train_ranker, prepare, site_shap_drivers
from src.constant import (EXISTING_CSV, CANDIDATES_CSV, MASTER_DISTRICT_CSV, GAP_CSV, RECOMMENDED_CSV,
                          FORECAST_CSV, CORRIDOR_CSV)
from src.logger import logger
from src.utils import load_config, load_model_config, p, save_json, save_object, load_json


def demand_grid(nodes, cell_deg):
    """Jinan-style demand-gap surface: unmet 2030 demand aggregated to ~2.7 km cells,
    5 quantile classes (blue -> red), like the Sci. Reports 'space requirement' maps."""
    g = nodes.assign(gx=np.floor(nodes.longitude / cell_deg), gy=np.floor(nodes.latitude / cell_deg))
    agg = g.groupby(["gx", "gy"]).agg(unmet=("unmet", "sum"), demand=("demand", "sum"),
                                      district=("district", "first")).reset_index()
    agg = agg[agg.demand > 0]
    agg["cls"] = pd.qcut(agg.unmet.rank(method="first"), 5, labels=False).astype(int) + 1
    breaks = [float(agg.unmet[agg.cls == c].min()) for c in range(1, 6)] + [float(agg.unmet.max())]
    feats = []
    for r in agg.itertuples():
        x0, y0 = r.gx * cell_deg, r.gy * cell_deg
        feats.append({"type": "Feature",
                      "properties": {"unmet": round(r.unmet, 1), "demand": round(r.demand, 1), "cls": int(r.cls),
                                     "district": r.district},
                      "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x0 + cell_deg, y0],
                                                                        [x0 + cell_deg, y0 + cell_deg],
                                                                        [x0, y0 + cell_deg], [x0, y0]]]}})
    return {"type": "FeatureCollection", "breaks": [round(b, 1) for b in breaks], "features": feats}


def run(cfg=None, mcfg=None):
    cfg, mcfg = cfg or load_config(), mcfg or load_model_config()
    proc, art = p(cfg["paths"]["processed_dir"]), p(cfg["paths"]["artifacts_dir"])
    geo = p(cfg["paths"]["static_geo_dir"])
    os.makedirs(art, exist_ok=True)
    use_syn = cfg["enrichment"]["include_synthetic_in_analysis"]
    target_year = cfg["analysis"]["target_year"]
    m2_hp = mcfg["models"]["m2_charger_requirement"]["hyperparameters"]

    existing = pd.read_csv(os.path.join(proc, EXISTING_CSV))
    candidates = pd.read_csv(os.path.join(proc, CANDIDATES_CSV))
    master = pd.read_csv(os.path.join(proc, MASTER_DISTRICT_CSV))
    cand_all = pd.read_csv(os.path.join(p(cfg["paths"]["interim_dir"]), "candidates_all_dedup.csv"))
    _, polygons = ing.build_district_boundaries(cfg, write_static=False)
    corridors = ing.build_corridors(cfg)
    analysis_chargers = existing if use_syn else existing[existing.is_verified == 1]

    # ---------------- M1 forecast
    fc, wide, fc_bundle = forecast(master, cfg, mcfg)
    master = master.drop(columns=[c for c in wide.columns if c != "district" and c in master], errors="ignore")
    master = master.merge(wide, on="district", how="left")
    fc.round(1).to_csv(os.path.join(proc, FORECAST_CSV), index=False)
    save_object(fc_bundle, os.path.join(art, "forecast.pkl"))

    # ---------------- M2 corridor + district gaps
    segs, corr_summary = corridor_gaps(corridors, analysis_chargers, polygons, m2_hp)
    corr_summary.to_csv(os.path.join(proc, CORRIDOR_CSV), index=False)
    with open(os.path.join(geo, "highway_gaps.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {k: s[k] for k in ["corridor_id", "corridor_name", "from_km", "to_km",
                                                                 "gap_km", "dc_chargers_needed", "district"]},
             "geometry": {"type": "LineString", "coordinates": s["coords"]}} for _, s in segs.iterrows()]}, f)

    all_feats = site_features(cand_all, existing, cand_all, master, cfg)
    nodes_pre = all_feats.assign(demand=all_feats.poi_density_1km + 1)
    master = district_gap(master, fc, segs, nodes_pre, m2_hp, target_year, use_syn)

    # ---------------- M4 typology
    master, kmeans, m4_metrics = cluster_districts(master, mcfg, cfg)
    save_object(kmeans, os.path.join(art, "district_kmeans.pkl"))

    # ---------------- M3 site ranker (trained on all de-duplicated candidates)
    model, m3_metrics = train_ranker(all_feats, mcfg, art)
    save_object({"model": model, "features": list(prepare(all_feats.head(1)).columns),
                 "algorithm": m3_metrics["algorithm"]}, os.path.join(art, "site_ranker.pkl"))
    candidates = site_features(candidates.drop(columns=[c for c in all_feats.columns if c in candidates and c not in cand_all.columns]),
                               existing, cand_all, master, cfg)
    candidates["m3_score"] = model.predict(prepare(candidates)).round(4)
    lo, hi = candidates.m3_score.min(), candidates.m3_score.max()
    candidates["m3_score_norm"] = ((candidates.m3_score - lo) / (hi - lo)).round(4)

    # ---------------- M5 optimiser
    nodes = build_demand_nodes(all_feats, master)
    rec, m5_metrics = optimise(candidates, nodes, master, mcfg)
    rec["shap_drivers"] = site_shap_drivers(model, prepare(rec))
    rec = explain_sites(rec, master, segs)
    dataset_tier = rec.action_recommendation.str.extract(r"^(Tier \d)")[0]
    m5_metrics["share_of_m5_sites_also_dataset_tier1"] = round(float((dataset_tier == "Tier 1").mean()), 3)
    m5_metrics["m5_sites_by_tier"] = rec.tier.value_counts().to_dict()
    rec_cols = ["rank", "tier", "station_id", "station_name", "district", "site_type", "candidate_type", "latitude",
                "longitude", "address", "covered_unmet_demand", "demand_within_5km", "m3_score", "m3_score_norm",
                "nearest_existing_charger_km", "nearest_dc_charger_km", "nearest_verified_charger_km",
                "existing_chargers_within_5km", "poi_density_1km", "grid_readiness_score",
                "land_availability_score", "distance_to_nearest_highway_km", "estimated_installation_cost",
                "ev_cagr_pct", "evs_per_charger_district", "selection_phase", "on_corridor_gap",
                "recommended_hardware", "action_recommendation", "why_this_site"]
    rec[rec_cols].to_csv(os.path.join(proc, RECOMMENDED_CSV), index=False)
    candidates["recommended"] = candidates.station_id.isin(rec.station_id).astype(int)
    candidates.to_csv(os.path.join(proc, CANDIDATES_CSV), index=False)

    # demand-gap surface (after-optimisation unmet demand is in nodes via optimiser? keep 'before')
    grid = demand_grid(nodes, cfg["analysis"]["demand_grid_deg"])
    with open(os.path.join(geo, "demand_grid.geojson"), "w", encoding="utf-8") as f:
        json.dump(grid, f, separators=(",", ":"))

    # ---------------- district outputs
    master["new_sites_recommended"] = master.district.map(rec.district.value_counts()).fillna(0).astype(int)
    master["why_this_district"] = [district_reason(r) for _, r in master.iterrows()]
    master.to_csv(os.path.join(proc, MASTER_DISTRICT_CSV), index=False)
    gap_cols = ["district", "priority_level", "gap_score", "total_district_ev_registrations", "ev_2030_low",
                "ev_2030_base", "ev_2030_high", "chargers_verified", "chargers_synthetic", "chargers_in_analysis",
                "existing_charging_points", "evs_per_charger_district", "chargers_per_100k_pop",
                "required_chargers_2030", "required_ac_2030", "required_dc_2030", "corridor_dc_needed", "gap",
                "gap_verified_only", "uncovered_demand_share", "corridor_gap_km", "new_sites_recommended",
                "why_this_district"]
    master.sort_values("gap_score", ascending=False)[gap_cols].to_csv(os.path.join(proc, GAP_CSV), index=False)

    # ---------------- metrics
    state = fc[fc.year.isin([fc.year.min(), target_year])].groupby(["year", "scenario"]).ev_total.sum().round(0)
    audit = load_json(os.path.join(art, "audit.json"), {})
    enrich = load_json(os.path.join(p(cfg["paths"]["interim_dir"]), "enrichment_report.json"), {})
    metrics = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "data": {"chargers_total": len(existing), "chargers_verified": int(existing.is_verified.sum()),
                 "chargers_synthetic": int((existing.data_origin == "synthetic").sum()),
                 "candidate_sites_used": len(candidates), "districts": len(master),
                 "include_synthetic_in_analysis": use_syn,
                 "live_fetch": enrich.get("enrichment", {}).get("live_fetch"),
                 "priority_score_linear_r2": audit.get("priority_score_linear_r2")},
        "m1_demand_forecast": {"algorithm": fc_bundle["algorithm"], "methods_used": fc_bundle["methods_used"],
                               "hyperparameters": mcfg["models"]["m1_demand_forecast"]["hyperparameters"],
                               "state_ev_total": {f"{y}_{s}": float(v) for (y, s), v in state.items()}},
        "m2_charger_requirement": {"algorithm": "rule_based", "hyperparameters": m2_hp,
                                   "state_required_2030": int(master.required_chargers_2030.sum()),
                                   "state_required_dc_2030": int(master.required_dc_2030.sum()),
                                   "state_existing_points": int(master.existing_charging_points.sum()),
                                   "state_gap_2030": int(master.gap.sum()),
                                   "state_gap_verified_only": int(master.gap_verified_only.sum()),
                                   "corridor_gap_segments": int(len(segs)),
                                   "corridor_dc_needed": int(corr_summary.dc_chargers_needed.sum())},
        "m3_site_ranker": m3_metrics,
        "m4_district_typology": m4_metrics,
        "m5_location_optimizer": m5_metrics,
    }
    save_json(metrics, os.path.join(art, "metrics.json"))
    logger.info("Training done. Metrics -> artifacts/metrics.json")
    return metrics


if __name__ == "__main__":
    m = run()
    print(json.dumps({k: m[k] for k in ["data", "m2_charger_requirement"]}, indent=2, default=str))
    print("M3 cv:", m["m3_site_ranker"]["cv_mean"], "| M5:", {k: m["m5_location_optimizer"][k] for k in
          ["demand_within_5km_of_charger_before", "demand_within_5km_of_charger_after", "share_of_m5_sites_also_dataset_tier1"]})
