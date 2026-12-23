"""
STEP 1 - Data ingestion + audit.

* load_raw_dataset()      -> the hackathon CSV, untouched
* build_district_boundaries() -> 36-district GeoJSON (adds Mumbai Suburban)
* build_corridors()       -> simplified highway corridor lines (GeoJSON)
* run_audit()             -> docs/data_audit_report.md + artifacts/audit.json

Run:  python -m src.components.data_ingestion
"""
import json
import os

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape, mapping, LineString, Point

from src.constant import DISTRICT_COLS, EARTH_RADIUS_KM
from src.logger import logger
from src.utils import load_config, p, save_json, haversine_km


# ------------------------------------------------------------------ raw data
def load_raw_dataset(cfg=None):
    cfg = cfg or load_config()
    df = pd.read_csv(p(cfg["paths"]["raw_dataset"]))
    logger.info(f"Loaded raw dataset: {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df


# ------------------------------------------------------------------ boundaries
def _area_sqkm(geom):
    """Approximate geodesic area: local equirectangular projection around the centroid."""
    lat0 = np.radians(geom.centroid.y)
    k = np.pi / 180 * EARTH_RADIUS_KM
    proj = shapely.transform(geom, lambda xy: np.c_[xy[:, 0] * k * np.cos(lat0), xy[:, 1] * k])
    return float(proj.area)


def build_district_boundaries(cfg=None, write_static=True):
    """Combine DataMeet-derived district polygons (35, Mumbai merged, Palghar present)
    with Census-2011 Mumbai City / Mumbai Suburban polygons -> 36 districts."""
    cfg = cfg or load_config()
    name_map = cfg["geography"]["district_name_map"]
    main = json.load(open(p(cfg["paths"]["raw_boundaries_main"]), encoding="utf-8"))
    mumbai = json.load(open(p(cfg["paths"]["raw_boundaries_mumbai"]), encoding="utf-8"))

    feats = []
    for f in main["features"]:
        name = f["properties"]["district"]
        if name == "Mumbai":          # replaced by the two Census polygons below
            continue
        feats.append((name_map.get(name, name), shape(f["geometry"])))
    for f in mumbai["features"]:
        name = f["properties"]["district"]
        feats.append((name_map.get(name, name), shape(f["geometry"])))

    tol = cfg["geography"]["simplify_tolerance_deg"]
    out, rows = [], []
    for name, geom in feats:
        geom = shapely.make_valid(geom)
        area = _area_sqkm(geom)
        rows.append({"district": name, "area_sqkm": round(area, 1),
                     "centroid_lat": geom.centroid.y, "centroid_lon": geom.centroid.x})
        simple = geom.simplify(tol, preserve_topology=True)
        out.append({"type": "Feature", "properties": {"district": name, "area_sqkm": round(area, 1)},
                    "geometry": mapping(simple)})
    gj = {"type": "FeatureCollection", "features": out}
    if write_static:
        path = os.path.join(p(cfg["paths"]["static_geo_dir"]), "districts.geojson")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(gj, fh, separators=(",", ":"))
    logger.info(f"District boundaries ready: {len(out)} districts")
    return pd.DataFrame(rows), dict(feats)


def assign_district(lat, lon, polygons):
    """Point-in-polygon district assignment; points outside every polygon
    (e.g. on the coastline) get the nearest polygon."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    result = np.array([None] * len(lat), dtype=object)
    for name, geom in polygons.items():
        inside = shapely.contains_xy(geom, lon, lat)
        result[inside & (result == None)] = name  # noqa: E711
    missing = np.where(result == None)[0]  # noqa: E711
    if len(missing):
        names = list(polygons)
        for i in missing:
            pt = Point(lon[i], lat[i])
            result[i] = min(names, key=lambda n: polygons[n].distance(pt))
    return result


# ------------------------------------------------------------------ corridors
def build_corridors(cfg=None, write_static=True):
    """Simplified highway corridors: straight segments between waypoint towns.
    Returns dict corridor_id -> {name, coords[(lat,lon)], length_km}."""
    cfg = cfg or load_config()
    wp = pd.read_csv(p(cfg["paths"]["raw_corridors"])).sort_values(["corridor_id", "seq"])
    corridors = {}
    for cid, g in wp.groupby("corridor_id", sort=False):
        coords = list(zip(g.lat, g.lon))
        length = float(sum(haversine_km(a[0], a[1], b[0], b[1]) for a, b in zip(coords[:-1], coords[1:])))
        corridors[cid] = {"name": g.corridor_name.iloc[0], "coords": coords, "length_km": round(length, 1)}
    if write_static:
        gj = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"corridor_id": cid, "name": c["name"], "length_km": c["length_km"]},
             "geometry": mapping(LineString([(lo, la) for la, lo in c["coords"]]))}
            for cid, c in corridors.items()]}
        path = os.path.join(p(cfg["paths"]["static_geo_dir"]), "highways.geojson")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(gj, fh)
    logger.info(f"Corridors ready: {len(corridors)} lines, {sum(c['length_km'] for c in corridors.values()):,.0f} km")
    return corridors


def sample_corridor(coords, step_km=1.0):
    """Points every ~step_km along a polyline, with cumulative chainage (km)."""
    pts, chain = [], []
    run = 0.0
    for (la1, lo1), (la2, lo2) in zip(coords[:-1], coords[1:]):
        seg = float(haversine_km(la1, lo1, la2, lo2))
        n = max(1, int(np.ceil(seg / step_km)))
        for k in range(n):
            t = k / n
            pts.append((la1 + t * (la2 - la1), lo1 + t * (lo2 - lo1)))
            chain.append(run + t * seg)
        run += seg
    pts.append(coords[-1])
    chain.append(run)
    return np.array(pts), np.array(chain)


# ------------------------------------------------------------------ audit
def run_audit(cfg=None):
    """Data audit: answers 'what is wrong with this dataset?' before any modelling."""
    cfg = cfg or load_config()
    df = load_raw_dataset(cfg)
    _, polygons = build_district_boundaries(cfg, write_static=False)
    bbox = cfg["geography"]["bbox"]
    existing_vals = cfg["cleaning"]["existing_status_values"]

    is_existing = df.operational_status.isin(existing_vals)
    poly_district = assign_district(df.latitude.values, df.longitude.values, polygons)
    label_vs_polygon = (poly_district != df.district.values)
    mumbai_city_rows = df.district.eq("Mumbai City")
    in_suburban = mumbai_city_rows & (poly_district == "Mumbai Suburban")

    # Is site_deployment_priority_score a formula? (linear fit on the raw columns)
    from sklearn.linear_model import LinearRegression
    cand = df[~is_existing]
    num = ["distance_to_nearest_highway_km", "distance_to_nearest_substation_km", "grid_readiness_score",
           "land_availability_score", "traffic_or_activity_proxy", "estimated_installation_cost",
           "rated_power_kw", "connector_count"] + DISTRICT_COLS
    X = pd.get_dummies(cand[num + ["site_type"]], columns=["site_type"]).astype(float)
    Xs = (X - X.mean()) / X.std().replace(0, 1)          # scale for a numerically stable fit
    r2_linear = float(LinearRegression().fit(Xs, cand.site_deployment_priority_score)
                      .score(Xs, cand.site_deployment_priority_score))
    corr = cand[num].corrwith(cand.site_deployment_priority_score).sort_values(ascending=False)

    district_const = int((df.groupby("district")[DISTRICT_COLS].nunique() > 1).sum().sum())
    wd = df.groupby("district")[["est_district_2w_evs", "est_district_3w_evs", "est_district_4w_evs",
                                 "est_district_commercial_evs", "weighted_ev_demand"]].first()
    w, *_ = np.linalg.lstsq(wd.iloc[:, :4].values, wd.weighted_ev_demand.values, rcond=None)

    audit = {
        "rows": len(df), "columns": df.shape[1],
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_station_id": int(df.station_id.duplicated().sum()),
        "exact_duplicate_coordinates": int(df.duplicated(["latitude", "longitude"]).sum()),
        "outside_state_bbox": int((~df.latitude.between(bbox["min_lat"], bbox["max_lat"]) |
                                   ~df.longitude.between(bbox["min_lon"], bbox["max_lon"])).sum()),
        "operational_status_counts": df.operational_status.value_counts().to_dict(),
        "existing_rows": int(is_existing.sum()),
        "candidate_rows": int((~is_existing).sum()),
        "districts_in_dataset": int(df.district.nunique()),
        "districts_expected": 36,
        "missing_districts": sorted(set(polygons) - set(df.district)),
        "mumbai_city_rows_inside_mumbai_suburban_polygon": int(in_suburban.sum()),
        "district_label_differs_from_polygon": int(label_vs_polygon.sum()),
        "rows_per_district_top5": df.district.value_counts().head(5).to_dict(),
        "top3_share_of_candidates": round(float(cand.district.value_counts().head(3).sum() / len(cand)), 3),
        "existing_per_district": df[is_existing].district.value_counts().to_dict(),
        "district_columns_vary_within_district": district_const,
        "weighted_ev_demand_implied_weights_2w_3w_4w_com": [round(float(x), 3) for x in w],
        "priority_score_linear_r2": round(r2_linear, 4),
        "priority_score_top_correlations": corr.head(5).round(3).to_dict(),
        "priority_score_existing_rows_all_zero": bool((df[is_existing].site_deployment_priority_score == 0).all()),
        "charger_type_values": df.charger_type.value_counts().to_dict(),
        "source_names": df.source_names.value_counts().to_dict(),
        "last_verified_range": [df.last_verified_date.min(), df.last_verified_date.max()],
        "official_public_stations_mh": int(pd.read_csv(p(cfg["paths"]["raw_official_counts"]))
                                           .query("geography=='Maharashtra'").value.iloc[0]),
    }
    audit["verified_share_of_official"] = round(audit["existing_rows"] / audit["official_public_stations_mh"], 3)
    save_json(audit, os.path.join(p(cfg["paths"]["artifacts_dir"]), "audit.json"))
    _write_audit_md(audit, cfg)
    logger.info("Audit written to docs/data_audit_report.md and artifacts/audit.json")
    return audit


def _write_audit_md(a, cfg):
    lines = [
        "# Data audit report (auto-generated by `src/components/data_ingestion.py`)\n",
        f"Rows: **{a['rows']:,}**, columns: **{a['columns']}**, missing values: {a['missing_values_total']}, "
        f"duplicate station_id: {a['duplicate_station_id']}, exact duplicate coordinates: {a['exact_duplicate_coordinates']}, "
        f"outside state bbox: {a['outside_state_bbox']}.\n",
        "## Findings mapped to the known problems\n",
        f"1. **Existing vs candidate** - only **{a['existing_rows']}** rows are Operational / Partly Operational; "
        f"**{a['candidate_rows']:,}** are *Planned / Candidate* sites. They are split into two files and candidates are never counted as chargers.",
        f"2. **Undercount** - official count for Maharashtra is **{a['official_public_stations_mh']:,}** public stations "
        f"(Lok Sabha reply, Mar 2025); the dataset covers **{a['verified_share_of_official']*100:.1f}%** of that -> enrichment step needed.",
        f"3. **Repeated district columns** - the {len(DISTRICT_COLS)} district attributes are constant inside each district "
        f"(columns varying within a district: {a['district_columns_vary_within_district']}). Random CV would leak -> GroupKFold by district.",
        f"4. **Districts** - {a['districts_in_dataset']} of {a['districts_expected']} present; missing: {', '.join(a['missing_districts'])}. "
        f"{a['mumbai_city_rows_inside_mumbai_suburban_polygon']:,} 'Mumbai City' rows actually fall inside the Mumbai Suburban polygon. "
        f"Top-3 districts hold {a['top3_share_of_candidates']*100:.0f}% of candidates -> capped per district.",
        "5. **No time series** - one cumulative registration figure + `ev_cagr_pct` per district -> logistic growth forecast.",
        f"6. **Circular target** - a plain linear regression reproduces `site_deployment_priority_score` with R² = "
        f"**{a['priority_score_linear_r2']}**; strongest driver: `{list(a['priority_score_top_correlations'])[0]}`. "
        "The score is formula-derived, so the ML ranker can only re-learn the formula -> we also produce non-circular "
        "recommendations with a coverage optimiser. Existing rows all have score 0: "
        f"{a['priority_score_existing_rows_all_zero']}.",
        "",
        f"`weighted_ev_demand` implied weights (2W, 3W, 4W, commercial): {a['weighted_ev_demand_implied_weights_2w_3w_4w_com']} "
        "(our M2 uses the configurable weights in model.yaml instead).",
        "",
        "## Existing chargers per district (dataset)\n",
        "| District | Existing |", "|---|---|",
    ] + [f"| {k} | {v} |" for k, v in a["existing_per_district"].items()] + [
        "", "## Operational status values\n", "| Status | Rows |", "|---|---|",
    ] + [f"| {k} | {v:,} |" for k, v in a["operational_status_counts"].items()]
    path = os.path.join(p(cfg["paths"]["docs_dir"]), "data_audit_report.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    a = run_audit()
    print(json.dumps({k: a[k] for k in ["existing_rows", "candidate_rows", "missing_districts",
                                         "mumbai_city_rows_inside_mumbai_suburban_polygon",
                                         "priority_score_linear_r2", "verified_share_of_official"]}, indent=2))
