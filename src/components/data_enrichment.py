"""
STEP 2b - Enrichment (known problem 2: 181 existing chargers is an undercount).

  (a) try live sources: OpenChargeMap API + OSM Overpass (amenity=charging_station)
  (b) de-duplicate new points within 50 m of anything we already have
  (c) ONLY if still sparse (< sparse_fraction_threshold x official count), generate
      synthetic chargers calibrated on EV registrations / urban share / highway km (district)
      and highway proximity + activity (site placement).
      Every such row: data_origin="synthetic", confidence_score=0.25. Nothing is hidden:
      the UI shows verified-only and verified+synthetic numbers side by side.
"""
import json
import os
from datetime import date

import numpy as np
import pandas as pd
import requests

from src.components.data_ingestion import assign_district, sample_corridor
from src.logger import logger
from src.utils import load_config, p, make_tree, nearest_km, dedup_within_m, EARTH_RADIUS_KM

OUT_COLS = ["station_id", "station_name", "district", "site_type", "latitude", "longitude", "address",
            "operational_status", "charger_type", "has_dc", "has_ac", "connector_count", "rated_power_kw",
            "source_names", "source_record_ids", "last_verified_date", "data_origin", "confidence_score"]


# ------------------------------------------------------------------ (a) live sources
def _cache(cfg, name):
    return os.path.join(p(cfg["paths"]["raw_chargers_dir"]), name)


def fetch_osm(cfg):
    """OSM Overpass: all amenity=charging_station nodes/ways in Maharashtra."""
    cache = _cache(cfg, "osm_overpass_cache.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8")), "cache"
    q = """[out:json][timeout:60];
area["name"="Maharashtra"]["admin_level"="4"]->.mh;
(node["amenity"="charging_station"](area.mh); way["amenity"="charging_station"](area.mh););
out center tags;"""
    r = requests.post(cfg["enrichment"]["overpass_url"], data={"data": q}, timeout=cfg["enrichment"]["timeout_s"])
    r.raise_for_status()
    data = r.json()
    json.dump(data, open(cache, "w", encoding="utf-8"))
    return data, "live"


def fetch_ocm(cfg):
    """OpenChargeMap: POIs inside the state bounding box (free API key via env var)."""
    cache = _cache(cfg, "ocm_cache.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8")), "cache"
    b = cfg["geography"]["bbox"]
    params = {"output": "json", "countrycode": "IN", "maxresults": 5000, "compact": "true", "verbose": "false",
              "boundingbox": f"({b['min_lat']},{b['min_lon']}),({b['max_lat']},{b['max_lon']})"}
    key = os.environ.get(cfg["enrichment"]["ocm_api_key_env"], "")
    headers = {"X-API-Key": key} if key else {}
    r = requests.get(cfg["enrichment"]["ocm_url"], params=params, headers=headers,
                     timeout=cfg["enrichment"]["timeout_s"])
    r.raise_for_status()
    data = r.json()
    json.dump(data, open(cache, "w", encoding="utf-8"))
    return data, "live"


def _osm_to_df(data):
    rows = []
    for e in data.get("elements", []):
        lat = e.get("lat") or e.get("center", {}).get("lat")
        lon = e.get("lon") or e.get("center", {}).get("lon")
        t = e.get("tags", {})
        if lat is None:
            continue
        sockets = " ".join(k for k in t if k.startswith("socket:"))
        dc = any(s in sockets for s in ["ccs", "chademo", "gb_t"])
        ac = any(s in sockets for s in ["type2", "type1", "schuko", "bs1363"]) or not dc
        rows.append({"station_id": f"OSM-{e['type']}-{e['id']}", "station_name": t.get("name", t.get("operator", "OSM charging station")),
                     "latitude": lat, "longitude": lon, "address": t.get("addr:full", t.get("addr:street", "")),
                     "charger_type": "AC + DC" if (ac and dc) else ("DC Fast" if dc else "AC"),
                     "connector_count": int(t.get("capacity", 1)) if str(t.get("capacity", "1")).isdigit() else 1,
                     "rated_power_kw": np.nan, "source_names": "OpenStreetMap (live Overpass)",
                     "source_record_ids": f"OSM-{e['type']}-{e['id']}", "data_origin": "osm_live"})
    return pd.DataFrame(rows)


def _ocm_to_df(data):
    rows = []
    for poi in data:
        a = poi.get("AddressInfo", {})
        conns = poi.get("Connections") or []
        kw = [c.get("PowerKW") for c in conns if c.get("PowerKW")]
        dc = any((c.get("LevelID") == 3) or ((c.get("PowerKW") or 0) >= 25) for c in conns)
        ac = any((c.get("PowerKW") or 0) < 25 for c in conns) or not dc
        rows.append({"station_id": f"OCM-{poi.get('ID')}", "station_name": a.get("Title", "OCM station"),
                     "latitude": a.get("Latitude"), "longitude": a.get("Longitude"), "address": a.get("AddressLine1", ""),
                     "charger_type": "AC + DC" if (ac and dc) else ("DC Fast" if dc else "AC"),
                     "connector_count": max(1, sum((c.get("Quantity") or 1) for c in conns)),
                     "rated_power_kw": max(kw) if kw else np.nan, "source_names": "OpenChargeMap (live API)",
                     "source_record_ids": f"OCM-{poi.get('ID')}", "data_origin": "ocm_live"})
    return pd.DataFrame(rows)


def fetch_live_chargers(cfg, polygons):
    frames, log = [], {}
    for name, fn, conv in [("osm", fetch_osm, _osm_to_df), ("ocm", fetch_ocm, _ocm_to_df)]:
        try:
            data, how = fn(cfg)
            d = conv(data)
            log[name] = f"{how}: {len(d)} points"
            frames.append(d)
        except Exception as e:  # network blocked / no key / API down -> carry on
            log[name] = f"unavailable ({type(e).__name__})"
    logger.info(f"Live fetch: {log}")
    if not frames or all(f.empty for f in frames):
        return pd.DataFrame(), log
    live = pd.concat(frames, ignore_index=True).dropna(subset=["latitude", "longitude"])
    b = cfg["geography"]["bbox"]
    live = live[live.latitude.between(b["min_lat"], b["max_lat"]) & live.longitude.between(b["min_lon"], b["max_lon"])]
    live["district"] = assign_district(live.latitude.values, live.longitude.values, polygons)
    # keep only points actually inside Maharashtra polygons (bbox also covers parts of neighbours)
    import shapely
    union = shapely.union_all(list(polygons.values()))
    live = live[shapely.contains_xy(union, live.longitude.values, live.latitude.values)]
    return live, log


def load_user_uploads(cfg, polygons):
    import glob
    from src.components.data_cleaning import normalise_charger_type
    files = glob.glob(os.path.join(p(cfg["paths"]["raw_chargers_dir"]), "user_uploads", "*.csv"))
    if not files:
        return pd.DataFrame()
    u = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    u.columns = [c.strip().lower() for c in u.columns]
    u["charger_type"] = u.charger_type.map(normalise_charger_type)
    u["has_dc"] = u.charger_type.ne("AC").astype(int)
    u["has_ac"] = u.charger_type.ne("DC Fast").astype(int)
    u["connector_count"] = u.get("connector_count", pd.Series(2, index=u.index)).fillna(2)
    u["rated_power_kw"] = u.get("rated_power_kw", pd.Series(np.nan, index=u.index))
    u["district"] = assign_district(u.latitude.values, u.longitude.values, polygons)
    u["station_id"] = [f"UPL-{i+1:05d}" for i in range(len(u))]
    u["site_type"], u["address"] = "Unknown", u.get("address", "")
    u["operational_status"] = "Operational (user upload)"
    u["source_names"], u["source_record_ids"] = "User upload", ""
    u["last_verified_date"] = pd.Timestamp(date.today())
    u["data_origin"], u["confidence_score"] = "user_upload", 0.8
    u, _ = dedup_within_m(u, cfg["cleaning"]["dedup_radius_m"])
    logger.info(f"User-uploaded chargers: {len(u)}")
    return u


# ------------------------------------------------------------------ (c) synthetic
def highway_km_by_district(corridors, polygons):
    pts, km = [], []
    for c in corridors.values():
        xy, chain = sample_corridor(c["coords"], 1.0)
        pts.append(xy)
        km.append(np.diff(chain, append=chain[-1]))
    xy = np.vstack(pts)
    seg = np.concatenate(km)
    dist = assign_district(xy[:, 0], xy[:, 1], polygons)
    return pd.Series(seg, index=dist).groupby(level=0).sum().round(1)


def synthesise(existing, candidates_all, districts, n_target, cfg, polygons, rng):
    """Allocate n_target synthetic chargers to districts with a transparent weighted share
    (EV registrations, urban population, highway km - weights in config.yaml), then place each
    near a realistic anchor (candidate POI) in that district.

    Why not fit a model on the 174 verified chargers? They are a biased sample (77 of them are
    in Pune because OCM/OSM coverage is best there); a fitted model would copy that bias."""
    d = districts.copy()
    d["verified"] = d.district.map(existing.district.value_counts()).fillna(0)
    w = cfg["enrichment"]["synthetic_allocation_weights"]
    urban_pop = d.population * d.urban_population_share / 100
    share = (w["ev_registrations"] * d.total_district_ev_registrations / d.total_district_ev_registrations.sum()
             + w["urban_population"] * urban_pop / urban_pop.sum()
             + w["highway_km"] * d.highway_km_in_district / d.highway_km_in_district.sum())
    share = share / share.sum()
    total = len(existing) + n_target
    want = (share * total)                                # expected stock per district
    extra = (want - d.verified).clip(lower=0)             # never remove real chargers
    alloc = np.floor(extra / extra.sum() * n_target).astype(int)
    rem = n_target - alloc.sum()
    alloc.iloc[np.argsort(-(extra / extra.sum() * n_target - alloc).values)[:rem]] += 1
    d["synthetic_alloc"] = alloc.values

    # sample charger attributes from the verified distribution
    proto = existing[["charger_type", "has_dc", "has_ac", "connector_count", "rated_power_kw"]].reset_index(drop=True)
    lo, hi = cfg["enrichment"]["synthetic_jitter_m"]
    rows, k = [], 0
    for _, r in d[d.synthetic_alloc > 0].iterrows():
        anchors = candidates_all[candidates_all.district == r.district]
        if anchors.empty:
            continue
        # highway proximity + activity make an anchor more likely (calibration knob)
        w = (anchors.traffic_or_activity_proxy.values + 1) * np.exp(-anchors.distance_to_nearest_highway_km.values / 10)
        idx = rng.choice(len(anchors), size=int(r.synthetic_alloc), replace=True, p=w / w.sum())
        for i in idx:
            a = anchors.iloc[i]
            for _try in range(10):  # jitter 200-900 m, keep inside the district polygon
                dist_km = rng.uniform(lo, hi) / 1000
                brg = rng.uniform(0, 2 * np.pi)
                lat = a.latitude + np.degrees(dist_km / EARTH_RADIUS_KM) * np.cos(brg)
                lon = a.longitude + np.degrees(dist_km / EARTH_RADIUS_KM) * np.sin(brg) / np.cos(np.radians(a.latitude))
                import shapely
                if shapely.contains_xy(polygons[r.district], lon, lat):
                    break
            k += 1
            pr = proto.iloc[rng.integers(len(proto))]
            rows.append({"station_id": f"SYN-{k:05d}", "station_name": f"Synthetic estimate #{k}",
                         "district": r.district, "site_type": a.site_type, "latitude": lat, "longitude": lon,
                         "address": f"near {a.station_name} (synthetic, not a real station)",
                         "operational_status": "Synthetic (estimated, unverified)",
                         "charger_type": pr.charger_type, "has_dc": pr.has_dc, "has_ac": pr.has_ac,
                         "connector_count": pr.connector_count, "rated_power_kw": pr.rated_power_kw,
                         "source_names": "Synthetic - calibrated to official MH count (Lok Sabha, Mar 2025)",
                         "source_record_ids": "", "last_verified_date": pd.NaT,
                         "data_origin": "synthetic", "confidence_score": cfg["confidence"]["synthetic"]})
    calib = {"allocation_weights": w, "allocation": d.set_index("district").synthetic_alloc.to_dict()}
    return pd.DataFrame(rows), calib


# ------------------------------------------------------------------ main
def enrich(existing, candidates_all, districts, polygons, cfg=None):
    cfg = cfg or load_config()
    ec = cfg["enrichment"]
    rng = np.random.default_rng(cfg["project"]["random_seed"])
    report = {"verified_from_dataset": len(existing)}

    # user-uploaded verified chargers (via /upload or upload_data.py)
    up = load_user_uploads(cfg, polygons)
    if not up.empty:
        d, _ = nearest_km(make_tree(existing.latitude, existing.longitude), up.latitude, up.longitude)
        up = up[d * 1000 >= cfg["cleaning"]["dedup_radius_m"]]
        existing = pd.concat([existing, up], ignore_index=True)
    report["user_uploaded_added"] = len(up)

    # (a) + (b) live sources, deduped against what we already have
    live_added = 0
    if ec["fetch_live"]:
        live, log = fetch_live_chargers(cfg, polygons)
        report["live_fetch"] = log
        if not live.empty:
            live, _ = dedup_within_m(live, cfg["cleaning"]["dedup_radius_m"])
            d, _ = nearest_km(make_tree(existing.latitude, existing.longitude), live.latitude, live.longitude)
            live = live[d * 1000 >= cfg["cleaning"]["dedup_radius_m"]].copy()
            live["has_dc"] = live.charger_type.ne("AC").astype(int)
            live["has_ac"] = live.charger_type.ne("DC Fast").astype(int)
            live["operational_status"] = "Operational (live source)"
            live["site_type"] = "Unknown"
            live["last_verified_date"] = pd.Timestamp(date.today())
            live["confidence_score"] = cfg["confidence"]["live_fetch"]
            existing = pd.concat([existing, live], ignore_index=True)
            live_added = len(live)
    else:
        report["live_fetch"] = "disabled in config"
    report["live_added_after_dedup"] = live_added

    # (c) synthetic, only if still sparse
    official = int(pd.read_csv(p(cfg["paths"]["raw_official_counts"])).query("geography=='Maharashtra'").value.iloc[0])
    verified = len(existing)
    report.update({"official_count": official, "verified_total": verified,
                   "verified_share_of_official": round(verified / official, 3)})
    if verified < ec["sparse_fraction_threshold"] * official:
        n_syn = official - verified
        syn, calib = synthesise(existing, candidates_all, districts, n_syn, cfg, polygons, rng)
        existing = pd.concat([existing, syn], ignore_index=True)
        report.update({"synthetic_added": len(syn), "synthetic_calibration": calib})
        logger.info(f"Still sparse ({verified}/{official}) -> generated {len(syn):,} SYNTHETIC chargers (flagged)")
    else:
        report["synthetic_added"] = 0
        logger.info("Coverage sufficient - no synthetic chargers generated")

    existing["is_verified"] = existing.data_origin.ne("synthetic").astype(int)
    existing["last_verified_date"] = pd.to_datetime(existing.last_verified_date).dt.date
    return existing[OUT_COLS + ["is_verified"]], report
