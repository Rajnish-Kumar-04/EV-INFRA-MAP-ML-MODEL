"""
M2 - Rule-based charger requirement + gap analysis.

District rule : required_chargers(Y) = weighted_EVs(Y) / evs_per_public_charger
                weighted_EVs = 0.3*2W + 0.6*3W + 1.0*4W + 1.5*commercial   (model.yaml)
                AC/DC split  = sum(class weighted EVs x dc_share_by_class) / ratio
Corridor rule : along every highway corridor no stretch longer than highway_max_gap_km
                without a DC charger (chargers within highway_on_road_tolerance_km of the schematic line count).
                Each gap of G km needs ceil(G / 25) - 1 extra DC chargers.
Gap           : required (district + corridor) - existing charging points
gap_score     : 0-100 composite of percentile ranks (see GAP_SCORE_WEIGHTS)
"""
import math

import numpy as np
import pandas as pd

from src.components.data_ingestion import sample_corridor, assign_district
from src.constant import VEHICLE_CLASSES
from src.logger import logger
from src.utils import make_tree, nearest_km


# composite gap_score: which signals and how much (all percentile-ranked across districts)
GAP_SCORE_WEIGHTS = {"gap_per_100k_pop": 0.35, "evs_per_charger_district": 0.30,
                     "uncovered_demand_share": 0.20, "corridor_gap_km": 0.15}


def required_chargers(fc_row_like, m2_hp, ratio=None):
    """Required public charging points + AC/DC split from a forecast row (dict/Series)."""
    ratio = ratio or m2_hp["evs_per_public_charger"]
    dc = sum(fc_row_like[f"ev_{short}"] * m2_hp[wkey] * m2_hp["dc_share_by_class"][dkey]
             for _, wkey, dkey, short in VEHICLE_CLASSES)
    weighted = sum(fc_row_like[f"ev_{short}"] * m2_hp[wkey] for _, wkey, _, short in VEHICLE_CLASSES)
    req = math.ceil(weighted / ratio)
    req_dc = math.ceil(dc / ratio)
    return req, req_dc, req - req_dc


# ------------------------------------------------------------------ corridors
def corridor_gaps(corridors, existing, polygons, m2_hp):
    """Find >25 km stretches without a DC charger on each corridor."""
    max_gap = m2_hp["highway_max_gap_km"]
    on_road = m2_hp["highway_on_road_tolerance_km"]  # corridor lines are schematic -> generous snap
    dc = existing[existing.has_dc == 1]
    tree = make_tree(dc.latitude, dc.longitude)
    seg_rows, summary = [], []
    for cid, c in corridors.items():
        pts, chain = sample_corridor(c["coords"], 1.0)
        d, _ = nearest_km(tree, pts[:, 0], pts[:, 1])
        served = chain[d <= on_road]
        stops = np.unique(np.r_[0.0, served, chain[-1]])
        n_need, gap_km = 0, 0.0
        for a, b in zip(stops[:-1], stops[1:]):
            g = b - a
            if g > max_gap:
                need = math.ceil(g / max_gap) - 1
                n_need += need
                gap_km += g
                mask = (chain >= a) & (chain <= b)
                mid = pts[mask][len(pts[mask]) // 2]
                seg_rows.append({"corridor_id": cid, "corridor_name": c["name"], "from_km": round(a, 1),
                                 "to_km": round(b, 1), "gap_km": round(g, 1), "dc_chargers_needed": need,
                                 "coords": [[float(lo), float(la)] for la, lo in pts[mask]],
                                 "mid_lat": mid[0], "mid_lon": mid[1]})
        summary.append({"corridor_id": cid, "corridor_name": c["name"], "length_km": c["length_km"],
                        "km_within_reach_of_dc": int(len(np.unique(np.round(served)))),
                        "km_in_gaps": round(gap_km, 1), "share_in_gaps": round(gap_km / c["length_km"], 3),
                        "dc_chargers_needed": n_need})
    segs = pd.DataFrame(seg_rows)
    if not segs.empty:
        segs["district"] = assign_district(segs.mid_lat.values, segs.mid_lon.values, polygons)
    logger.info(f"Corridor rule ({max_gap} km): {len(segs)} gap segments, "
                f"{int(segs.dc_chargers_needed.sum()) if len(segs) else 0} DC chargers needed")
    return segs, pd.DataFrame(summary)


# ------------------------------------------------------------------ district gap
def pct_rank(s):
    return s.rank(pct=True, method="average")


def district_gap(master, fc, segs, demand_nodes, m2_hp, target_year, use_synthetic):
    d = master.copy()
    base = fc[(fc.year == target_year) & (fc.scenario == "base")].set_index("district")
    req = base.apply(lambda r: pd.Series(required_chargers(r, m2_hp), index=["req", "req_dc", "req_ac"]), axis=1)
    d = d.merge(req, left_on="district", right_index=True, how="left")
    d["weighted_ev_2030_base"] = d.district.map(base.weighted_ev).round(0)

    corr = segs.groupby("district").dc_chargers_needed.sum() if len(segs) else pd.Series(dtype=float)
    corr_km = segs.groupby("district").gap_km.sum() if len(segs) else pd.Series(dtype=float)
    d["corridor_dc_needed"] = d.district.map(corr).fillna(0).astype(int)
    d["corridor_gap_km"] = d.district.map(corr_km).fillna(0).round(1)

    pts = d.charging_points_total if use_synthetic else d.charging_points_verified
    d["existing_charging_points"] = pts
    d["required_chargers_2030"] = d.req + d.corridor_dc_needed
    d["required_dc_2030"] = d.req_dc + d.corridor_dc_needed
    d["required_ac_2030"] = d.req_ac
    d["gap"] = (d.required_chargers_2030 - pts).clip(lower=0).astype(int)
    d["gap_verified_only"] = (d.required_chargers_2030 - d.charging_points_verified).clip(lower=0).astype(int)
    d["coverage_ratio"] = (pts / d.required_chargers_2030).round(3)
    d["gap_per_100k_pop"] = (d.gap / d.population * 1e5).round(1)

    # share of the district's demand nodes (POIs) with no charger within 5 km
    un = demand_nodes.groupby("district").apply(
        lambda g: float((g.demand * (g.nearest_existing_charger_km > 5)).sum() / max(g.demand.sum(), 1e-9)),
        include_groups=False)
    d["uncovered_demand_share"] = d.district.map(un).fillna(1.0).round(3)

    score = sum(w * pct_rank(d[c]) for c, w in GAP_SCORE_WEIGHTS.items())
    d["gap_score"] = (100 * (score - score.min()) / (score.max() - score.min())).round(1)
    return d.drop(columns=["req", "req_dc", "req_ac"])
