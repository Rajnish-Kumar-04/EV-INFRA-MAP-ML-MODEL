"""
M5 - Greedy maximum-coverage location optimiser -> "predicted new charger locations".

Demand nodes : every de-duplicated candidate POI carries a share of its district's 2030
               weighted EV demand (share proportional to POI density around it).
Unmet demand : nodes > 5 km from any charger keep 100 % of their demand; nodes already
               near a charger keep only the share the district's existing points cannot serve.
Greedy loop  : repeatedly open the candidate that covers the most unmet demand within
               5 km (x suitability = 0.5 + 0.5 x M3 score), respecting
               - min 2 km spacing between new sites
               - skip candidates within 1 km of an existing charger
               - equity floor: each district with a gap first gets its best site
               Each opened site absorbs `coverage_decay` of the unmet demand around it
               (diminishing returns, so dense cities can get several sites).
This does NOT use site_deployment_priority_score directly -> non-circular when
suitability_weight = none.
"""
import numpy as np
import pandas as pd

from src.logger import logger
from src.utils import make_tree, neighbours_within_km, count_within_km

COVERAGE_DECAY = 0.5  # share of unmet demand a new site absorbs within its radius


def build_demand_nodes(nodes, master, target_col="weighted_ev_2030_base"):
    n = nodes[["station_id", "district", "latitude", "longitude", "poi_density_1km",
               "nearest_existing_charger_km", "nearest_verified_charger_km"]].copy()
    w = n.poi_density_1km + 1
    n["demand"] = w / n.district.map(w.groupby(n.district).sum()) * n.district.map(master.set_index("district")[target_col])
    served_share = (master.set_index("district").coverage_ratio.clip(upper=1)).to_dict()
    near = n.nearest_existing_charger_km <= 5
    n["unmet"] = np.where(near, n.demand * (1 - n.district.map(served_share)), n.demand)
    return n


def optimise(candidates, nodes, master, mcfg):
    m5 = mcfg["models"]["m5_location_optimizer"]
    hp = m5["hyperparameters"]
    logger.info(f"M5 algorithm={m5['algorithm']} hyperparameters={hp}")
    R, budget = hp["coverage_radius_km"], hp["new_sites_budget"]

    # Only VERIFIED chargers block a candidate: synthetic positions are approximate (they still
    # reduce demand through the district's served share, but must not knock out real sites).
    cand = candidates[candidates.nearest_verified_charger_km >= hp["exclude_if_existing_within_km"]].reset_index(drop=True)
    if hp["suitability_weight"] == "m3_score":
        suit = 0.5 + 0.5 * cand.m3_score_norm.values
    else:
        suit = np.ones(len(cand))

    node_tree = make_tree(nodes.latitude, nodes.longitude)
    cover = neighbours_within_km(node_tree, cand.latitude.values, cand.longitude.values, R)
    unmet = nodes.unmet.values.astype(float).copy()
    total_unmet0 = unmet.sum()
    open_ok = np.ones(len(cand), dtype=bool)
    cand_tree = make_tree(cand.latitude, cand.longitude)
    too_close = neighbours_within_km(cand_tree, cand.latitude.values, cand.longitude.values, hp["min_spacing_km"])

    # sparse candidate x node coverage matrix -> all gains in one matrix-vector product
    from scipy.sparse import csr_matrix
    rows = np.repeat(np.arange(len(cand)), [len(c) for c in cover])
    A = csr_matrix((np.ones(len(rows)), (rows, np.concatenate(cover))), shape=(len(cand), len(nodes)))

    chosen, gains, phases = [], [], []

    def gains_all():
        return (A @ unmet) * COVERAGE_DECAY * suit

    def gain(j):
        return unmet[cover[j]].sum() * COVERAGE_DECAY * suit[j]

    def open_site(j, phase):
        g = unmet[cover[j]].sum() * COVERAGE_DECAY
        unmet[cover[j]] *= (1 - COVERAGE_DECAY)
        open_ok[too_close[j]] = False
        chosen.append(j)
        gains.append(g)
        phases.append(phase)

    # phase 1 - equity floor: best site in every district that still has a gap
    gap_districts = master.loc[master.gap > 0].sort_values("gap_score", ascending=False).district
    for dist in gap_districts:
        for _ in range(hp["equity_floor_sites_per_district"]):
            if len(chosen) >= budget:
                break
            idx = np.where((cand.district.values == dist) & open_ok)[0]
            if len(idx):
                open_site(idx[np.argmax([gain(j) for j in idx])], "equity_floor")

    # phase 2 - pure greedy max coverage
    while len(chosen) < budget:
        g = np.where(open_ok, gains_all(), -1.0)
        if g.max() <= 0:
            break
        open_site(int(np.argmax(g)), "greedy")

    rec = cand.iloc[chosen].copy()
    rec["covered_unmet_demand"] = np.round(gains, 1)
    rec["selection_phase"] = phases
    # rank by marginal gain so tiers reflect impact (equity picks are ranked on their merit too)
    rec = rec.sort_values("covered_unmet_demand", ascending=False).reset_index(drop=True)
    rec["rank"] = np.arange(1, len(rec) + 1)
    t = hp["tiers"]
    rec["tier"] = np.where(rec["rank"] <= t["tier1"], "Tier 1",
                           np.where(rec["rank"] <= t["tier1"] + t["tier2"], "Tier 2", "Tier 3"))
    rec["demand_within_5km"] = [round(float(nodes.demand.values[cover[j]].sum()), 1) for j in chosen_sorted(rec, cand)]

    # before/after: share of demand with a charger (existing or new) within 5 km
    before = float(nodes.demand[nodes.nearest_existing_charger_km <= R].sum() / nodes.demand.sum())
    before_verified = float(nodes.demand[nodes.nearest_verified_charger_km <= R].sum() / nodes.demand.sum())
    new_tree = make_tree(rec.latitude, rec.longitude)
    near_new = count_within_km(new_tree, nodes.latitude.values, nodes.longitude.values, R) > 0
    after = float(nodes.demand[(nodes.nearest_existing_charger_km <= R) | near_new].sum() / nodes.demand.sum())
    metrics = {"algorithm": m5["algorithm"], "hyperparameters": hp, "coverage_decay": COVERAGE_DECAY,
               "sites_selected": len(rec), "candidates_eligible": int(len(cand)),
               "unmet_demand_absorbed_share": round(float(1 - unmet.sum() / total_unmet0), 3),
               "demand_within_5km_of_charger_before": round(before, 3),
               "demand_within_5km_of_verified_charger_before": round(before_verified, 3),
               "demand_within_5km_of_verified_or_new_after": round(float(nodes.demand[(nodes.nearest_verified_charger_km <= R) | near_new].sum() / nodes.demand.sum()), 3),
               "demand_within_5km_of_charger_after": round(after, 3),
               "districts_with_new_sites": int(rec.district.nunique()),
               "equity_floor_sites": int((rec.selection_phase == "equity_floor").sum())}
    logger.info(f"M5 selected {len(rec)} sites; demand within 5 km: {before:.1%} -> {after:.1%}")
    return rec, metrics


def chosen_sorted(rec, cand):
    """Map recommended rows back to candidate positions (after sorting)."""
    pos = {sid: i for i, sid in enumerate(cand.station_id.values)}
    return [pos[s] for s in rec.station_id.values]
