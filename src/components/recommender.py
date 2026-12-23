"""
"Why this site / why this district" - plain-English explanations built from the numbers.
Every sentence fragment maps to a column, so a judge can verify each claim.
"""
import numpy as np


def _fmt(n):
    n = float(n)
    return f"{n/1e5:.1f} lakh" if n >= 1e5 else f"{n:,.0f}"


def recommended_charger_mix(row):
    """Simple, explainable hardware rule for a recommended site."""
    if row.get("distance_to_nearest_highway_km", 99) <= 2 or row.get("site_type") in ("Highway corridor", "Fuel station retrofit"):
        return "DC fast (60 kW CCS-2) x2 + AC 7 kW x2"
    if row.get("site_type") in ("Bus/Transit hub",):
        return "DC 30 kW x1 + AC 3.3 kW (2W/3W) x4"
    return "AC 7.4 kW x4 + DC 30 kW x1"


def site_reason(r, med):
    parts = []
    if r.ev_cagr_pct >= med["ev_cagr_pct"]:
        parts.append(f"High EV growth (CAGR {r.ev_cagr_pct:.0f}%)")
    parts.append(f"only {int(r.district_chargers)} chargers in {r.district} "
                 f"({r.evs_per_charger_district:,.0f} EVs per charger)")
    if r.nearest_dc_charger_km > 5:
        parts.append(f"no DC fast charger within 5 km (nearest {r.nearest_dc_charger_km:.1f} km)")
    elif r.nearest_existing_charger_km > 2:
        parts.append(f"nearest charger {r.nearest_existing_charger_km:.1f} km away")
    parts.append(f"grid score {r.grid_readiness_score:.0f}")
    if r.get("on_corridor_gap"):
        parts.append(f"fills a {r.on_corridor_gap}")
    parts.append(f"serves ~{_fmt(r.demand_within_5km)} weighted EVs (2030) within 5 km")
    if r.poi_density_1km >= max(5, med["poi_density_1km"]):
        parts.append(f"busy spot ({int(r.poi_density_1km)} POIs within 1 km)")
    if r.get("shap_drivers"):
        parts.append("ML suitability {:.2f} driven by {}".format(r.m3_score, ", ".join(r.shap_drivers)))
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def district_reason(r):
    parts = [f"{_fmt(r.total_district_ev_registrations)} EVs today -> {_fmt(r.ev_2030_base)} by 2030 (base)",
             f"{int(r.chargers_in_analysis)} chargers ({int(r.chargers_verified)} verified)",
             f"{r.evs_per_charger_district:,.0f} EVs per charger",
             f"needs {int(r.required_chargers_2030):,} charging points by 2030, gap {int(r.gap):,}"]
    if r.corridor_gap_km > 0:
        parts.append(f"{r.corridor_gap_km:.0f} km of highway with no DC charger for >25 km")
    if r.uncovered_demand_share > 0.3:
        parts.append(f"{r.uncovered_demand_share*100:.0f}% of demand has no charger within 5 km")
    return "; ".join(parts) + "."


def explain_sites(rec, master, segs):
    rec = rec.copy()
    m = master.set_index("district")
    rec["district_chargers"] = rec.district.map(m.chargers_in_analysis)
    med = {"ev_cagr_pct": master.ev_cagr_pct.median(), "poi_density_1km": rec.poi_density_1km.median()}
    # flag sites within 2 km of a red highway gap segment
    rec["on_corridor_gap"] = ""
    if len(segs):
        from src.utils import make_tree, nearest_km
        pts = np.array([(la, lo, i) for i, s in segs.iterrows() for lo, la in s.coords])
        d, idx = nearest_km(make_tree(pts[:, 0], pts[:, 1]), rec.latitude, rec.longitude)
        names = [f"{segs.loc[int(pts[k, 2]), 'gap_km']:.0f} km gap on {segs.loc[int(pts[k, 2]), 'corridor_name']}"
                 for k in idx]
        rec["on_corridor_gap"] = np.where(d <= 2, names, "")
    rec["why_this_site"] = [site_reason(r, med) for _, r in rec.iterrows()]
    rec["recommended_hardware"] = [recommended_charger_mix(r) for _, r in rec.iterrows()]
    return rec
