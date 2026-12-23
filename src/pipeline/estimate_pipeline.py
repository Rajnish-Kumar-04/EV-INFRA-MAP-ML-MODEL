"""
Estimate pipeline - the charger-requirement calculator behind /estimator and /api/estimate.

estimate(district="Pune" | "All", year=2030, evs_per_charger=20, scenario="base",
         include_synthetic=True)
-> EVs in that year, weighted EVs, required charging points (AC vs DC), corridor DC add-on,
   existing points, gap, plus a plain-English explanation.
"""
import math
import os

import pandas as pd

from src.components.gap_analysis import required_chargers
from src.constant import FORECAST_CSV, MASTER_DISTRICT_CSV
from src.utils import load_config, load_model_config, p


class Estimator:
    def __init__(self, cfg=None, mcfg=None):
        self.cfg, self.mcfg = cfg or load_config(), mcfg or load_model_config()
        proc = p(self.cfg["paths"]["processed_dir"])
        self.fc = pd.read_csv(os.path.join(proc, FORECAST_CSV))
        self.master = pd.read_csv(os.path.join(proc, MASTER_DISTRICT_CSV)).set_index("district")
        self.m2 = self.mcfg["models"]["m2_charger_requirement"]["hyperparameters"]

    @property
    def years(self):
        return sorted(self.fc.year.unique().tolist())

    def estimate(self, district="All", year=2030, evs_per_charger=None, scenario="base", include_synthetic=True):
        ratio = float(evs_per_charger or self.m2["evs_per_public_charger"])
        year = int(min(max(int(year), min(self.years)), max(self.years)))
        f = self.fc[(self.fc.year == year) & (self.fc.scenario == scenario)]
        dists = list(self.master.index) if district in (None, "", "All") else [district]
        f = f[f.district.isin(dists)]
        if f.empty:
            raise ValueError(f"Unknown district '{district}'")

        cols = [c for c in f.columns if c.startswith("ev_")]
        agg = f[cols + ["weighted_ev"]].sum()
        # requirement is computed per district then summed (ceil per district, like a planner would)
        req = req_dc = 0
        for _, r in f.iterrows():
            a, b, _ = required_chargers(r, self.m2, ratio)
            req, req_dc = req + a, req_dc + b
        m = self.master.loc[dists]
        corridor_dc = int(m.corridor_dc_needed.sum())
        existing_pts = int((m.charging_points_total if include_synthetic else m.charging_points_verified).sum())
        existing_st = int((m.chargers_total if include_synthetic else m.chargers_verified).sum())
        existing_dc = int((m.dc_chargers_total if include_synthetic else m.dc_chargers_verified).sum())
        total_req = req + corridor_dc
        gap = max(0, total_req - existing_pts)
        new_dc = max(0, req_dc + corridor_dc - existing_dc)
        new_ac = max(0, gap - new_dc)
        label = "Maharashtra (all districts)" if len(dists) > 1 else dists[0]
        expl = (f"{label}, {year} ({scenario} scenario): {agg.ev_total:,.0f} EVs -> {agg.weighted_ev:,.0f} weighted EVs "
                f"(2W x{self.m2['two_wheeler_weight']}, 3W x{self.m2['three_wheeler_weight']}, 4W x{self.m2['four_wheeler_weight']}, "
                f"commercial x{self.m2['commercial_weight']}). At {ratio:.0f} weighted EVs per public charger that needs "
                f"{req:,} charging points, plus {corridor_dc} DC chargers to close >{self.m2['highway_max_gap_km']} km "
                f"highway gaps = {total_req:,}. Existing: {existing_pts:,} points at {existing_st:,} stations "
                f"({'incl.' if include_synthetic else 'excl.'} synthetic estimates). Gap: {gap:,} "
                f"(~{new_ac:,} AC + {new_dc:,} DC fast).")
        return {
            "district": label, "year": year, "scenario": scenario, "evs_per_charger": ratio,
            "include_synthetic": include_synthetic,
            "ev_total": round(float(agg.ev_total)), "weighted_ev": round(float(agg.weighted_ev)),
            "ev_by_class": {c.replace("ev_", ""): round(float(agg[c])) for c in cols if c != "ev_total"},
            "required_chargers": int(total_req), "required_dc": int(req_dc + corridor_dc),
            "required_ac": int(req - req_dc), "corridor_dc_needed": corridor_dc,
            "existing_charging_points": existing_pts, "existing_stations": existing_st,
            "gap": int(gap), "recommended_new_ac": int(new_ac), "recommended_new_dc": int(new_dc),
            "coverage_pct": round(100 * existing_pts / total_req, 1) if total_req else 100.0,
            "explanation": expl,
        }

    def growth_series(self, district="All"):
        f = self.fc if district in (None, "", "All") else self.fc[self.fc.district == district]
        s = f.groupby(["scenario", "year"]).ev_total.sum().round(0).unstack(0)
        return {"years": s.index.tolist(), **{c: s[c].tolist() for c in s.columns}}


if __name__ == "__main__":
    e = Estimator()
    print(e.estimate("Pune", 2030, 20)["explanation"])
    print(e.estimate("All", 2028, 30, "high")["explanation"])
