"""
M1 - District x vehicle-class EV forecast 2025-2030 (known problem 5: no time series).

Default: logistic growth per district & class
    N(t) = K / (1 + ((K - N0) / N0) * exp(-r t))
    N0 = registrations in base year (dataset), r = ln(1 + CAGR) x scenario multiplier,
    K  = saturation_share_of_vehicles x vehicles_per_capita x population (split by class share).
Logistic (not plain CAGR) because 70 %/yr compounding for 5 years would exceed the total
vehicle fleet in some districts - growth has to slow down as EV share approaches saturation.

Upgrade: if monthly VAHAN CSVs exist in data/raw/vahan/ (district, month, ev_registrations)
with >= min_months per district, a GradientBoostingRegressor on lag features forecasts the
'base' scenario for those districts (low/high = scenario multipliers on the increments).
"""
import glob
import os

import numpy as np
import pandas as pd

from src.constant import VEHICLE_CLASSES
from src.logger import logger
from src.utils import load_config, load_model_config, p

CLASS_COLS = [c[0] for c in VEHICLE_CLASSES]
SHORT = {c[0]: c[3] for c in VEHICLE_CLASSES}


def logistic(n0, k, r, t):
    return k / (1 + ((k - n0) / n0) * np.exp(-r * t))


def weighted_demand(df, m2_hp, prefix="ev_"):
    """Weighted EVs with M2 weights (2W 0.3, 3W 0.6, 4W 1.0, commercial 1.5 by default)."""
    return sum(df[f"{prefix}{SHORT[col]}"] * m2_hp[wkey] for col, wkey, _, _ in VEHICLE_CLASSES)


def logistic_forecast(districts, hp, m2_hp):
    base, horizon = hp["base_year"], hp["horizon_years"]
    rows, params = [], {}
    for _, d in districts.iterrows():
        n0_tot = d[CLASS_COLS].sum()
        k_tot = hp["saturation_share_of_vehicles"] * hp["vehicles_per_capita"] * d.population
        k_tot = max(k_tot, 1.5 * n0_tot)  # guard: saturation must sit above today's stock
        r0 = np.log1p(d.ev_cagr_pct / 100)
        params[d.district] = {"K": float(k_tot), "r": float(r0), "N0": float(n0_tot)}
        for scen, mult in hp["scenarios"].items():
            for t in range(horizon + 1):
                row = {"district": d.district, "year": base + t, "scenario": scen, "method": "logistic"}
                for col in CLASS_COLS:
                    n0 = max(d[col], 1)
                    k = k_tot * n0 / n0_tot
                    row[f"ev_{SHORT[col]}"] = float(logistic(n0, k, r0 * mult, t))
                rows.append(row)
    fc = pd.DataFrame(rows)
    fc["ev_total"] = fc[[f"ev_{SHORT[c]}" for c in CLASS_COLS]].sum(axis=1)
    fc["weighted_ev"] = weighted_demand(fc, m2_hp)
    return fc, params


# ------------------------------------------------------------------ optional VAHAN upgrade
def load_monthly_vahan(cfg):
    files = glob.glob(os.path.join(p(cfg["paths"]["raw_vahan_dir"]), "*.csv"))
    if not files:
        return None
    v = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    v.columns = [c.strip().lower() for c in v.columns]
    need = {"district", "month", "ev_registrations"}
    if not need.issubset(v.columns):
        logger.warning(f"VAHAN files found but missing columns {need - set(v.columns)} - ignoring")
        return None
    v["month"] = pd.to_datetime(v.month)
    return v.groupby(["district", "month"], as_index=False).ev_registrations.sum()


def gbr_upgrade(fc, districts, cfg, mhp, m2_hp):
    """Replace logistic totals with GBR forecasts where monthly history is long enough."""
    from sklearn.ensemble import GradientBoostingRegressor
    up = mhp["upgrade_if_monthly_vahan"]
    v = load_monthly_vahan(cfg)
    if v is None:
        return fc, None
    counts = v.groupby("district").size()
    ok = counts[counts >= up["min_months_per_district"]].index
    if len(ok) == 0:
        logger.info("Monthly VAHAN present but < min_months per district - staying on logistic")
        return fc, None
    v = v[v.district.isin(ok)].sort_values(["district", "month"]).copy()
    v["code"] = v.district.astype("category").cat.codes
    g = v.groupby("district").ev_registrations
    for lag in (1, 2, 3, 12):
        v[f"lag{lag}"] = g.shift(lag)
    v["moy"] = v.month.dt.month
    v["t"] = v.groupby("district").cumcount()
    feats = ["code", "moy", "t", "lag1", "lag2", "lag3", "lag12"]
    train = v.dropna(subset=feats)
    model = GradientBoostingRegressor(random_state=42, **up["hyperparameters"]).fit(train[feats], train.ev_registrations)
    logger.info(f"M1 upgrade: GradientBoostingRegressor {up['hyperparameters']} on {len(ok)} districts")

    hp = mhp["hyperparameters"]
    fc = fc.copy()
    for dist in ok:
        hist = v[v.district == dist].copy()
        series = list(hist.ev_registrations.values)
        code, last = hist.code.iloc[0], hist.month.iloc[-1]
        months = pd.date_range(last + pd.offsets.MonthBegin(1), periods=12 * hp["horizon_years"], freq="MS")
        preds = []
        for i, m in enumerate(months):
            x = pd.DataFrame([[code, m.month, len(series), series[-1], series[-2], series[-3], series[-12]]], columns=feats)
            yhat = max(0.0, float(model.predict(x)[0]))
            series.append(yhat)
            preds.append((m.year, yhat))
        add = pd.DataFrame(preds, columns=["year", "new"]).groupby("year").new.sum().cumsum()
        drow = districts.set_index("district").loc[dist]
        shares = drow[CLASS_COLS] / drow[CLASS_COLS].sum()
        for scen, mult in hp["scenarios"].items():
            for yr in fc[(fc.district == dist) & (fc.scenario == scen)].year:
                total = drow[CLASS_COLS].sum() + mult * float(add[add.index <= yr].iloc[-1] if (add.index <= yr).any() else 0.0)
                mask = (fc.district == dist) & (fc.scenario == scen) & (fc.year == yr)
                for col in CLASS_COLS:
                    fc.loc[mask, f"ev_{SHORT[col]}"] = total * shares[col]
                fc.loc[mask, "method"] = "gbr_monthly_vahan"
    fc["ev_total"] = fc[[f"ev_{SHORT[c]}" for c in CLASS_COLS]].sum(axis=1)
    fc["weighted_ev"] = weighted_demand(fc, m2_hp)
    return fc, model


def forecast(districts, cfg=None, mcfg=None):
    cfg, mcfg = cfg or load_config(), mcfg or load_model_config()
    m1 = mcfg["models"]["m1_demand_forecast"]
    m2_hp = mcfg["models"]["m2_charger_requirement"]["hyperparameters"]
    logger.info(f"M1 algorithm={m1['algorithm']} hyperparameters={m1['hyperparameters']}")
    fc, params = logistic_forecast(districts, m1["hyperparameters"], m2_hp)
    fc, gbr = gbr_upgrade(fc, districts, cfg, m1, m2_hp)
    target = m1["hyperparameters"]["base_year"] + m1["hyperparameters"]["horizon_years"]
    wide = fc[fc.year == target].pivot(index="district", columns="scenario", values="ev_total")
    wide.columns = [f"ev_{target}_{c}" for c in wide.columns]
    bundle = {"algorithm": m1["algorithm"], "params": params, "gbr_model": gbr,
              "methods_used": fc.method.unique().tolist()}
    return fc, wide.round(0).reset_index(), bundle
