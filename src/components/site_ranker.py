"""
M3 - Site-suitability ranker: LightGBM regressor (fallback RandomForest) predicting
site_deployment_priority_score, validated with GroupKFold by district + SHAP.

Honest caveat (known problem 6): the audit shows the target is ~99% a linear formula of the
raw columns, so this model mostly re-learns that formula. We still use it as a smooth,
explainable suitability signal - but the final 'where to build' list comes from the
coverage optimiser (M5), which does not depend on this target.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from src.logger import logger

FEATURES = [
    # site-level
    "distance_to_nearest_highway_km", "distance_to_nearest_substation_km", "grid_readiness_score",
    "land_availability_score", "traffic_or_activity_proxy", "estimated_installation_cost",
    "rated_power_kw", "connector_count", "nearest_existing_charger_km", "nearest_dc_charger_km",
    "existing_chargers_within_5km", "poi_density_1km", "site_type_code",
    # district-level
    "log_weighted_ev_demand", "ev_cagr_pct", "urban_population_share", "population_density",
    "demand_density", "evs_per_charger_district",
]

LABELS = {  # human-readable names for SHAP / explanations
    "distance_to_nearest_highway_km": "highway distance", "distance_to_nearest_substation_km": "substation distance",
    "grid_readiness_score": "grid readiness", "land_availability_score": "land availability",
    "traffic_or_activity_proxy": "traffic/activity", "estimated_installation_cost": "installation cost",
    "rated_power_kw": "rated power", "connector_count": "connectors",
    "nearest_existing_charger_km": "distance to nearest charger", "nearest_dc_charger_km": "distance to nearest DC",
    "existing_chargers_within_5km": "chargers within 5 km", "poi_density_1km": "POI density",
    "site_type_code": "site type", "log_weighted_ev_demand": "district EV demand", "ev_cagr_pct": "EV growth (CAGR)",
    "urban_population_share": "urban share", "population_density": "population density",
    "demand_density": "demand density", "evs_per_charger_district": "EVs per charger (district)",
}

SITE_TYPES = ["Bus/Transit hub", "Urban commercial hub", "Tourist/Activity centre", "Highway corridor",
              "Fuel station retrofit", "Mall/Parking complex", "Residential cluster"]


def prepare(df):
    X = df.copy()
    X["site_type_code"] = X.site_type.map({t: i for i, t in enumerate(SITE_TYPES)}).fillna(-1)
    X["log_weighted_ev_demand"] = np.log1p(X.weighted_ev_demand)
    return X[FEATURES].astype(float)


def _make_model(m3):
    try:
        if m3["algorithm"] != "LGBMRegressor":
            raise ImportError
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=42, **m3["hyperparameters"]), "LGBMRegressor", m3["hyperparameters"]
    except ImportError:
        hp = m3["fallback_hyperparameters"]["RandomForestRegressor"]
        return RandomForestRegressor(random_state=42, **hp), "RandomForestRegressor", hp


def _metrics(y, yhat):
    return {"rmse": float(np.sqrt(mean_squared_error(y, yhat))), "mae": float(mean_absolute_error(y, yhat)),
            "r2": float(r2_score(y, yhat)), "spearman": float(spearmanr(y, yhat).correlation)}


def train_ranker(train_df, mcfg, artifacts_dir):
    m3, val = mcfg["models"]["m3_site_ranker"], mcfg["validation"]
    X, y, groups = prepare(train_df), train_df[m3["target"]].values, train_df[val["group_column"]].values
    model, algo, hp = _make_model(m3)
    logger.info(f"M3 algorithm={algo} hyperparameters={hp}")

    # ---- GroupKFold: whole districts are held out -> no leakage of repeated district columns
    folds, oof = [], np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=val["n_splits"]).split(X, y, groups)):
        m, _, _ = _make_model(m3)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
        fm = _metrics(y[te], oof[te])
        fm["held_out_districts"] = sorted(set(groups[te]))
        folds.append(fm)
    cv = {k: round(float(np.mean([f[k] for f in folds])), 4) for k in val["metrics"]}
    cv_std = {k: round(float(np.std([f[k] for f in folds])), 4) for k in val["metrics"]}
    pooled = {k: round(v, 4) for k, v in _metrics(y, oof).items()}
    logger.info(f"M3 GroupKFold mean={cv} pooled-OOF={pooled}")

    model.fit(X, y)
    shap_info = _shap(model, X, algo, m3, artifacts_dir)
    metrics = {"algorithm": algo, "hyperparameters": hp, "target": m3["target"], "n_train": len(y),
               "validation": val["strategy"], "n_splits": val["n_splits"], "cv_mean": cv, "cv_std": cv_std,
               "pooled_oof": pooled,
               "folds": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()} for f in folds],
               **shap_info}
    return model, metrics


def _shap(model, X, algo, m3, artifacts_dir):
    """Global SHAP importance + summary plot (falls back to built-in importance)."""
    sample = X.sample(min(m3.get("shap_sample_size", 2000), len(X)), random_state=42)
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sv = shap.TreeExplainer(model).shap_values(sample)
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
        plt.figure()
        shap.summary_plot(sv, sample.rename(columns=LABELS), show=False, max_display=15)
        plt.title("M3 site ranker - SHAP summary")
        plt.tight_layout()
        plt.savefig(os.path.join(artifacts_dir, "shap.png"), dpi=130, bbox_inches="tight")
        plt.close()
        method = "shap.TreeExplainer"
    except Exception as e:  # shap missing -> model importance
        logger.warning(f"SHAP unavailable ({e}); using feature_importances_")
        imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        method = "feature_importances_"
    imp = imp / imp.sum()
    district_level = ["log_weighted_ev_demand", "ev_cagr_pct", "urban_population_share", "population_density",
                      "demand_density", "evs_per_charger_district"]
    return {"explainability": method,
            "global_importance": {LABELS[k]: round(float(v), 4) for k, v in imp.items()},
            "share_of_importance_from_district_features": round(float(imp[district_level].sum()), 3)}


def site_shap_drivers(model, X, top=3):
    """Top positive drivers per row (for 'why this site' text)."""
    try:
        import shap
        sv = shap.TreeExplainer(model).shap_values(X)
        out = []
        for row in sv:
            idx = np.argsort(-row)[:top]
            out.append([LABELS[X.columns[i]] for i in idx if row[i] > 0])
        return out
    except Exception:
        return [[] for _ in range(len(X))]
