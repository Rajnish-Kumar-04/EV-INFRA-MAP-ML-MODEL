"""
M4 - KMeans district typology -> Critical / Moderate / Adequate.

Features (model.yaml) are log-transformed where skewed and standardised. Clusters are
named by their mean gap_score: highest = Critical, lowest = Adequate. 'Adequate' is relative
to other Maharashtra districts, not an absolute statement that charging is sufficient.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.logger import logger
from src.utils import load_config


def cluster_districts(d, mcfg, cfg=None):
    cfg = cfg or load_config()
    m4 = mcfg["models"]["m4_district_typology"]
    logger.info(f"M4 algorithm={m4['algorithm']} hyperparameters={m4['hyperparameters']} features={m4['features']}")
    X = d[m4["features"]].astype(float).copy()
    for c in ["evs_per_charger_district", "chargers_per_100k_pop", "demand_density"]:
        if c in X:
            X[c] = np.log1p(X[c])
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(**m4["hyperparameters"]).fit(Xs)
    d = d.copy()
    d["cluster"] = km.labels_
    order = d.groupby("cluster").gap_score.mean().sort_values(ascending=False).index
    labels = cfg["analysis"]["priority_labels"]
    d["priority_level"] = d.cluster.map({c: labels[i] for i, c in enumerate(order)})
    sil = float(silhouette_score(Xs, km.labels_))
    logger.info(f"M4 silhouette={sil:.3f}; counts={d.priority_level.value_counts().to_dict()}")
    metrics = {"algorithm": m4["algorithm"], "hyperparameters": m4["hyperparameters"],
               "silhouette": round(sil, 3), "counts": d.priority_level.value_counts().to_dict(),
               "cluster_means": d.groupby("priority_level")[list(dict.fromkeys(m4["features"] + ["gap_score"]))].mean().round(2).to_dict("index")}
    return d, km, metrics
