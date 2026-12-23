"""Small helpers: YAML/JSON/pickle IO and fast haversine neighbour queries."""
import json
import os
import pickle

import numpy as np
import yaml
from sklearn.neighbors import BallTree

from src.constant import CONFIG_PATH, MODEL_CONFIG_PATH, ROOT_DIR, EARTH_RADIUS_KM


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config():
    return load_yaml(CONFIG_PATH)


def load_model_config():
    return load_yaml(MODEL_CONFIG_PATH)


def p(rel_path):
    """Resolve a path from config (relative to project root)."""
    return os.path.join(ROOT_DIR, rel_path)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_object(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_object(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------- geo helpers ----------------
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def make_tree(lat, lon):
    """BallTree on (lat, lon) in radians with the haversine metric."""
    return BallTree(np.radians(np.c_[lat, lon]), metric="haversine")


def nearest_km(tree, lat, lon):
    """Distance (km) and index of nearest point in tree for each query point."""
    d, i = tree.query(np.radians(np.c_[lat, lon]), k=1)
    return d[:, 0] * EARTH_RADIUS_KM, i[:, 0]


def count_within_km(tree, lat, lon, radius_km):
    return tree.query_radius(np.radians(np.c_[lat, lon]), r=radius_km / EARTH_RADIUS_KM, count_only=True)


def neighbours_within_km(tree, lat, lon, radius_km):
    return tree.query_radius(np.radians(np.c_[lat, lon]), r=radius_km / EARTH_RADIUS_KM)


def dedup_within_m(df, radius_m, lat="latitude", lon="longitude", order=None):
    """Keep the first point of every cluster of points closer than radius_m.
    `order` (list of column names) decides which record wins (sorted first)."""
    if df.empty:
        return df.copy(), 0
    d = df.sort_values(order, ascending=False) if order else df
    d = d.reset_index(drop=True)
    tree = make_tree(d[lat].values, d[lon].values)
    nbrs = neighbours_within_km(tree, d[lat].values, d[lon].values, radius_m / 1000.0)
    keep = np.ones(len(d), dtype=bool)
    for i in range(len(d)):
        if keep[i]:
            for j in nbrs[i]:
                if j > i:
                    keep[j] = False
    return d[keep].reset_index(drop=True), int((~keep).sum())
