"""
Add new data and rebuild everything.

Two upload types:
  vahan     monthly VAHAN export  -> data/raw/vahan/          columns: district, month (YYYY-MM), ev_registrations
  chargers  extra verified chargers -> data/raw/chargers/user_uploads/
            columns: station_name, latitude, longitude, charger_type [, connector_count, rated_power_kw]

CLI:   python upload_data.py vahan  my_vahan.csv
       python upload_data.py chargers new_chargers.csv
       python upload_data.py rebuild            (just re-run both pipelines)
The Flask /upload page calls the same functions.
"""
import os
import sys
from datetime import datetime

import pandas as pd

from src.utils import load_config, p

REQUIRED = {
    "vahan": {"district", "month", "ev_registrations"},
    "chargers": {"station_name", "latitude", "longitude", "charger_type"},
}


def validate(kind, path):
    if kind not in REQUIRED:
        raise ValueError(f"Unknown upload type '{kind}'. Use one of {list(REQUIRED)}.")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED[kind] - set(df.columns)
    if missing:
        raise ValueError(f"{os.path.basename(path)} is missing columns: {', '.join(sorted(missing))}")
    if kind == "vahan":
        pd.to_datetime(df.month)  # raises if months are unreadable
        if (df.ev_registrations < 0).any():
            raise ValueError("ev_registrations must be >= 0")
    else:
        b = load_config()["geography"]["bbox"]
        bad = ~(df.latitude.between(b["min_lat"], b["max_lat"]) & df.longitude.between(b["min_lon"], b["max_lon"]))
        if bad.any():
            raise ValueError(f"{int(bad.sum())} rows have coordinates outside Maharashtra")
    return df


def save_upload(kind, path):
    df = validate(kind, path)
    cfg = load_config()
    dest_dir = p(cfg["paths"]["raw_vahan_dir"]) if kind == "vahan" else os.path.join(p(cfg["paths"]["raw_chargers_dir"]), "user_uploads")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, f"{kind}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    df.to_csv(dest, index=False) if path != dest else None
    return dest, len(df)


def rebuild():
    from src.pipeline import integration_pipeline, train_pipeline
    integration_pipeline.run()
    return train_pipeline.run()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "rebuild":
        rebuild()
    elif len(sys.argv) == 3:
        dest, n = save_upload(sys.argv[1], sys.argv[2])
        print(f"Saved {n} rows -> {dest}. Rebuilding...")
        rebuild()
    else:
        print(__doc__)
