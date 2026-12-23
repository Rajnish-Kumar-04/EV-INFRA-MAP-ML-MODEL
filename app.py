"""
EV Infra Map India - Flask web platform (Maharashtra demo).

Run:  python app.py        then open http://127.0.0.1:5000
Pages: /  /map  /dashboard  /estimator  /methodology
API  : /api/chargers /api/candidates /api/districts /api/summary /api/estimate
       /api/corridors /api/recommendations /api/growth /api/heat /api/metrics  + POST /upload
"""
import os
import tempfile

import markdown
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, redirect, url_for, send_from_directory, flash

from src.constant import (ROOT_DIR, EXISTING_CSV, CANDIDATES_CSV, MASTER_DISTRICT_CSV, RECOMMENDED_CSV,
                          CORRIDOR_CSV)
from src.logger import logger
from src.pipeline.estimate_pipeline import Estimator
from src.utils import load_config, load_model_config, load_json, p

cfg = load_config()
app = Flask(__name__)
app.secret_key = "evinfra-hackathon"          # only used for flash messages
app.config["MAX_CONTENT_LENGTH"] = cfg["app"]["upload_max_mb"] * 1024 * 1024


class Store:
    """All processed data held in memory (small enough for a demo)."""

    def load(self):
        proc = p(cfg["paths"]["processed_dir"])
        if not os.path.exists(os.path.join(proc, RECOMMENDED_CSV)):
            raise SystemExit("Processed data missing. Run:  python -m src.pipeline.integration_pipeline "
                             "&& python -m src.pipeline.train_pipeline")
        self.chargers = pd.read_csv(os.path.join(proc, EXISTING_CSV))
        self.candidates = pd.read_csv(os.path.join(proc, CANDIDATES_CSV))
        self.districts = pd.read_csv(os.path.join(proc, MASTER_DISTRICT_CSV))
        self.recs = pd.read_csv(os.path.join(proc, RECOMMENDED_CSV))
        self.corridors = pd.read_csv(os.path.join(proc, CORRIDOR_CSV))
        self.metrics = load_json(os.path.join(p(cfg["paths"]["artifacts_dir"]), "metrics.json"), {})
        self.audit = load_json(os.path.join(p(cfg["paths"]["artifacts_dir"]), "audit.json"), {})
        self.est = Estimator(cfg, load_model_config())
        logger.info("Data loaded into the web app")


store = Store()
store.load()


def records(df):
    return df.replace({np.nan: None}).to_dict("records")


def district_arg():
    d = request.args.get("district", "All")
    return None if d in ("", "All", None) else d


def synth_arg():
    return request.args.get("synthetic", "1") not in ("0", "false", "no")


# ------------------------------------------------------------------ pages
@app.context_processor
def inject_globals():
    return {"district_names": sorted(store.districts.district), "years": store.est.years}


@app.route("/")
def index():
    return render_template("index.html", s=summary_dict(None, True), m=store.metrics)


@app.route("/map")
def map_page():
    return render_template("map.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", m=store.metrics)


@app.route("/estimator")
def estimator():
    m2 = load_model_config()["models"]["m2_charger_requirement"]["hyperparameters"]
    return render_template("estimator.html", a=cfg["analysis"], m2=m2)


@app.route("/methodology")
def methodology():
    docs = p(cfg["paths"]["docs_dir"])
    parts = []
    for name in ("methodology.md", "roadmap.md"):
        path = os.path.join(docs, name)
        if os.path.exists(path):
            parts.append(markdown.markdown(open(path, encoding="utf-8").read(), extensions=["tables", "toc"]))
    return render_template("methodology.html", body="<hr>".join(parts))


@app.route("/artifacts/<path:name>")
def artifacts(name):
    return send_from_directory(p(cfg["paths"]["artifacts_dir"]), name)


@app.route("/docs/<path:name>")
def docs(name):
    return send_from_directory(p(cfg["paths"]["docs_dir"]), name)


# ------------------------------------------------------------------ API
@app.route("/api/chargers")
def api_chargers():
    d = store.chargers
    if (dist := district_arg()):
        d = d[d.district == dist]
    origin = request.args.get("origin", "all")
    if origin == "verified":
        d = d[d.is_verified == 1]
    elif origin == "synthetic":
        d = d[d.is_verified == 0]
    cols = ["station_id", "station_name", "district", "latitude", "longitude", "charger_type", "has_dc",
            "connector_count", "rated_power_kw", "operational_status", "source_names", "data_origin",
            "confidence_score", "is_verified", "last_verified_date"]
    return jsonify(records(d[cols]))


@app.route("/api/candidates")
def api_candidates():
    d = store.candidates
    if (dist := district_arg()):
        d = d[d.district == dist]
    cols = ["station_id", "station_name", "district", "site_type", "candidate_type", "latitude", "longitude",
            "m3_score", "nearest_existing_charger_km", "nearest_dc_charger_km", "grid_readiness_score",
            "poi_density_1km", "recommended", "action_recommendation"]
    limit = int(request.args.get("limit", 10000))
    return jsonify(records(d.sort_values("m3_score", ascending=False)[cols].head(limit)))


@app.route("/api/districts")
def api_districts():
    return jsonify(records(store.districts.sort_values("gap_score", ascending=False)))


def summary_dict(dist, include_syn):
    d = store.districts if dist is None else store.districts[store.districts.district == dist]
    ch = d.chargers_total.sum() if include_syn else d.chargers_verified.sum()
    evs = d.total_district_ev_registrations.sum()
    ch_df = store.chargers if dist is None else store.chargers[store.chargers.district == dist]
    if not include_syn:
        ch_df = ch_df[ch_df.is_verified == 1]
    m5 = store.metrics.get("m5_location_optimizer", {})
    return {
        "scope": dist or "Maharashtra",
        "evs_today": int(evs), "ev_2030_base": int(d.ev_2030_base.sum()),
        "ev_2030_low": int(d.ev_2030_low.sum()), "ev_2030_high": int(d.ev_2030_high.sum()),
        "chargers": int(ch), "chargers_verified": int(d.chargers_verified.sum()),
        "chargers_synthetic": int(d.chargers_synthetic.sum()),
        "evs_per_charger": round(float(evs / max(ch, 1)), 1),
        "critical_districts": int((d.priority_level == "Critical").sum()),
        "required_2030": int(d.required_chargers_2030.sum()),
        "gap_2030": int(d.gap.sum() if include_syn else d.gap_verified_only.sum()),
        "new_sites": int(d.new_sites_recommended.sum()),
        "charger_type_mix": ch_df.charger_type.value_counts().to_dict(),
        "priority_counts": d.priority_level.value_counts().to_dict(),
        "coverage_verified_before": m5.get("demand_within_5km_of_verified_charger_before"),
        "coverage_verified_after": m5.get("demand_within_5km_of_verified_or_new_after"),
        "include_synthetic": include_syn,
    }


@app.route("/api/summary")
def api_summary():
    return jsonify(summary_dict(district_arg(), synth_arg()))


@app.route("/api/estimate")
def api_estimate():
    try:
        out = store.est.estimate(district=request.args.get("district", "All"),
                                 year=request.args.get("year", cfg["analysis"]["target_year"]),
                                 evs_per_charger=request.args.get("ratio"),
                                 scenario=request.args.get("scenario", "base"),
                                 include_synthetic=synth_arg())
        return jsonify(out)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/growth")
def api_growth():
    return jsonify(store.est.growth_series(request.args.get("district", "All")))


@app.route("/api/corridors")
def api_corridors():
    return jsonify({"corridors": records(store.corridors),
                    "highways_geojson": url_for("static", filename="geo/highways.geojson"),
                    "gaps_geojson": url_for("static", filename="geo/highway_gaps.geojson")})


@app.route("/api/recommendations")
def api_recommendations():
    d = store.recs
    if (dist := district_arg()):
        d = d[d.district == dist]
    if (tier := request.args.get("tier")):
        d = d[d.tier == tier]
    return jsonify(records(d))


@app.route("/api/heat")
def api_heat():
    """EV demand heat points: candidate POIs weighted by district 2030 demand share."""
    c = store.candidates
    w = (c.poi_density_1km + 1) * c.weighted_ev_demand
    w = (w / w.max()).round(3)
    return jsonify(np.c_[c.latitude.round(5), c.longitude.round(5), w].tolist())


@app.route("/api/metrics")
def api_metrics():
    return jsonify({"metrics": store.metrics, "audit": store.audit})


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return redirect(url_for("index") + "#upload")
    from upload_data import save_upload, rebuild
    f, kind = request.files.get("file"), request.form.get("kind", "vahan")
    if not f or not f.filename.lower().endswith(".csv"):
        flash("Choose a .csv file to upload.", "error")
        return redirect(url_for("index") + "#upload")
    tmp = os.path.join(tempfile.mkdtemp(), "upload.csv")
    f.save(tmp)
    try:
        dest, n = save_upload(kind, tmp)
        rebuild()
        store.load()
        flash(f"Added {n:,} rows from {f.filename} and rebuilt the analysis.", "ok")
    except Exception as e:
        flash(f"Upload rejected: {e}", "error")
    return redirect(url_for("index") + "#upload")


if __name__ == "__main__":
    app.run(host=cfg["app"]["host"], port=cfg["app"]["port"], debug=cfg["app"]["debug"])
