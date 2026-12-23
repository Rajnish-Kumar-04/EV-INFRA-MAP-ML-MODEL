# EV Infra Map India - Maharashtra demo

Techfest IIT Bombay "EV Infra Map India" challenge (MHI + ICAT). A Flask + Leaflet platform that integrates EV charger data from
several sources, compares it with VAHAN EV registrations, finds underserved districts and highway stretches, forecasts demand to 2030,
estimates how many AC/DC chargers are needed, and proposes 300 new charger sites - each with a plain-English reason.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline.integration_pipeline           # steps 1-3  (~10 s)
python -m src.pipeline.train_pipeline                 # step 4     (~15 s)
python app.py                                         # step 5-6   -> http://127.0.0.1:5000
```

Processed data and trained artifacts are already included, so `python app.py` works straight after `pip install`.
All JS/CSS libraries and the font are vendored in `static/vendor`, so the app runs offline; only the base-map tiles need internet.
Optional: `export OCM_API_KEY=...` (free key from openchargemap.org) before the integration pipeline to pull live OpenChargeMap data;
OSM Overpass needs no key.

## What each step created and how to run it

| Step | Files | Run |
|---|---|---|
| 1 Data audit | `src/components/data_ingestion.py`, `docs/data_audit_report.md`, `artifacts/audit.json`, `notebooks/01_data_audit.ipynb` | `python -m src.components.data_ingestion` |
| 2 Cleaning + enrichment | `src/components/data_cleaning.py` (split, Mumbai Suburban, 50 m dedup, cap), `data_enrichment.py` (OCM/OSM, synthetic), `data_integration.py`, `src/pipeline/integration_pipeline.py`, `notebooks/02_*` | `python -m src.pipeline.integration_pipeline` |
| 3 Features | `src/components/feature_engineering.py`, `notebooks/03_*` | (part of step 2 pipeline) |
| 4 Models | `forecasting.py` (M1), `gap_analysis.py` (M2), `site_ranker.py` (M3), `district_clustering.py` (M4), `location_optimizer.py` (M5), `recommender.py`, `src/pipeline/train_pipeline.py`, `artifacts/*.pkl`, `artifacts/metrics.json`, `artifacts/shap.png`, `notebooks/04_*`, `05_*` | `python -m src.pipeline.train_pipeline` |
| 5 Flask API | `app.py`, `src/pipeline/estimate_pipeline.py`, `upload_data.py` | `python app.py` |
| 6 Frontend | `templates/*.html`, `static/css/style.css`, `static/js/{map,dashboard,estimator}.js`, `static/geo/*.geojson` | open the browser |
| 7 Docs | `docs/methodology.md/.pdf`, `docs/roadmap.md/.pdf`, `docs/demo_script.md` | `python -m src.utils.make_docs` (rebuild PDFs) |

## Outputs (`data/processed`)

`existing_chargers.csv` (verified + synthetic, with `data_origin`, `confidence_score`), `candidate_sites.csv` (capped, with features and
`m3_score`), `master_district.csv` (36 districts, all features), `gap_analysis.csv`, `recommended_sites.csv` (300 sites, tier, why-text,
hardware), `district_forecast.csv` (2025-2030, 3 scenarios, by vehicle class), `corridor_gaps.csv`.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/chargers?district=&origin=all\|verified\|synthetic` | stations |
| `GET /api/candidates?district=&limit=` | candidate sites with M3 score |
| `GET /api/districts` | district table incl. gap score, priority, why-text |
| `GET /api/summary?district=&synthetic=0\|1` | dashboard KPIs |
| `GET /api/estimate?district=&year=&ratio=&scenario=&synthetic=` | required chargers, gap, AC/DC split, explanation |
| `GET /api/corridors` | corridor summary + GeoJSON links |
| `GET /api/recommendations?district=&tier=Tier 1` | proposed sites with "why this site" |
| `GET /api/growth`, `/api/heat`, `/api/metrics` | chart series, heatmap points, model metrics |
| `POST /upload` (form: `kind`=vahan\|chargers, `file`) | adds data and rebuilds (templates in `docs/template_*.csv`) |

## Key results (submitted run)

- 174 verified stations (after 50 m dedup) vs 3,842 officially reported -> 3,668 synthetic stations added, every one labelled.
- 10.4 lakh EVs today -> 62.8 lakh in 2030 (base; 48.9-75.8 lakh range).
- 1.58 lakh public charging points needed by 2030 at 20 weighted EVs per charger; 41 highway stretches break the 25 km DC rule.
- 300 proposed sites lift the share of demand within 5 km of a verified charger from 38% to 84%.
- The dataset's priority score is ~99% a linear formula, so the ML ranker is validated with GroupKFold by district and used only as a tie-breaker.

Configuration: `config/config.yaml` (paths, state, caps, synthetic settings) and `config/model.yaml` (every model's algorithm and hyperparameters).

## Sources

OpenChargeMap; OpenStreetMap contributors (Overpass API); VAHAN / MoRTH Parivahan dashboard (district registrations as provided in the
hackathon dataset); Census of India 2011; DataMeet `datameet/maps` (Census-2011 district boundaries); `udit-001/india-maps-data`
(Maharashtra district GeoJSON); Lok Sabha written reply, MoRTH, reported by Swarajya (14 Mar 2025) for the 3,842 / 26,367 station counts;
CARTO + OpenStreetMap base map; Leaflet, Leaflet.markercluster, Leaflet.heat, Chart.js, Archivo font (OFL); design idea for the demand grid
from "Predicting the spatial demand for public charging stations for EVs using multi-source big data: an example from Jinan city, China"
(Scientific Reports).

## AI-use disclosure

This project was built with the help of an AI assistant (Anthropic's Claude) under the team's direction and review. All numbers come from
running the code on the stated data. Synthetic chargers are generated by documented code and labelled `data_origin="synthetic"` on every row.
