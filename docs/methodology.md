# Methodology - EV Infra Map India (Maharashtra demo)

Techfest IIT Bombay "EV Infra Map India" challenge (MHI + ICAT). This note explains what data we used, what we did to it,
which models run, what every number on the platform means, and where the results should not be trusted.
All figures below come from `artifacts/metrics.json` of the submitted run; re-running the pipeline regenerates them.

## 1. Question we answer

For every district of Maharashtra: how many EVs are there today and by 2030, how much public charging exists, how big is the
gap, which highway stretches have no DC fast charger for more than 25 km, and **where exactly** the next 300 chargers should go - with a reason
a planner can check for each site.

## 2. Data sources

| Source | What we took | How it is used |
|---|---|---|
| Hackathon dataset `maharashtra_ev_hybrid_analytics_dataset.csv` (10,515 rows x 35 cols) | 181 operating stations (from OpenChargeMap / OpenStreetMap), 10,334 planned/candidate sites, district EV registrations, CAGR, vehicle-class split, population, GDP, site scores | Core input |
| VAHAN (MoRTH Parivahan dashboard) | District EV registrations and class split as provided in the dataset; monthly VAHAN CSVs can be uploaded | Demand side; optional monthly forecast upgrade |
| OpenChargeMap API, OSM Overpass (`amenity=charging_station`) | Live charger points (attempted at run time, cached in `data/raw/chargers/`) | Enrichment, de-duplicated within 50 m |
| DataMeet `datameet/maps` Census-2011 district shapefile | Mumbai City and Mumbai Suburban polygons | 36th district, point-in-polygon |
| `udit-001/india-maps-data` Maharashtra district GeoJSON (2011 census codes, includes Palghar) | Other 34 district polygons | Map, areas, spatial joins |
| Census of India 2011 | Mumbai Suburban population (9,356,962) | Imputing the missing district |
| Lok Sabha written reply, MoRTH (reported by Swarajya, 14 Mar 2025) | 3,842 public charging stations in Maharashtra; 26,367 in India | Size of the undercount; calibration total for synthetic stations |
| Highway corridors | 15 corridors (4,160 km) drawn as straight segments between waypoint towns (`data/raw/roads/corridor_waypoints.csv`) | 25 km corridor rule |
| *Predicting the spatial demand for public charging stations for EVs using multi-source big data: an example from Jinan city, China* (Scientific Reports) | Visual idea only: 5-class demand surface with proposed sites | Our "Unmet demand grid" layer |

## 3. Data audit - what was wrong and what we did

The audit script (`python -m src.components.data_ingestion`) writes `docs/data_audit_report.md`.

1. **Existing vs candidate.** Only 181 rows are *Operational* (180) or *Partly Operational* (1); 10,334 are *Planned / Candidate*. They are split into
   `existing_chargers.csv` and `candidate_sites.csv`. Candidates are never counted as chargers.
2. **Undercount.** 181 stations is 4.7% of the 3,842 the Government reported. After a 50 m de-duplication 174 verified stations remain.
   Enrichment (section 4) fills the difference with clearly labelled synthetic stations.
3. **Repeated district columns.** 11 district attributes are identical on every row of a district. A random train/test split would leak them,
   so every model is validated with `GroupKFold` by district.
4. **Districts.** 35 of 36 present - Mumbai Suburban is missing, and 2,026 "Mumbai City" rows actually lie inside the Mumbai Suburban polygon.
   They are re-labelled by point-in-polygon; Mumbai Suburban's EV figures are imputed from Mumbai City per-capita rates (x3.03) and flagged
   `district_data_origin = imputed`. Mumbai, Pune and Thane held 63% of candidates, so candidates are capped at 400 per district
   (stratified by site type, highest-traffic first): 8,290 de-duplicated candidates -> 5,088.
5. **No time series.** One registration figure and a CAGR per district -> logistic growth forecast (M1), with an automatic upgrade when
   monthly VAHAN data is uploaded.
6. **Circular target.** A plain linear regression on the raw columns reproduces `site_deployment_priority_score` with **R² = 0.99**. The score is a
   formula, dominated by district EV demand. We still train the requested ranker (M3) but the final site list comes from a coverage optimiser (M5)
   that does not use this score as its objective.

Other cleaning: name and address standardisation, charger type normalised to AC / DC Fast / AC + DC, 18 exact duplicate coordinates and 1,973
near-duplicate candidates (within 50 m) removed, 71 candidates sitting on an existing charger removed.

## 4. Enrichment and the synthetic-data disclosure

Order of operations (`src/components/data_enrichment.py`):

1. **User uploads** (via `/upload`) are added as verified stations (`data_origin = user_upload`).
2. **Live sources.** OpenChargeMap (needs a free key in env var `OCM_API_KEY`) and OSM Overpass are queried for Maharashtra, clipped to the
   state polygons, and de-duplicated within 50 m of anything already known. In the submitted run both were unreachable from the build
   machine, so 0 points were added; on a normal internet connection they run automatically and are cached.
3. **Synthetic stations - only if still sparse.** If verified stations are below 50% of the official count, the remainder
   (3,842 - 174 = **3,668**) is generated:
   - *District allocation* = 0.5 x share of EV registrations + 0.3 x share of urban population + 0.2 x share of highway km
     (weights in `config.yaml`). Real stations are never removed. We deliberately did not fit a model on the 174 verified stations because they are
     a biased sample (77 are in Pune, where OCM/OSM coverage is best).
   - *Placement* = near a real candidate POI in that district (probability rising with traffic proxy and highway proximity), jittered 200-900 m,
     kept inside the district polygon.
   - *Attributes* (charger type, connectors, kW) are sampled from the verified stations.
   - Every row: `data_origin = "synthetic"`, `confidence_score = 0.25`, name "Synthetic estimate #n", address "(synthetic, not a real station)".

**How synthetic rows are used.** They count as supply in the default analysis (otherwise every gap is overstated about 20 times), but:
the map shows them in pale green and off by default; the dashboard and estimator have a switch to exclude them; every district carries
both `gap` and `gap_verified_only`; and synthetic positions never block a candidate site in the optimiser (only verified stations within 1 km do).
`confidence_score` for real rows = 0.6 single source, +0.2 if in both OCM and OSM, +0.15 if verified within 2 years, -0.15 if older than 5 years.

## 5. Features

District: `evs_per_charger_district`, `chargers_per_100k_pop`, `area_sqkm` (from polygons), `demand_density` (weighted EVs / km²),
`highway_km_in_district`, `ev_2030_low/base/high`, `required_chargers_2030`, `gap`, `gap_score`, `priority_level`.
Site: `nearest_existing_charger_km`, `nearest_dc_charger_km`, `nearest_verified_charger_km`, `existing_chargers_within_5km`,
`poi_density_1km` (count of all candidate POIs - bus stops, banks, malls, fuel stations - within 1 km, a free activity proxy),
plus `data_origin` and `confidence_score`. Distances use a haversine BallTree.

## 6. Models

All algorithms and hyperparameters are read from `config/model.yaml`; each run logs which algorithm and parameters ran.

**M1 - EV forecast (logistic growth).** For each district and vehicle class:
`N(t) = K / (1 + ((K - N0)/N0) e^(-r t))`, `r = ln(1 + CAGR) x scenario` (low 0.8, base 1.0, high 1.2),
`K = 0.30 x 0.32 vehicles per person x population` split by today's class shares. Plain 70%/yr compounding would give
~1.5 crore EVs by 2030, more than a plausible share of the fleet; logistic growth bends the curve as districts approach saturation.
Result: 10.4 lakh EVs (2025) -> **62.8 lakh** base (48.9 low / 75.8 high) in 2030.
If monthly VAHAN CSVs with 24+ months per district are uploaded, a `GradientBoostingRegressor` on lag-1/2/3/12 features replaces the base
forecast for those districts.

**M2 - charger requirement (rule based).** Weighted EVs = 0.3 x 2W + 0.6 x 3W + 1.0 x 4W + 1.5 x commercial; required public charging points =
weighted EVs / 20 (the estimator's slider changes the 20). DC share by class: 0% 2W, 10% 3W, 35% 4W, 80% commercial.
Corridor rule: along each corridor, a DC station within 4 km of the schematic line "serves" it; every stretch longer than 25 km without one
needs `ceil(gap/25) - 1` DC chargers. Result: **1.58 lakh** charging points needed by 2030 against ~9,272 today (gap 1.49 lakh;
1.58 lakh using verified stations only); 41 corridor stretches need 66 DC chargers.

**Gap score (0-100)** = percentile-rank blend of gap per 100k population (0.35), EVs per charger (0.30), share of demand with no charger
within 5 km (0.20) and highway km in gaps (0.15), min-max scaled.

**M3 - site ranker (LightGBM, fallback RandomForest).** 19 features, target `site_deployment_priority_score`, trained on 8,290 candidates,
GroupKFold by district (5 folds). Held-out metrics: Spearman 0.885, RMSE 0.118, MAE 0.112, R² -2.73 (pooled out-of-fold R² 0.35).
The negative R² is the honest result of hiding whole districts: the score's level is set by district demand the model has not seen, while the
order of sites inside a district is learned well. SHAP (TreeExplainer, `artifacts/shap.png`): district EV demand 39%, traffic/activity 20%,
highway distance 15%, grid readiness 9%; 52% of importance comes from district-level features, confirming the circularity finding.
We use the prediction only as a suitability multiplier (0.5 + 0.5 x normalised score).

**M4 - district typology (KMeans, k = 3).** Features: EVs per charger, chargers per 100k people, demand density (log-scaled) and gap score,
standardised. Clusters are named by mean gap score: 7 Critical, 11 Moderate, 18 Adequate (silhouette 0.34).
We replaced `urban_population_share` with `gap_score`: with urban share the clusters split "urban vs rural" rather than "needs chargers vs does not".
"Adequate" means adequate *relative to other Maharashtra districts*.

**M5 - predicted new charger locations (greedy maximum coverage).** Demand nodes are the 8,290 POIs, each carrying its district's 2030 weighted
demand in proportion to local POI density. Nodes more than 5 km from any station keep all their demand as unmet; nodes near a station keep the
share their district's existing points cannot serve. Then:
(1) equity floor - each district with a gap gets its best site; (2) greedy - repeatedly open the candidate that covers the most unmet demand
within 5 km x suitability, with at least 2 km between new sites and no site within 1 km of a verified station; each opened site absorbs half the
unmet demand around it so dense cities can receive several. 300 sites, ranked by impact: rank 1-100 Tier 1, 101-200 Tier 2, 201-300 Tier 3.
Result: share of demand within 5 km of a verified charger **38% -> 84%**; sites in all 36 districts; only 13% of the chosen sites carry the
dataset's own "Tier 1" label, which shows the optimiser is answering a different (coverage) question from the formula score.

**Explanations.** Each site gets a sentence built from its columns, e.g. *"High EV growth (CAGR 73%); only 410 chargers in Mumbai Suburban
(283 EVs per charger); grid score 91; serves ~1.8 lakh weighted EVs (2030) within 5 km; busy spot (19 POIs within 1 km); ML suitability 0.47
driven by highway distance, grid readiness, demand density."* plus a hardware suggestion (DC-heavy on highways and fuel stations,
2W/3W AC at transit hubs, AC-heavy elsewhere).

## 7. Assumptions you can change

| Assumption | Value | Where |
|---|---|---|
| Weighted EVs per public charger | 20 | `model.yaml` m2, estimator slider |
| Vehicle weights 2W/3W/4W/commercial | 0.3 / 0.6 / 1.0 / 1.5 | `model.yaml` m2 |
| Max EV share of vehicles | 30% | `model.yaml` m1 |
| Vehicles per person | 0.32 | `model.yaml` m1 |
| Highway gap rule / snap tolerance | 25 km / 4 km | `model.yaml` m2 |
| Coverage radius, budget, spacing | 5 km, 300 sites, 2 km | `model.yaml` m5 |
| Candidate cap per district | 400 | `config.yaml` |
| Synthetic allocation weights | 0.5 / 0.3 / 0.2 | `config.yaml` |
| Count synthetic stations as supply | yes | `config.yaml`, UI switch |

## 8. Limitations

- **Synthetic supply.** 95% of the stations in the default analysis are estimates. District rankings partly reflect how we allocated them.
  Use the "verified only" switch and `gap_verified_only` for a worst-case view; plug in live OCM/OSM or uploaded lists to replace them.
- **Mumbai Suburban** EV numbers are imputed, not observed.
- **Corridors** are straight lines between towns, not the real road geometry; corridor results are indicative.
- **Circular target.** M3 learns a formula; its held-out R² is negative. It is a suitability tie-breaker, not ground truth.
- **No observed utilisation.** "Required chargers" follows a ratio rule, not measured charging sessions; grid capacity is only the dataset's
  readiness score.
- **Forecast** rests on one CAGR per district and assumed saturation; it is a scenario band, not a prediction.
- **Area** uses an approximate equal-area projection; district boundaries are 2011-census vintage plus Palghar.

## 9. AI-use disclosure

The code, documentation and analysis structure were produced with the help of an AI assistant (Anthropic's Claude), directed and reviewed by
the team. All numbers come from running the code on the stated data; no figure was typed in by hand except the cited official counts and
the Census population of Mumbai Suburban. Synthetic data is generated by documented code and labelled on every row.

## 10. How to reproduce

```
pip install -r requirements.txt
python -m src.pipeline.integration_pipeline   # audit, clean, enrich, integrate, features
python -m src.pipeline.train_pipeline         # M1-M5, metrics.json, shap.png
python app.py                                 # http://127.0.0.1:5000
```
