# Scalability roadmap - from one state to India

The Maharashtra demo is built so that a new state is a configuration change, not a rewrite: geography, paths, ratios and every model setting
live in `config/config.yaml` and `config/model.yaml`, and the pipeline only assumes the 35-column schema plus district polygons.

| Phase | Timeline | What changes | Data needed | Effort |
|---|---|---|---|---|
| 1. Harden the demo | 0-1 month | Live OCM/OSM refresh on a schedule; replace synthetic stations with real lists from CPOs (Tata Power, Statiq, ChargeZone, BPCL/IOCL/HPCL) and the BEE/MoP station registry; real highway geometry from OSM `highway=trunk/motorway` | CPO exports, OSM extract (Geofabrik) | Low |
| 2. Monthly demand | 1-3 months | Upload monthly VAHAN by RTO -> M1 switches to gradient boosting automatically; RTO-to-district mapping table | VAHAN dashboard exports | Low |
| 3. Five more states | 3-6 months | One config per state (Karnataka, Tamil Nadu, Delhi, Gujarat, Telangana); district polygons from DataMeet; state official counts table | Same 35-column schema per state | Medium |
| 4. All-India | 6-12 months | PostgreSQL + PostGIS instead of CSVs; H3 hexagons (resolution 7, ~5 km²) instead of district-only units; nightly pipeline (Airflow/cron); API behind a cache; vector tiles for 1 lakh+ points | National charger registry, VAHAN API access | Medium-high |
| 5. Planning tool | 12+ months | Real utilisation (session data from CPOs) replaces the 20-EVs-per-charger rule; DISCOM feeder capacity replaces the grid score; capacity-constrained optimisation (MILP) with budget in rupees; PM E-DRIVE tender export | CPO session data, DISCOM GIS | High |

**Architecture today -> at scale**

- Storage: CSV in `data/processed` -> PostGIS tables partitioned by state.
- Compute: single Python process (~20 s per state) -> one job per state in parallel; the greedy optimiser is a sparse matrix-vector product per step, so 10x more candidates is still seconds.
- Serving: Flask with in-memory data -> same Flask/Gunicorn API reading PostGIS, GeoJSON -> vector tiles.
- Governance: every row keeps `data_origin` and `confidence_score`, so as real data arrives synthetic rows are retired automatically (enrichment only synthesises below 50% of the official count).

**Risks.** Data-sharing with CPOs and DISCOMs, keeping the official count current, and making sure synthetic estimates are never quoted as real stations.
