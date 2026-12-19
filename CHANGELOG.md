# Changelog

All notable changes to `warehouse-flow-optimization` are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2026-12-19

### Added
- **3D Digital Twin v2 (`src/replay/export.py`, `app/viewer3d/viewer.html`, `app/viewer3d/compare_viewer.html`):**
  - Aisle heat-map floor overlay and interactive order/truck lifecycle inspector highlighting exact pick bins → staging → dock door paths.
  - Synchronized side-by-side dual-canvas comparison replay (`--compare` CLI flag and Streamlit Replay tab).
- **Standalone Executive Reporting (`src/reporting/executive.py`, `GET /reports/executive`, `python -m src.cli report`):**
  - Print-ready offline bilingual (EN/TR) HTML reports with pure inline SVG charts, plus Markdown and JSON exports integrated into REST API and dashboard.
- **Bottleneck Remediation & B2C vs B2B Studies (`src/simulation/engine.py`, `src/experiments/profile_and_bottleneck_study.py`):**
  - Load-balanced zone partitioning (`zone_strategy="load_balanced"`): recovers +9.63 pp on-time (`0.8783 → 0.9746`) and cuts walk/line (`7.73 → 6.76 m`).
  - Proactive `(s, S)` background replenishment (`proactive_replenishment=True`): cuts inline stockouts by 79% (`13,153.3 → 2,776.3`) and lifts on-time from `0.7106 → 0.8425` (+13.19 pp).
  - Full-scale `reports/bottleneck_remediation.csv` and `reports/b2c_vs_b2b_study.csv` exposing B2B vs small-basket B2C batching trade-offs.
- **Cold-Start Demo Mode (`app/cold_start.py`) & `v1.0.0` Quality Gates (`tests/test_phase6_quality_and_coldstart.py`):**
  - Leakage-free lightweight fallback context when cached LightGBM models are absent.
  - AST parse, conflict-marker, `__all__`, wildcard-import, notebook JSON, and OpenAPI 3.1 route-parity tests, plus `ruff` critical checks in `.github/workflows/ci.yml`.
- **Notebook:** Added Section 10 to `notebooks/02_models_and_results.ipynb` with Phase 6 remediation & B2C/B2B tables and charts.

## [0.5.0] - 2026-12-16

### Added
- **Phase 5 operational simulation extensions:**
  - `or_opt` and `congestion_aware` pick-tour routing strategies in `src/policies/routing.py`.
  - Costed rolling re-slotting module (`src/policies/reslotting.py`) accounting for picker relocation effort alongside slotting gains.
  - Configurable simulation engine extensions for planned wave release schedules, multi-zone picking, shared inbound/outbound putaway labor, and reserve-to-pick-face replenishment.
- **REST API & container deployment:**
  - Starlette/Uvicorn HTTP service (`src/api/`) with OpenAPI interactive documentation (`/docs`).
  - `Dockerfile` and `docker-compose.yml` for running the API and Streamlit dashboard services together.
- **Live ERP Upload workflow (`app/erp_workflow.py`):**
  - Interactive CSV upload, schema validation, mapping, and simulation execution integrated into the 11-tab Streamlit dashboard (`app/dashboard.py`).
- **Documentation:**
  - Bilingual (`README.md`) Phase 3 deep-dive findings, Platform / Digital Twin / Phase 5 overview, full-scale Phase 5 experimental tables (`reports/routing_benchmark.csv`, `reports/reslotting_study.csv`, `reports/operations_study.csv`), updated repository layout, unified CLI instructions (`routing-reslotting-study`, `operations-study`, `api`), and updated limitations.
  - Updated `notebooks/02_models_and_results.ipynb` (Sections 8–9) with Phase 3 & Phase 5 charts and tables.
  - Added `CHANGELOG.md` covering `v0.1.0` through `v0.5.0`.

### Changed
- Optimized `zone_picking` queue indexing in `src/simulation/engine.py` (`zone_pending` per-zone order tracking), cutting multi-zone 6-week replication runtime from >10 min to <3.5 min with zero change to simulation semantics.

## [0.4.0] - 2026-12-10

### Added
- **Unified CLI (`src/cli.py` & `wfo` console script in `pyproject.toml`):** Single entrypoint covering `calibrate`, `generate`, `evaluate`, `compare`, `dispatch-study`, `stress-test`, `load-curve`, `loading-study`, `slotting-study`, `ml3-study`, `replay-export`, `erp-import`, and `dashboard`.
- **Interactive What-If & ROI calculator (`app/whatif.py`):** Live parameter sweeps (pickers, load teams, release horizon, staging capacity, policy selectors, cross-training) and annualized SLA/capacity ROI valuation inside `app/dashboard.py`.
- **Embedded 3D Replay tab in Streamlit (`app/dashboard.py`, `app/i18n.py`):** Supports both the `tests/fixtures/replay_mini` contract fixture and live 1-day simulation exports with downloadable standalone HTML.
- **Tests:** Added `tests/test_phase4_product.py` covering CLI dispatch, What-If backend, ROI math, and dashboard replay rendering.

## [0.3.0] - 2026-12-01

### Added
- **Parallel experiment runner (`src/experiments/_parallel.py`):** Windows-safe `ProcessPoolExecutor` execution with `--workers` support across experiment scripts.
- **Loading bottleneck & cross-training study (`src/experiments/loading_study.py`, `reports/loading_study.csv`):**
  - `n_load_teams` sweep (1–4) showing unchanged `on_time_rate` (0.9067 baseline / 0.9777 optimized) because misses stem from fixed per-truck loading windows rather than crew queuing.
  - Picker-to-dock cross-training (`cross_train=True`) lifting optimized `on_time_rate` from 0.9777 to 0.9873 (+0.96 pp, 95% CI `[+0.64 pp, +1.27 pp]`) and cutting loading misses from 1.75 to 0.76 per 100 orders across 15.0 assists (5.49 picker-hours).
  - Staging capacity sweep (`staging_capacity_orders` = 100–300) revealing severe backpressure below 200 (0.0% on-time at 100–150; 56.00% at 200 vs 97.77% at 300).
- **Slotting horizon backtest & affinity study (`src/experiments/slotting_study.py`, `reports/slotting_horizon_backtest.csv`, `reports/slotting_study.csv`):**
  - 109-day frozen slotting backtest: `lightgbm_frozen` leads rank correlation (Spearman ρ = 0.9635, 91.25% top-20% overlap, WMAPE 0.1771) with `trailing_90d` closely matching (ρ = 0.9561, 90.42% overlap, WMAPE 0.1669).
  - Co-occurrence affinity slotting cutting aisles per tour (9.52 → 7.38 baseline; 8.46 → 6.57 optimized) and distance per line (−0.23 m baseline with +0.69 pp on-time at `affinity_0.7`; −0.48 m optimized).
- **ML-3 calibration & on-policy retraining study (`src/experiments/ml3_study.py`, `reports/ml3_study_offline.csv`, `reports/ml3_study_e2e.csv`):**
  - On-policy retraining + queue-state features raise pooled ROC-AUC from 0.8809 to 0.9582 and average precision from 0.4140 to 0.5894; isotonic calibration lowers Brier score to 0.0230 (vs slack 0.0260).
  - End-to-end simulation confirms best calibrated on-policy variant (`onpolicy_isotonic@thr=0.50`: 0.9747) still trails plain triage (0.9777, −0.30 pp).
- **Tests:** Added `tests/test_phase3_science.py`.

## [0.2.0] - 2026-11-15

### Added
- **v1 Replay & ERP interface contract (`docs/replay_contract.md`, `src/replay/contract.py`):** Formal specification for 13 event types, `layout.json`, `run_meta.json`, and structural validators (`validate_layout`, `validate_events`).
- **Deterministic 3D replay pipeline (`src/replay/events.py`, `src/replay/layout.py`, `src/replay/tracks.py`, `src/replay/export.py`, `app/viewer3d/viewer.html`):** Reconstructs picker/putaway trajectories and exports `replay.json` plus self-contained offline Three.js HTML viewers.
- **Bidirectional ERP / WMS integration (`src/erp/schema.py`, `src/erp/adapter.py`, `src/erp/documents.py`, `src/erp/io.py`):** Maps master data and 7 warehouse document tables to/from simulation frames and event logs, with `mapping.yaml` support and `rejects.csv` reporting.
- **Contract fixture & verification (`tests/fixtures/replay_mini/`):** Hand-scheduled 96-bin reference day and tests (`tests/test_replay_contract.py`, `tests/test_event_log.py`, `tests/test_replay_export.py`, `tests/test_erp_adapter.py`, `tests/test_erp_documents.py`, `tests/test_erp_io.py`).

## [0.1.0] - 2026-11-01

### Added
- **Real-world demand calibration (`src/calibration/`):** Automated download, auditable cleaning, and parameter estimation from UCI Online Retail II invoices with parametric fallback (`config.py`).
- **Discrete-event DC simulation (`src/simulation/`):** SimPy warehouse model (20 aisles × 24 bays × 2 faces × 3 levels = 2,880 slots, 2,400 SKUs, 3 cross aisles, 4 pickers, 2 loading teams, 300-order staging) with common random numbers and separate picking/loading miss attribution.
- **Leakage-free feature pipeline & ML models (`src/features/build.py`, `src/models/`):** LightGBM demand forecasting (ML-1), tour pick-time estimation (ML-2), and SLA-risk escalation (ML-3) with mechanical target-perturbation leakage tests.
- **Optimization policies (`src/policies/`):** Forecast × urgency constrained slotting, Moore-Hodgson triage dispatch, savings batching, NN + 2-opt routing, and dock loading triage.
- **Experiments & bilingual dashboard (`src/experiments/`, `app/`):** 5-replication scenario comparison/ablation (`reports/scenario_summary.csv`: on-time 0.8632 → 0.9758, −82% misses, −5.4% walk/line), dispatch study, stress tests, load curve (+43% capacity at 95% SLA), and initial EN/TR Streamlit dashboard.
