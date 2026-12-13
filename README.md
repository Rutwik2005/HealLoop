# HealLoop: Self-Healing Predictive Maintenance (TELIPORT S4 · Case Study 1)

**Team Nexus**: Rutwik Vaidya, Soham Nakhate · Tata Elxsi TELIPORT Season 4, Round 2

📊 **Deck:** [docs/HealLoop_Round2_TeamNexus.pdf](docs/HealLoop_Round2_TeamNexus.pdf) ([.pptx](docs/HealLoop_Round2_TeamNexus.pptx))

![HealLoop dashboard: fleet overview](docs/screenshots/fleet_FD001.png)

HealLoop is a closed-loop predictive maintenance prototype built on the NASA C-MAPSS turbofan dataset.
It takes raw sensor cycles in and produces deduplicated maintenance work orders out. A human steps in only
for exceptions. It covers all four subsets (FD001–FD004).

```
sensor files ─► validate ─► clean ─► features ─► anomaly model + RUL model ─► Triage Agent ─► work orders
                                                          ▲                                   │
                                  MLflow registry ◄── retraining flow ◄── new data / drift ◄──┘  (dashboard watches it all)
```

---

## 1. Run it on your laptop (step by step)

You need **Python 3.10–3.13** installed. Check with `python --version`.

```bash
# 1. open a terminal in this folder (the one containing README.md)
# 2. (recommended) create an isolated environment
python -m venv .venv
#    Windows:      .venv\Scripts\activate
#    Mac / Linux:  source .venv/bin/activate

# 3. install the libraries (one time, ~2-3 minutes)
pip install -r requirements.txt

# 4. run everything end to end: all 4 subsets + the retraining demo (~5 minutes)
python -m healloop.pipeline --fresh --demo-retrain
#    quick version, FD001 only (~1 minute):
#    python -m healloop.pipeline --subsets FD001 --fresh --demo-retrain

# 5. open the dashboard (a browser tab opens at http://localhost:8501)
python -m streamlit run app/dashboard.py

# 6. (optional, in a second terminal) open the MLflow UI at http://localhost:5000
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 7. run the tests
python -m pytest -q tests
```

If you have `make`, the same steps are `make install`, `make all`, `make dashboard`, `make mlflow` and
`make test`. With Docker, `docker compose up` does steps 3–6.

**What "no manual steps" means here:** step 4 is one command. It reads the raw files, validates and cleans
them, trains the models, registers them in MLflow, runs the retraining demo, scores every engine, runs the
Triage Agent, writes the work orders, computes drift and draws every plot.

---

## 2. What each part does (plain English)

| Layer | What it does | Where |
|---|---|---|
| **Ingest** | Reads the 26-column text files, computes the true RUL (remaining useful life, in cycles) for every row, and saves Parquet copies | `healloop/data/ingest.py` |
| **Validate** | Checks every row: valid engine id, cycles increasing, no duplicates, sensors in a sane range. Bad rows are put aside with a reason, never silently dropped | `healloop/data/validate.py` |
| **Clean** | Groups readings by operating condition (6 regimes in FD002/FD004) and normalises within each one. Fills short gaps (≤5 cycles), flags longer gaps, clamps spikes, and drops sensors that never change | `healloop/data/clean.py` |
| **Features** | Rolling averages (5–30 cycles), spread, trend (slope), smoothed value, change from the engine's own healthy start, and a single health index | `healloop/data/features.py` |
| **Anomaly model** | Isolation Forest trained only on healthy engines, so failure rarity does not matter. It raises an alarm when 3 of the last 5 cycles look abnormal | `healloop/models/anomaly.py` |
| **RUL model** | LightGBM predicts cycles left (P50). Uncertainty bands (P10–P90) come from out-of-fold errors in a 5-fold cross-validation grouped by engine | `healloop/models/rul.py` |
| **Triage Agent** | Plain-Python rules (no LLM) set severity and create, escalate, downgrade or close work orders. It sends doubtful cases to human review | `healloop/agent/triage.py`, `configs/rules.yaml` |
| **Work orders** | Stored in SQLite and exported as JSON. A webhook to a maintenance system is optional | `healloop/agent/store.py`, `outputs/workorders_*.json` |
| **MLOps** | MLflow tracks every run and registers champion and challenger models. Retraining runs through a promotion gate, and drift is monitored with PSI and KS tests | `healloop/mlops/` |
| **Dashboard** | Streamlit tabs: fleet, engine detail, work orders with a review queue, models and MLOps, drift, data quality | `app/dashboard.py` |

### The retraining demo (MLOps in action)
1. Champion **v1** is trained on engines 1–70 of FD001.
2. Engines 71–100 are written to `data/incoming/train_FD001_batch2.txt`. This plays the role of "new data arrived".
3. A challenger **v2** is trained on all 100 engines, and both models are scored on the same official test set.
4. **Promotion gate** (`configs/mlops.yaml`). The challenger is promoted only if all of these hold:
   - RMSE is no worse than the champion's
   - NASA score is at most 5% worse
   - interval coverage is between 70% and 95%
   - the agent misses no more failures than before
5. If promoted, the `champion` alias moves to v2. Rollback means moving the alias back.

To try it yourself: copy any C-MAPSS training file into `data/incoming/` as `train_FD001_mydata.txt`, then
run `python -m healloop.mlops.retrain --subset FD001`, or keep `python -m healloop.watch` running.

---

## 3. Results

From the latest full run (`outputs/results.md` is rewritten by every run), on NASA's official test engines.
RMSE and MAE are in cycles; lower is better.

| Subset | Engines (train/test) | Test RMSE | MAE | NASA score | P10-P90 coverage | Ridge RMSE | RF RMSE | Anomaly lead (median cycles) | Agent missed / premature | Orders |
|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | 100/100 | 10.14 | 7.12 | 171 | 81% | 16.87 | 12.99 | 76 | 0% / 0% | 50 |
| FD002 | 260/259 | 11.21 | 7.60 | 617 | 81% | 15.28 | 11.64 | 65 | 0% / 10% | 154 |
| FD003 | 100/100 | 10.74 | 7.24 | 220 | 83% | 14.56 | 11.85 | 50 | 0% / 10% | 59 |
| FD004 | 249/248 | 11.74 | 7.77 | 612 | 82% | 16.25 | 13.13 | 68 | 0% / 24% | 173 |

**Retraining demo (FD001):** v1 (70 engines) RMSE 11.16 → v2 (100 engines) RMSE 10.14. All 4 gate checks
passed, and v2 was promoted to champion (`outputs/retrain_log.json`).

| RMSE vs baselines | Predicted vs true RUL (FD001) |
|---|---|
| ![](outputs/plots/rmse_by_subset.png) | ![](outputs/plots/pred_vs_true_FD001.png) |

| Engine detail + work order | Human review queue (FD004) |
|---|---|
| ![](docs/screenshots/engine_FD001_order.png) | ![](docs/screenshots/workorders_FD004.png) |

Example work orders, as another system would receive them: `outputs/workorders_FD00x.json`.

## 4. Folder map
```
configs/            subsets.yaml (per-subset settings), rules.yaml (agent), mlops.yaml (gate, drift)
data/raw/           the original NASA C-MAPSS files
healloop/           all code (data, models, agent, mlops, pipeline, report)
app/dashboard.py    Streamlit dashboard
tests/              unit tests
outputs/            created by a run: scored fleets, work orders, drift, plots, results
                    (the small JSON/Markdown/PNG results are committed so you can see them without running)
docs/               deck (PPTX + PDF), dashboard screenshots, figure/deck build scripts
mlflow.db           created by a run: MLflow tracking + registry
```
