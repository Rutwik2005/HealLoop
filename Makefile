# HealLoop - one-command targets.  On Windows without `make`, run the python commands shown.
PY ?= python
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: install all fd001 test dashboard mlflow retrain watch clean

install:            ## install dependencies
	$(PY) -m pip install -r requirements.txt

all:                ## full run: all 4 subsets + retraining demo + report  (~15-25 min)
	$(PY) -m healloop.pipeline --fresh --demo-retrain

fd001:              ## quick run: FD001 only + retraining demo (~3 min)
	$(PY) -m healloop.pipeline --subsets FD001 --fresh --demo-retrain

test:               ## unit tests (data layer + every agent rule boundary)
	$(PY) -m pytest -q tests

dashboard:          ## monitoring dashboard on http://localhost:8501
	$(PY) -m streamlit run app/dashboard.py

mlflow:             ## MLflow UI on http://localhost:5000
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

retrain:            ## retrain FD001 from files in data/incoming/
	$(PY) -m healloop.mlops.retrain --subset FD001 --reason manual

watch:              ## auto-retrain when a new file lands in data/incoming/
	$(PY) -m healloop.watch

clean:
	rm -rf outputs data/processed data/incoming mlflow.db mlartifacts mlruns
