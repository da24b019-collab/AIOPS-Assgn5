# Module 4-Assignment 5: SwiftParcel ETA service (Dhanush, DA24B019)

Report: `REPORT.pdf`. Run all commands from this folder (Python 3.12, Linux).

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python eta_data.py
    python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

## Part A

    pytest partA
    uvicorn partA.eta_app:app --port 8000

In a second terminal:

    python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 --out partA/loadtest_results.json
    python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 1
    python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 100

For the change in A3.4, restart the server with `--workers 2` and run the first load test again.

## Part B

    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python partB/eta_mlflow.py register
    pytest partB
    python partB/eta_mlflow.py gate
    python partB/eta_mlflow.py gate --min-rel-gain 0.60

Start the two model servers (one terminal each, with `MLFLOW_TRACKING_URI` set):

    mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local

Then:

    python partB/eta_mlflow.py shadow

## Part C

Stop the Part A server first (Ray Serve also uses port 8000).

    python partC/verify_ray.py
    python partC/autoscale_demo.py

## Part D

With the Part A server running on port 8000:

    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1

Against the Ray app (stop the Part A server first):

    python partD/smoke_on_ray.py
