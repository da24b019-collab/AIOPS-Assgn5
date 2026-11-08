# Module 4 Assignment: SwiftParcel ETA service (Dhanush, DA24B019)

The report is `REPORT.pdf`. This file explains where each part is and how to run the code.

## Where each part is

| Part | Code | Output / evidence |
|---|---|---|
| A1 service | `partA/eta_app.py` (`app`, `model`, `ETA_MODEL` env var, default `data/eta_v1.joblib`) | |
| A2 tests | `partA/test_eta_app.py` (23 tests) | `pytest partA` |
| A3 load test | `load_test.py` (given) | `partA/loadtest_results.json`, `partA/loadtest_output.txt` |
| B1 registry | `partB/eta_mlflow.py` `register()` | registry table in `partB/gate_output.txt` |
| B2 gate | `decide()`, `promotion_gate()`; tests in `partB/test_gate.py` (13) | `partB/gate_output.txt` |
| B3 shadow | `partB/eta_mlflow.py shadow` (ports 5101 / 5102) | `partB/shadow_output.txt` |
| C1 canary app | `partC/eta_ray.py` `build(weight=0.1, extra_work_ms=0.0)` | |
| C2 verification | `partC/verify_ray.py` | `partC/verify_output.txt` |
| C3 autoscaling demo | `partC/autoscale_demo.py` | `partC/autoscale_output.txt` |
| D1 smoke test | `partD/smoke_eta.py` (`--url`, `--expect-version`, `--max-p95-ms`), `partD/smoke_on_ray.py` | `partD/smoke_output.txt`, `partD/smoke_output_ray.txt` |
| D1 abort criteria | in `REPORT.pdf`, section 4.2 | |

Tracking URI for Part B comes from `MLFLOW_TRACKING_URI` (default `sqlite:///mlflow.db`).
Tested with Python 3.12 on Linux.

## Run everything (Linux / macOS / Git Bash)

From this folder:

    bash run_all.sh

This creates `.venv`, installs `requirements.txt`, makes the data and models with `eta_data.py`,
then runs Parts A, B, C and D in order. It starts and stops all servers by itself and writes
all output files into `partA/` to `partD/`.

Options: `--pause` (wait for Enter before each step), `--part A` (run one part, e.g. `--part B C`),
`--skip-autoscale`. Port 8000 must be free.

## Run parts by hand

    python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
    python eta_data.py
    python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

    # Part A
    pytest partA
    uvicorn partA.eta_app:app --port 8000
    python load_test.py --url http://localhost:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4

    # Part B
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python partB/eta_mlflow.py register
    pytest partB
    python partB/eta_mlflow.py gate
    python partB/eta_mlflow.py gate --min-rel-gain 0.60
    mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
    python partB/eta_mlflow.py shadow

    # Part C
    python partC/verify_ray.py
    python partC/autoscale_demo.py

    # Part D (with a server running)
    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
    python partD/smoke_on_ray.py
