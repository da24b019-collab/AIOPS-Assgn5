"""
eta_mlflow.py  -  Part B: MLflow registry, multi-criteria promotion gate and shadow comparison.

Run everything from the submission root folder:
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db        # default if the variable is not set
    python partB/eta_mlflow.py register                   # log v1 + v2, set aliases prod / candidate
    python partB/eta_mlflow.py gate                       # gate with default thresholds
    python partB/eta_mlflow.py gate --min-rel-gain 0.60   # gate with a stricter MAE requirement
    # shadow: start two servers in two terminals, then compare them
    mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
    python partB/eta_mlflow.py shadow

Idea credit: pyfunc wrapper + alias pattern follow the Module 4 lecture notebook (churn model).
The decide() function, slice metrics and shadow statistics are my own for this assignment.
"""
import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent                        # submission root (contains eta_data.py and data/)
sys.path.insert(0, str(ROOT))                 # so "import eta_data" works from anywhere

MODEL_NAME = "eta-model"
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]


def tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


# ---------------------------------------------------------------------------
# B1. Custom pyfunc that wraps one joblib bundle
# ---------------------------------------------------------------------------
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Loads {model, feature_columns, version} and returns eta_minutes + model_version."""

    def load_context(self, context):
        import joblib
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])

    def predict(self, context, model_input, params=None):
        rows = pd.DataFrame(model_input)[self.features]       # fixed column order
        minutes = np.round(self.model.predict(rows).astype(float), 1)
        return pd.DataFrame({"eta_minutes": minutes, "model_version": self.version})


def register():
    """Log v1 and v2 as pyfunc models, register both as eta-model, set the two aliases."""
    import joblib
    import sklearn
    import eta_data
    from mlflow.models import infer_signature
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("swiftparcel-eta")
    client = MlflowClient()

    example = pd.read_csv(ROOT / "data" / "eta_fresh.csv")[eta_data.FEATURES].head(5)
    # pinned versions so the serving environment matches the training environment
    pins = [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"joblib=={joblib.__version__}"]

    new_versions = {}
    for tag, alias in [("v1", "prod"), ("v2", "candidate")]:
        bundle_path = ROOT / "data" / f"eta_{tag}.joblib"
        wrapper = EtaPyfunc()
        # build the signature from a real prediction so the output schema is exact
        wrapper.model = joblib.load(bundle_path)["model"]
        wrapper.features, wrapper.version = list(eta_data.FEATURES), tag
        signature = infer_signature(example, wrapper.predict(None, example))

        with mlflow.start_run(run_name=f"eta-{tag}"):
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=EtaPyfunc(),
                artifacts={"bundle": str(bundle_path)},
                code_paths=[str(THIS_DIR / "eta_mlflow.py")],   # server must be able to import EtaPyfunc
                signature=signature,
                input_example=example,
                pip_requirements=pins,
                registered_model_name=MODEL_NAME,
            )
        version = info.registered_model_version
        client.set_model_version_tag(MODEL_NAME, version, "bundle_version", tag)
        client.set_registered_model_alias(MODEL_NAME, alias, version)
        new_versions[alias] = version

    print_registry(client)
    return new_versions


def print_registry(client=None):
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(tracking_uri())
    client = client or MlflowClient()
    aliases = client.get_registered_model(MODEL_NAME).aliases      # {alias: version}
    by_version = {}
    for alias, version in aliases.items():
        by_version.setdefault(str(version), []).append(alias)
    print(f"{'version':>7}  {'bundle':>6}  alias")
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        names = ", ".join(by_version.get(str(mv.version), [])) or "-"
        print(f"{mv.version:>7}  {mv.tags.get('bundle_version', '?'):>6}  {names}")


# ---------------------------------------------------------------------------
# B2. Promotion gate
# ---------------------------------------------------------------------------
TOL = 1e-9     # tiny tolerance so a value exactly on the threshold counts as passing


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure function: compare two metric dicts {mae, mae_rush, mae_rain, p95_ms}.

    Lower MAE is better. Slice regression is measured relative to prod, so with 0.05 the
    candidate may be at most 5 % worse than prod on the rush-hour slice and on the rain slice.
    Returns {"criteria": {name: bool}, "promote": bool, "details": {...numbers...}}.
    """
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    rush_change = (cand["mae_rush"] - prod["mae_rush"]) / prod["mae_rush"]
    rain_change = (cand["mae_rain"] - prod["mae_rain"]) / prod["mae_rain"]

    criteria = {
        "mae_gain": rel_gain >= min_rel_gain - TOL,
        "latency_p95": cand["p95_ms"] <= max_p95_ms + TOL,
        "slice_rush_ok": rush_change <= max_slice_regression + TOL,
        "slice_rain_ok": rain_change <= max_slice_regression + TOL,
    }
    details = {
        "rel_mae_gain": round(rel_gain, 4), "min_rel_gain": min_rel_gain,
        "cand_p95_ms": round(cand["p95_ms"], 3), "max_p95_ms": max_p95_ms,
        "rush_rel_change": round(rush_change, 4), "rain_rel_change": round(rain_change, 4),
        "max_slice_regression": max_slice_regression,
    }
    return {"criteria": criteria, "promote": all(criteria.values()), "details": details}


def evaluate(pyfunc_model, data, n_latency=200):
    """MAE overall and on two slices, plus p95 latency of single-row predictions in ms."""
    import eta_data
    X = data[eta_data.FEATURES]
    pred = pyfunc_model.predict(X)["eta_minutes"].to_numpy()
    err = np.abs(pred - data["eta_minutes"].to_numpy())
    rush = data["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (data["rain"] == 1).to_numpy()

    timings = []
    for i in range(n_latency):
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        pyfunc_model.predict(row)
        timings.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()),
            "mae_rain": float(err[rain].mean()), "p95_ms": float(np.percentile(timings, 95))}


def promotion_gate(**thresholds):
    """Load prod + candidate aliases, evaluate on fresh data (seed 99), then call decide()."""
    import eta_data
    mlflow.set_tracking_uri(tracking_uri())
    prod_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
    cand_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate")
    fresh = eta_data.make_data(2000, seed=99)

    prod = evaluate(prod_model, fresh)
    cand = evaluate(cand_model, fresh)
    result = decide(prod, cand, **thresholds)
    result["prod_metrics"] = {k: round(v, 3) for k, v in prod.items()}
    result["cand_metrics"] = {k: round(v, 3) for k, v in cand.items()}
    return result


# ---------------------------------------------------------------------------
# B3. Shadow comparison of two running servers
# ---------------------------------------------------------------------------
def shadow(prod_url="http://127.0.0.1:5101/invocations",
           cand_url="http://127.0.0.1:5102/invocations", n=200):
    """Send the same n single-row requests to both servers and compare the answers."""
    import requests
    import eta_data
    rows = pd.read_csv(ROOT / "data" / "eta_fresh.csv")[eta_data.FEATURES].head(n)
    records = rows.to_dict(orient="records")
    session = requests.Session()

    def call(url, record):
        t0 = time.perf_counter()
        r = session.post(url, json={"dataframe_records": [record]}, timeout=10)
        ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        out = r.json()["predictions"][0]
        return out["eta_minutes"], out["model_version"], ms

    prod_pred, cand_pred, prod_ms, cand_ms, versions = [], [], [], [], set()
    for i in range(3):                          # warm-up calls, not counted
        call(prod_url, records[i]); call(cand_url, records[i])
    for i, rec in enumerate(records):
        # alternate which server is called first so neither gets a systematic advantage
        if i % 2 == 0:
            p, pv, pms = call(prod_url, rec)
            c, cv, cms = call(cand_url, rec)
        else:
            c, cv, cms = call(cand_url, rec)
            p, pv, pms = call(prod_url, rec)
        prod_pred.append(p); cand_pred.append(c); prod_ms.append(pms); cand_ms.append(cms)
        versions.update([("prod", pv), ("candidate", cv)])

    diff = np.abs(np.array(prod_pred) - np.array(cand_pred))
    # eta_fresh.csv also has the true minutes, so we can check who is right when they disagree
    truth = pd.read_csv(ROOT / "data" / "eta_fresh.csv")["eta_minutes"].head(n).to_numpy()
    big = diff > 10
    cand_closer = np.abs(np.array(cand_pred) - truth) < np.abs(np.array(prod_pred) - truth)
    report = {
        "requests": n,
        "versions_seen": sorted(versions),
        "mean_abs_diff_min": round(float(diff.mean()), 2),
        "pct_diff_over_10_min": round(float((diff > 10).mean() * 100), 1),
        "max_abs_diff_min": round(float(diff.max()), 1),
        "cand_closer_to_truth_when_diff_over_10_pct": round(float(cand_closer[big].mean() * 100), 1),
        "prod_mae_on_these_rows": round(float(np.abs(np.array(prod_pred) - truth).mean()), 2),
        "cand_mae_on_these_rows": round(float(np.abs(np.array(cand_pred) - truth).mean()), 2),
        "prod_p95_ms": round(float(np.percentile(prod_ms, 95)), 2),
        "cand_p95_ms": round(float(np.percentile(cand_ms, 95)), 2),
        "prod_p50_ms": round(float(np.percentile(prod_ms, 50)), 2),
        "cand_p50_ms": round(float(np.percentile(cand_ms, 50)), 2),
    }
    return report


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["register", "table", "gate", "shadow"])
    ap.add_argument("--min-rel-gain", type=float, default=0.03)
    ap.add_argument("--max-p95-ms", type=float, default=10.0)
    ap.add_argument("--max-slice-regression", type=float, default=0.05)
    a = ap.parse_args()

    if a.action == "register":
        register()
    elif a.action == "table":
        print_registry()
    elif a.action == "gate":
        out = promotion_gate(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms,
                             max_slice_regression=a.max_slice_regression)
        print(json.dumps(out, indent=2))
    elif a.action == "shadow":
        print(json.dumps(shadow(), indent=2))
