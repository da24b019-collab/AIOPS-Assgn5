"""
eta_app.py  -  Part A: REST service for the SwiftParcel delivery-time (ETA) model.

Run (from the submission root folder):
    uvicorn partA.eta_app:app --port 8000
    ETA_MODEL=data/eta_v2.joblib uvicorn partA.eta_app:app --port 8000   # serve v2 instead

Endpoints
    POST /v1/models/eta:predict   {"instances": [{7 features}, ...]}  ->  predictions in minutes
    GET  /healthz                 liveness + which model version is loaded
    GET  /metrics                 Prometheus text format (request counter + latency histogram)

Idea credit: the overall structure (pydantic schema, request-id middleware, hand written
Prometheus text) follows the churn service from the Module 4 lecture notebook. The ETA
specific parts (ranges, cross-field rule, error format, metrics names) are written for this task.
"""
import os
import time
import uuid
import threading
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# 1. Load the model ONCE when the module is imported (not on every request).
# ---------------------------------------------------------------------------
def _find_model_file(path_text):
    """Return a usable path for the model file.

    The default path "data/eta_v1.joblib" is relative to the folder we start from.
    If the service is started from inside partA/ that relative path would not exist,
    so we also try it relative to the submission root (one level above this file).
    """
    path = Path(path_text)
    if path.exists() or path.is_absolute():
        return path
    root_path = Path(__file__).resolve().parent.parent / path
    return root_path if root_path.exists() else path


MODEL_PATH = _find_model_file(os.environ.get("ETA_MODEL", "data/eta_v1.joblib"))
_bundle = joblib.load(MODEL_PATH)            # dict {model, feature_columns, version}

model = _bundle["model"]                     # the sklearn estimator (module-level, as required)
FEATURES = list(_bundle["feature_columns"])  # column order the model was trained with
MODEL_VERSION = str(_bundle["version"])      # "v1" or "v2"

MAX_BATCH = 500


# ---------------------------------------------------------------------------
# 2. Input schema. Pydantic checks every range for us and produces readable errors.
# ---------------------------------------------------------------------------
class Delivery(BaseModel):
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)                 # only 0 or 1 are allowed
    weight_kg: float = Field(gt=0, le=1000)       # strictly greater than 0

    @model_validator(mode="after")
    def check_feasible(self):
        # Business rule: a very long route with very many stops cannot be done in one trip.
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self


class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=MAX_BATCH)


# ---------------------------------------------------------------------------
# 3. Very small Prometheus metrics store (no extra library needed).
# ---------------------------------------------------------------------------
# Upper edges of the latency buckets in seconds. Prometheus buckets are cumulative,
# so the bucket "le=0.01" counts every request that took 10 ms or less.
LATENCY_BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]

_metrics_lock = threading.Lock()             # requests are handled by several threads
_request_counts = {}                         # {(path, status): count}
_bucket_counts = [0] * len(LATENCY_BUCKETS)
_latency_sum = 0.0
_latency_count = 0


def record_request(path, status, seconds):
    global _latency_sum, _latency_count
    with _metrics_lock:
        key = (path, str(status))
        _request_counts[key] = _request_counts.get(key, 0) + 1
        for i, upper in enumerate(LATENCY_BUCKETS):
            if seconds <= upper:
                _bucket_counts[i] += 1
        _latency_sum += seconds
        _latency_count += 1


def metrics_text():
    lines = [
        "# HELP eta_requests_total Total HTTP requests by path and status code.",
        "# TYPE eta_requests_total counter",
    ]
    with _metrics_lock:
        for (path, status), count in sorted(_request_counts.items()):
            lines.append(f'eta_requests_total{{path="{path}",status="{status}"}} {count}')
        lines.append("# HELP eta_request_latency_seconds Request latency in seconds.")
        lines.append("# TYPE eta_request_latency_seconds histogram")
        for upper, count in zip(LATENCY_BUCKETS, _bucket_counts):
            lines.append(f'eta_request_latency_seconds_bucket{{le="{upper}"}} {count}')
        lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {_latency_count}')
        lines.append(f"eta_request_latency_seconds_sum {_latency_sum:.6f}")
        lines.append(f"eta_request_latency_seconds_count {_latency_count}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. The application, middleware and error handlers.
# ---------------------------------------------------------------------------
app = FastAPI(title="SwiftParcel ETA service", version=MODEL_VERSION)


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    # Reuse the caller's id so one request can be traced across services; otherwise make one.
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id

    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start

    response.headers["X-Request-ID"] = request_id
    if request.url.path != "/metrics":       # scraping must not count itself
        record_request(request.url.path, response.status_code, elapsed)
    return response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        # loc looks like ("body", "instances", 0, "hour"); drop "body" and join the rest.
        parts = [str(p) for p in err.get("loc", []) if p != "body"]
        details.append({"field": ".".join(parts) or "body", "msg": err.get("msg", "invalid value")})
    return JSONResponse(
        status_code=422,
        content={"error": "validation_failed", "details": details,
                 "request_id": request.state.request_id},
    )


@app.post("/v1/models/eta:predict")
def predict(body: PredictRequest, request: Request):
    # A plain "def" endpoint: FastAPI runs it in a worker thread, so the CPU bound
    # sklearn call does not block the event loop.
    request_id = request.state.request_id
    try:
        rows = pd.DataFrame([item.model_dump() for item in body.instances])[FEATURES]
        raw = model.predict(rows)
        predictions = [round(float(value), 1) for value in raw]   # same order as the input rows
    except Exception:
        # Never leak a stack trace or model internals to the client.
        return JSONResponse(status_code=500,
                            content={"error": "internal_error", "request_id": request_id})
    return {"predictions": predictions, "model_version": MODEL_VERSION, "request_id": request_id}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(metrics_text(), media_type="text/plain; version=0.0.4")
