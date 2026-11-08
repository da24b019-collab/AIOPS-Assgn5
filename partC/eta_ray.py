"""
eta_ray.py  -  Part C: Ray Serve application with a sticky (per-customer) canary.

Run from the submission root (Ray limited to 2 CPUs):
    ray start --head --num-cpus 2
    PYTHONPATH=partC serve run eta_ray:build weight=0.1
or simply run the verification script, which starts its own 2-CPU Ray:
    python partC/verify_ray.py

    POST /v1/models/eta:predict
         {"customer_id": "c-42", "instances": [{7 features}, ...]}
    ->   {"predictions": [...], "model_version": "v1", "arm": "v1", "customer_id": "c-42", ...}

Idea credit: the deployment + FastAPI ingress pattern and the use of fractional CPUs follow
the Module 4 lecture notebook. The lecture split traffic per REQUEST at random; here the split
is per CUSTOMER with a stable hash, which is my own change for this assignment.
"""
import hashlib
import os
import time
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, model_validator
from ray import serve

ROOT = Path(__file__).resolve().parent.parent          # submission root (contains data/)
PROD_BUNDLE = str(ROOT / "data" / "eta_v1.joblib")
CAND_BUNDLE = str(ROOT / "data" / "eta_v2.joblib")

# CPU budget (must fit on 2 CPUs even when the candidate is at its maximum of 3 replicas):
#   router 1 x 0.25 + prod 2 x 0.25 + candidate up to 3 x 0.25  =  1.5 CPUs  (< 2)
ROUTER_CPUS = 0.25
MODEL_CPUS = 0.25

CANDIDATE_AUTOSCALING = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,     # aim for about 2 requests in flight per replica
    "upscale_delay_s": 5,             # react to a real burst within a few seconds
    "downscale_delay_s": 30,          # but wait longer before removing a replica (avoid flapping)
}


def bucket(customer_id: str) -> float:
    """Map a customer id to a number in [0, 1) that is the SAME in every process and every run.

    sha256 is deterministic, unlike Python's hash() which is salted per process.
    We take the first 8 bytes of the digest as an integer and divide by 2**64.
    """
    digest = hashlib.sha256(customer_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def choose_arm(customer_id: str, weight: float, beta_header: str = None) -> str:
    """'v2' (candidate) if the beta header is set or the customer's bucket is below weight."""
    if beta_header == "1":
        return "v2"
    # Because the rule is "bucket < weight", raising weight only ADDS customers to v2;
    # nobody who was already on v2 can move back to v1.
    return "v2" if bucket(customer_id) < weight else "v1"


# ---------------------------------------------------------------------------
# Model deployment: one class, used twice (v1 and v2) with different options.
# ---------------------------------------------------------------------------
@serve.deployment(ray_actor_options={"num_cpus": MODEL_CPUS})
class EtaModel:
    def __init__(self, bundle_path: str, extra_work_ms: float = 0.0):
        bundle = joblib.load(bundle_path)          # loaded once per replica, not per request
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])
        self.extra_work_ms = extra_work_ms
        self.replica = f"{self.version}-pid{os.getpid()}"

    def predict(self, rows: List[Dict]) -> Dict:
        if self.extra_work_ms > 0:
            # Simulated extra CPU work (busy loop, not sleep) so autoscaling can be observed.
            end = time.perf_counter() + self.extra_work_ms / 1000
            while time.perf_counter() < end:
                pass
        X = pd.DataFrame(rows)[self.features]
        preds = [round(float(v), 1) for v in self.model.predict(X)]
        return {"predictions": preds, "model_version": self.version, "served_by": self.replica}


# ---------------------------------------------------------------------------
# Router (HTTP ingress)
# ---------------------------------------------------------------------------
class Delivery(BaseModel):
    """Same input rules as the Part A service, so bad input gets a 422 here as well."""
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def check_feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self


class RoutedRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    instances: List[Delivery] = Field(min_length=1, max_length=500)


api = FastAPI(title="SwiftParcel ETA - sticky canary")


@serve.deployment(ray_actor_options={"num_cpus": ROUTER_CPUS})
@serve.ingress(api)
class Router:
    def __init__(self, prod_handle, cand_handle, weight: float = 0.1):
        self.prod = prod_handle
        self.cand = cand_handle
        self.weight = float(weight)

    @api.post("/v1/models/eta:predict")
    async def predict(self, body: RoutedRequest, request: Request):
        arm = choose_arm(body.customer_id, self.weight, request.headers.get("X-Beta"))
        handle = self.cand if arm == "v2" else self.prod
        result = await handle.predict.remote([row.model_dump() for row in body.instances])
        result["arm"] = arm
        result["customer_id"] = body.customer_id
        return result

    @api.get("/healthz")
    async def healthz(self):
        return {"status": "ok", "candidate_weight": self.weight}


def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    """Return the Serve application (graph of three deployments)."""
    prod = EtaModel.options(name="EtaModel_v1", num_replicas=2).bind(PROD_BUNDLE, extra_work_ms)
    cand = EtaModel.options(name="EtaModel_v2",
                            autoscaling_config=CANDIDATE_AUTOSCALING).bind(CAND_BUNDLE, extra_work_ms)
    return Router.bind(prod, cand, float(weight))
