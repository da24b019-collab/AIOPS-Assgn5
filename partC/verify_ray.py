"""
verify_ray.py  -  Part C2: deploy eta_ray on a 2-CPU Ray and check the sticky canary.

Run from the submission root:
    python partC/verify_ray.py | tee partC/verify_output.txt

Checks (each one is an assert, and prints the evidence):
  (a) with weight 0.2, the share of 1000 customers sent to v2 is within 0.2 +/- 0.04
  (b) 200 customers get the same arm on a second call
  (c) every customer keeps the same arm after the app is deleted and deployed again
  (d) after raising weight 0.2 -> 0.5 no customer moves from v2 back to v1
  (e) the X-Beta: 1 header forces v2 for 50 requests (from customers normally on v1)
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import ray
from ray import serve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import eta_ray  # noqa: E402
from eta_data import FEATURES  # noqa: E402

APP_NAME = "eta"
URL = "http://127.0.0.1:8000/v1/models/eta:predict"
CUSTOMERS = [f"cust-{i:04d}" for i in range(1000)]
ROW = pd.read_csv(ROOT / "data" / "eta_fresh.csv")[FEATURES].iloc[0].to_dict()   # one valid delivery


def deploy(weight):
    serve.run(eta_ray.build(weight=weight), name=APP_NAME, route_prefix="/")
    wait_until_healthy()


def wait_until_healthy(timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if requests.get("http://127.0.0.1:8000/healthz", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError("Serve app did not become healthy")


def call(customer_id, beta=False):
    headers = {"X-Beta": "1"} if beta else {}
    r = requests.post(URL, json={"customer_id": customer_id, "instances": [ROW]},
                      headers=headers, timeout=30)
    r.raise_for_status()
    out = r.json()
    # the arm label and the version of the model that actually answered must agree
    assert out["arm"] == out["model_version"], out
    return out["arm"]


def arms_for(customers):
    """Ask the service for every customer (8 threads in parallel to save time)."""
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(customers, pool.map(call, customers)))


def main():
    os.chdir(ROOT)
    # Limit Ray to 2 CPUs and make sure worker processes can import eta_ray.
    ray.init(num_cpus=2, runtime_env={"env_vars": {"PYTHONPATH": str(HERE)}},
             include_dashboard=False, log_to_driver=False)
    print(f"Ray cluster resources: {ray.cluster_resources()}")

    print("\n=== deploy with weight = 0.2 ===")
    deploy(0.2)
    status = serve.status().applications[APP_NAME]
    for name, dep in status.deployments.items():
        print(f"  {name:12s} status={dep.status}  replicas={dict(dep.replica_states)}")
    print(f"  CPU per replica: router={eta_ray.ROUTER_CPUS}, model={eta_ray.MODEL_CPUS}; "
          f"max total = {eta_ray.ROUTER_CPUS + 2 * eta_ray.MODEL_CPUS + 3 * eta_ray.MODEL_CPUS} CPUs")
    print(f"  candidate autoscaling_config = {eta_ray.CANDIDATE_AUTOSCALING}")

    # (a) share of customers on the candidate
    first = arms_for(CUSTOMERS)
    share = sum(a == "v2" for a in first.values()) / len(CUSTOMERS)
    print(f"\n(a) customers on v2: {share * 1000:.0f}/1000 = {share:.3f}  (target 0.20 +/- 0.04)")
    assert abs(share - 0.2) <= 0.04, share
    # the service agrees with the pure bucketing function for every customer
    assert all(first[c] == eta_ray.choose_arm(c, 0.2) for c in CUSTOMERS)
    print("    PASS (and all 1000 match eta_ray.choose_arm computed locally)")

    # (b) stickiness on a second call
    sample = CUSTOMERS[:200]
    second = arms_for(sample)
    changed = [c for c in sample if second[c] != first[c]]
    print(f"\n(b) 200 customers called again: {len(changed)} changed arm "
          f"(v2 in sample: {sum(first[c] == 'v2' for c in sample)})")
    assert not changed
    print("    PASS")

    # (c) delete and redeploy the identical app -> new replica processes, same answers
    old_pids = {requests.post(URL, json={"customer_id": "x", "instances": [ROW]}).json()["served_by"]}
    serve.delete(APP_NAME)
    deploy(0.2)
    new_pids = {requests.post(URL, json={"customer_id": "x", "instances": [ROW]}).json()["served_by"]}
    after_redeploy = arms_for(CUSTOMERS)
    changed = [c for c in CUSTOMERS if after_redeploy[c] != first[c]]
    print(f"\n(c) after serve.delete + redeploy (replica before {old_pids}, after {new_pids}): "
          f"{len(changed)}/1000 changed arm")
    assert not changed
    print("    PASS")

    # (d) raise the weight to 0.5: v2 customers must stay on v2
    deploy(0.5)
    raised = arms_for(CUSTOMERS)
    was_v2 = [c for c in CUSTOMERS if first[c] == "v2"]
    moved_back = [c for c in was_v2 if raised[c] == "v1"]
    new_share = sum(a == "v2" for a in raised.values()) / len(CUSTOMERS)
    newly_added = sum(1 for c in CUSTOMERS if first[c] == "v1" and raised[c] == "v2")
    print(f"\n(d) weight 0.2 -> 0.5: v2 share now {new_share:.3f}; "
          f"{len(moved_back)}/{len(was_v2)} former v2 customers moved back to v1; "
          f"{newly_added} customers newly moved v1 -> v2")
    assert not moved_back
    print("    PASS")

    # (e) header override for 50 customers who are normally on v1 (at weight 0.5)
    v1_customers = [c for c in CUSTOMERS if raised[c] == "v1"][:50]
    with ThreadPoolExecutor(8) as pool:
        forced = list(pool.map(lambda c: call(c, beta=True), v1_customers))
    print(f"\n(e) X-Beta: 1 for 50 customers normally on v1 -> arms {pd.Series(forced).value_counts().to_dict()}")
    assert len(forced) == 50 and all(a == "v2" for a in forced)
    # and without the header they are still on v1 (override is per request only)
    assert all(call(c) == "v1" for c in v1_customers[:10])
    print("    PASS (without the header the same customers still get v1)")

    print("\nALL FIVE CHECKS PASSED")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
