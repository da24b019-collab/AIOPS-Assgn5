"""
ray_live.py  -  live demo of the Part C Ray Serve app on port 8001 (so it can run next to Part A on 8000).

Run from the submission root:
    python partC/ray_live.py serve     # terminal A: starts Ray (2 CPUs) + the app, keeps running (Ctrl+C stops)
    python partC/ray_live.py ask       # terminal B: sends a few requests and prints which arm each customer gets
"""
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8001/v1/models/eta:predict"
ROW = {"distance_km": 12.5, "n_stops": 4, "hour": 8, "weekday": 2,
       "traffic_index": 0.3, "rain": 0, "weight_kg": 5}


def serve_forever():
    import ray
    from ray import serve
    sys.path.insert(0, str(HERE))
    import eta_ray

    ray.init(num_cpus=2, runtime_env={"env_vars": {"PYTHONPATH": str(HERE)}},
             include_dashboard=True, dashboard_host="127.0.0.1", dashboard_port=8265, log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": 8001})
    serve.run(eta_ray.build(weight=0.2), name="eta", route_prefix="/")
    print(f"Ray cluster CPUs: {ray.cluster_resources().get('CPU')}", flush=True)
    for name, dep in serve.status().applications["eta"].deployments.items():
        print(f"  {name:12s} replicas={dict(dep.replica_states)}", flush=True)
    print("Ray Serve app is running on http://127.0.0.1:8001  (weight = 0.2). Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        serve.shutdown()
        ray.shutdown()


def ask():
    def call(customer, beta=False):
        headers = {"X-Beta": "1"} if beta else {}
        r = requests.post(URL, json={"customer_id": customer, "instances": [ROW]}, headers=headers, timeout=30)
        out = r.json()
        return out["arm"], out["predictions"][0]

    customers = ["cust-0001", "cust-0002", "cust-0003", "cust-0005", "cust-0008", "cust-0010"]
    print("customer     1st call        2nd call        (weight 0.2)")
    for c in customers:
        a1, p1 = call(c)
        a2, p2 = call(c)
        print(f"{c}    {a1}  {p1:6.1f} min   {a2}  {p2:6.1f} min")
    on_v1 = [c for c in customers if call(c)[0] == "v1"][:2]
    print("\nwith header X-Beta: 1")
    for c in on_v1:
        arm, pred = call(c, beta=True)
        print(f"{c}    {arm}  {pred:6.1f} min")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ask":
        ask()
    else:
        serve_forever()
