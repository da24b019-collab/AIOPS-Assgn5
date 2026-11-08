"""
autoscale_demo.py  -  shows the candidate deployment scaling up under load and back down.

Run from the submission root:   python partC/autoscale_demo.py
Sends all traffic to v2 (weight 1.0) with 20 ms of simulated extra work per request,
from 8 client threads for 25 s, and prints the number of v2 replicas every 5 s.
"""
import sys
import threading
import time
from pathlib import Path

import requests
import ray
from ray import serve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eta_ray  # noqa: E402

URL = "http://127.0.0.1:8000/v1/models/eta:predict"
ROW = {"distance_km": 10, "n_stops": 3, "hour": 8, "weekday": 1,
       "traffic_index": 0.4, "rain": 0, "weight_kg": 4}


def v2_replicas():
    dep = serve.status().applications["eta"].deployments["EtaModel_v2"]
    return dict(dep.replica_states)


def main():
    ray.init(num_cpus=2, runtime_env={"env_vars": {"PYTHONPATH": str(HERE)}},
             include_dashboard=False, log_to_driver=False)
    serve.run(eta_ray.build(weight=1.0, extra_work_ms=20), name="eta", route_prefix="/")
    print(f"candidate autoscaling_config = {eta_ray.CANDIDATE_AUTOSCALING}")

    stop_at = time.time() + 25

    def client():
        session = requests.Session()
        while time.time() < stop_at:
            session.post(URL, json={"customer_id": "load", "instances": [ROW]}, timeout=30)

    threads = [threading.Thread(target=client) for _ in range(8)]
    for t in threads:
        t.start()
    for second in range(0, 25, 5):
        print(f"t={second:2d}s under load (8 clients, 20 ms extra work): EtaModel_v2 replicas={v2_replicas()}")
        time.sleep(5)
    for t in threads:
        t.join()
    print(f"load stopped: {v2_replicas()}")
    time.sleep(40)                       # longer than downscale_delay_s = 30
    print(f"40 s after load stopped: {v2_replicas()}")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
