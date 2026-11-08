"""
smoke_on_ray.py  -  starts the Part C Ray app on 2 CPUs and runs smoke_eta.py against it.

Run from the submission root:   python partD/smoke_on_ray.py
The X-Beta header is sent so the request is forced to the candidate (v2).
"""
import subprocess
import sys
from pathlib import Path

import ray
from ray import serve

ROOT = Path(__file__).resolve().parent.parent
PART_C = ROOT / "partC"
sys.path.insert(0, str(PART_C))
import eta_ray  # noqa: E402

ray.init(num_cpus=2, runtime_env={"env_vars": {"PYTHONPATH": str(PART_C)}},
         include_dashboard=False, log_to_driver=False)
serve.run(eta_ray.build(weight=0.1), name="eta", route_prefix="/")

cmd = [sys.executable, str(ROOT / "partD" / "smoke_eta.py"),
       "--url", "http://127.0.0.1:8000/v1/models/eta:predict",
       "--expect-version", "v2", "--customer-id", "smoke-1", "--beta"]
print("$ python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict "
      "--expect-version v2 --customer-id smoke-1 --beta   (against the Part C Ray app)", flush=True)
code = subprocess.run(cmd).returncode
print("exit code:", code)

serve.shutdown()
ray.shutdown()
sys.exit(code)
