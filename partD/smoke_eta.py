"""
smoke_eta.py  -  Part D: release gate. Decides if a deployed ETA server may take real traffic.

Usage (exit code 0 = all checks passed, 1 = at least one failed):
    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
    python partD/smoke_eta.py --url ... --expect-version v2 --max-p95-ms 80
    # Ray Serve app from Part C (needs a customer id; X-Beta forces the candidate):
    python partD/smoke_eta.py --url ... --expect-version v2 --customer-id smoke-1 --beta

Checks
  1. health endpoint answers 200
  2. a valid request returns 200 with one finite, plausible prediction (1 to 2000 minutes)
  3. the answering model has the expected version
  4. batch answers equal single answers in the same order
  5. sanity: a longer distance never gives a shorter ETA
  6. sanity: heavier traffic never gives a shorter ETA
  7. sanity: more stops never give a shorter ETA
  8. invalid input (hour = 25) is rejected with 422
  9. p95 latency of 50 single-row requests is at most --max-p95-ms
"""
import argparse
import math
import sys
import time
from urllib.parse import urlsplit

import requests

BASE_ROW = {"distance_km": 20.0, "n_stops": 5, "hour": 11, "weekday": 2,
            "traffic_index": 0.3, "rain": 0, "weight_kg": 6.0}


class Smoke:
    def __init__(self, args):
        self.url = args.url
        self.args = args
        self.session = requests.Session()
        self.headers = {"X-Beta": "1"} if args.beta else {}
        self.results = []

    # ---------- helpers ----------
    def post(self, rows):
        body = {"instances": rows}
        if self.args.customer_id:
            body["customer_id"] = self.args.customer_id
        return self.session.post(self.url, json=body, headers=self.headers, timeout=10)

    def predict(self, rows):
        r = self.post(rows)
        r.raise_for_status()
        return r.json()

    def row(self, **changes):
        out = dict(BASE_ROW)
        out.update(changes)
        return out

    def check(self, name, func):
        """Run one check; any exception or False counts as a failure."""
        try:
            ok, evidence = func()
        except Exception as exc:                      # e.g. connection refused, bad JSON
            ok, evidence = False, f"error: {exc.__class__.__name__}: {exc}"
        self.results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name:38s} {evidence}")

    def is_non_decreasing(self, field, values):
        preds = self.predict([self.row(**{field: v}) for v in values])["predictions"]
        ok = all(b >= a for a, b in zip(preds, preds[1:]))
        return ok, f"{field} {values} -> ETA {preds}"

    # ---------- the checks ----------
    def health(self):
        parts = urlsplit(self.url)
        r = self.session.get(f"{parts.scheme}://{parts.netloc}/healthz", timeout=5)
        return r.status_code == 200, f"status {r.status_code} {r.text[:80]}"

    def valid_prediction(self):
        out = self.predict([self.row()])
        value = out["predictions"][0]
        ok = len(out["predictions"]) == 1 and math.isfinite(value) and 1 <= value <= 2000
        return ok, f"prediction {value} min"

    def version(self):
        got = self.predict([self.row()]).get("model_version")
        return got == self.args.expect_version, f"expected {self.args.expect_version}, got {got}"

    def batch_matches_single(self):
        rows = [self.row(distance_km=d) for d in (3.0, 45.0, 12.0)]
        batch = self.predict(rows)["predictions"]
        single = [self.predict([r])["predictions"][0] for r in rows]
        return batch == single, f"batch {batch} vs single {single}"

    def invalid_is_422(self):
        r = self.post([self.row(hour=25)])
        return r.status_code == 422, f"status {r.status_code}"

    def latency(self):
        timings = []
        for _ in range(50):
            t0 = time.perf_counter()
            self.predict([self.row()])
            timings.append((time.perf_counter() - t0) * 1000)
        timings.sort()
        p95 = timings[int(0.95 * len(timings)) - 1]
        return p95 <= self.args.max_p95_ms, f"p95 {p95:.1f} ms (limit {self.args.max_p95_ms} ms)"

    def run(self):
        self.check("1 health endpoint", self.health)
        self.check("2 valid request -> plausible ETA", self.valid_prediction)
        self.check("3 expected model version", self.version)
        self.check("4 batch == single, same order", self.batch_matches_single)
        self.check("5 sanity: longer distance not faster",
                   lambda: self.is_non_decreasing("distance_km", [5.0, 20.0, 60.0, 120.0]))
        self.check("6 sanity: more traffic not faster",
                   lambda: self.is_non_decreasing("traffic_index", [0.0, 0.5, 1.0]))
        self.check("7 sanity: more stops not faster",
                   lambda: self.is_non_decreasing("n_stops", [1, 8, 20]))
        self.check("8 invalid input -> 422", self.invalid_is_422)
        self.check("9 latency p95", self.latency)
        passed = sum(self.results)
        print(f"\n{passed}/{len(self.results)} checks passed -> "
              f"{'RELEASE ALLOWED' if all(self.results) else 'RELEASE BLOCKED'}")
        return 0 if all(self.results) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Smoke test for an ETA prediction server")
    ap.add_argument("--url", required=True, help="full predict URL")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--customer-id", default=None, help="needed for the Part C Ray router")
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1 (Part C: force candidate)")
    sys.exit(Smoke(ap.parse_args()).run())
