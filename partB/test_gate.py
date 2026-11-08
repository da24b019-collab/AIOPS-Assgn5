"""
test_gate.py  -  unit tests for decide() using made-up numbers (no MLflow server needed).

Run from the submission root:   pytest partB -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eta_mlflow import decide  # noqa: E402

# prod model metrics used by most tests (round numbers make the boundaries easy to see)
PROD = {"mae": 10.0, "mae_rush": 20.0, "mae_rain": 12.0, "p95_ms": 2.0}


def cand(**changes):
    """A candidate that clearly passes every criterion; override single values per test."""
    c = {"mae": 8.0, "mae_rush": 15.0, "mae_rain": 9.0, "p95_ms": 3.0}
    c.update(changes)
    return c


def test_clear_winner_is_promoted():
    out = decide(PROD, cand())
    assert out["promote"] is True
    assert set(out["criteria"]) == {"mae_gain", "latency_p95", "slice_rush_ok", "slice_rain_ok"}
    assert all(out["criteria"].values())


def test_returns_only_bool_criteria():
    out = decide(PROD, cand())
    assert all(isinstance(v, bool) for v in out["criteria"].values())


# ---------- overall MAE gain (default 3 %) ----------
def test_mae_gain_exactly_on_threshold_passes():
    assert decide(PROD, cand(mae=9.7))["criteria"]["mae_gain"] is True       # gain = 3.0 %


def test_mae_gain_just_inside_passes():
    assert decide(PROD, cand(mae=9.69))["promote"] is True                   # gain = 3.1 %


def test_mae_gain_just_outside_fails():
    out = decide(PROD, cand(mae=9.71))                                       # gain = 2.9 %
    assert out["criteria"]["mae_gain"] is False
    assert out["promote"] is False


def test_worse_candidate_fails():
    assert decide(PROD, cand(mae=11.0))["promote"] is False


def test_custom_min_rel_gain():
    # a 20 % gain passes the default but fails when we ask for 60 %
    assert decide(PROD, cand(mae=8.0))["promote"] is True
    assert decide(PROD, cand(mae=8.0), min_rel_gain=0.60)["promote"] is False


# ---------- latency (default 10 ms) ----------
def test_latency_on_and_just_inside_threshold():
    assert decide(PROD, cand(p95_ms=10.0))["criteria"]["latency_p95"] is True
    assert decide(PROD, cand(p95_ms=9.99))["promote"] is True


def test_latency_just_outside_fails():
    out = decide(PROD, cand(p95_ms=10.01))
    assert out["criteria"]["latency_p95"] is False
    assert out["promote"] is False


# ---------- slices (default: at most 5 % worse than prod) ----------
def test_rush_slice_small_regression_allowed():
    # 20.0 -> 20.9 is 4.5 % worse: still inside the allowed 5 %
    out = decide(PROD, cand(mae_rush=20.9))
    assert out["criteria"]["slice_rush_ok"] is True and out["promote"] is True


def test_rush_slice_regression_just_outside_blocks_even_with_big_overall_gain():
    # overall MAE is 50 % better, but rush hour is 5.5 % worse -> must not promote
    out = decide(PROD, cand(mae=5.0, mae_rush=21.1))
    assert out["criteria"]["slice_rush_ok"] is False
    assert out["promote"] is False


def test_rain_slice_boundary():
    assert decide(PROD, cand(mae_rain=12.6))["criteria"]["slice_rain_ok"] is True    # exactly +5 %
    assert decide(PROD, cand(mae_rain=12.59))["criteria"]["slice_rain_ok"] is True   # +4.9 %
    out = decide(PROD, cand(mae_rain=12.61))                                         # +5.1 %
    assert out["criteria"]["slice_rain_ok"] is False and out["promote"] is False


def test_decide_does_not_modify_inputs():
    p, c = dict(PROD), cand()
    decide(p, c)
    assert p == PROD and c == cand()
