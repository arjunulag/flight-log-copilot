"""
Unit tests for the analysis pipeline. They use small synthetic flights, so
they run without downloading any logs:

    cd engine && python -m pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inject  # noqa: E402
from detect import ChannelZDetector  # noqa: E402
from features import CHANNEL_NAMES, SUBSYSTEM, WIN, flight_windows  # noqa: E402
from signatures import SignatureModel, _nmf, nnls_rows, persist  # noqa: E402


def synthetic_flight(seed: int = 0, duration: float = 120.0, fid: str = "synthetic") -> dict:
    """A hovering quadrotor: airborne from 5 s to duration-5 s, with sensor noise."""
    rng = np.random.default_rng(seed)

    def ts(hz):
        return np.arange(0, duration, 1 / hz)

    t_imu = ts(200)
    imu = {"t": t_imu, "ax": rng.normal(0, 0.3, len(t_imu)), "ay": rng.normal(0, 0.3, len(t_imu)),
           "az": -9.81 + rng.normal(0, 0.4, len(t_imu)),
           **{k: rng.normal(0, 0.02, len(t_imu)) for k in ("gx", "gy", "gz")}}
    t20 = ts(20)
    att = {"t": t20, **{k: rng.normal(0, 0.01, len(t20)) for k in ("roll", "pitch", "yaw")}}
    att_sp = {"t": t20, "roll": np.zeros(len(t20)), "pitch": np.zeros(len(t20)), "yaw": np.zeros(len(t20)),
              "thrust": np.full(len(t20), 0.5)}
    t50 = ts(50)
    rates_sp = {"t": t50, **{k: np.zeros(len(t50)) for k in ("p", "q", "r")}}
    t10 = ts(10)
    pos = {"t": t10, "x": rng.normal(0, 0.1, len(t10)), "y": rng.normal(0, 0.1, len(t10)),
           "z": -10 + rng.normal(0, 0.05, len(t10)), **{k: rng.normal(0, 0.05, len(t10)) for k in ("vx", "vy", "vz")},
           "eph": np.full(len(t10), 0.5), "epv": np.full(len(t10), 0.8)}
    pos_sp = {"t": t10, "x": np.zeros(len(t10)), "y": np.zeros(len(t10)), "z": np.full(len(t10), -10.0),
              **{k: np.zeros(len(t10)) for k in ("vx", "vy", "vz")}}
    motors = {"t": t50, **{f"m{i}": 0.5 + rng.normal(0, 0.01, len(t50)) for i in range(4)}}
    t5 = ts(5)
    current = 12 + rng.normal(0, 0.3, len(t5))
    batt = {"t": t5, "voltage": 16.4 - 0.004 * t5 - 0.02 * current + rng.normal(0, 0.01, len(t5)),
            "current": current, "remaining": np.linspace(1, 0.8, len(t5))}
    gps = {"t": t5, "eph": np.full(len(t5), 0.6), "epv": np.full(len(t5), 0.9), "sats": np.full(len(t5), 18.0),
           "fix": np.full(len(t5), 3.0), "noise": np.zeros(len(t5)), "jamming": np.zeros(len(t5))}
    est = {"t": t5, **{k: np.abs(rng.normal(0.1, 0.03, len(t5))) for k in ("vel", "pos", "hgt", "hdg")}}
    t1 = ts(1)
    land = {"t": t1, "landed": ((t1 < 5) | (t1 > duration - 5)).astype(float)}
    status = {"t": t1, "nav_state": np.full(len(t1), 2.0), "armed": np.ones(len(t1)), "failsafe": np.zeros(len(t1))}
    topics = dict(imu=imu, att=att, att_sp=att_sp, rates_sp=rates_sp, pos=pos, pos_sp=pos_sp, motors=motors,
                  batt=batt, gps=gps, est=est, land=land, status=status)
    meta = {"id": fid, "hardware": "SIM", "firmware": "v0", "imu_hz": 200.0, "log_duration_s": duration,
            "airborne_s": duration - 10}
    return {"topics": topics, "meta": meta, "messages": []}


# ---------------------------------------------------------------- features

def test_windows_shape_and_nonnegative():
    w = flight_windows(synthetic_flight())
    assert w.X.shape[1] == len(CHANNEL_NAMES) == 46
    # 2 s windows, 1 s hop, airborne 5..115 s minus a 3 s edge at each end.
    assert 100 <= len(w.t) <= 106
    assert (w.X >= 0).all() and np.isfinite(w.X).all()


def test_gnss_gap_is_a_dropout_not_zero_satellites():
    f = synthetic_flight()
    g = f["topics"]["gps"]
    keep = (g["t"] < 50) | (g["t"] > 62)
    f["topics"]["gps"] = {k: v[keep] for k, v in g.items()}
    w = flight_windows(f)
    drop = w.X[:, CHANNEL_NAMES.index("gnss.dropout")]
    sats = w.X[:, CHANNEL_NAMES.index("gnss.sat_deficit")]
    inside = (w.t > 51) & (w.t < 59)
    assert drop[inside].min() > 5
    assert drop[w.t < 40].max() == 0
    assert sats.max() == 0  # 18 satellites whenever there was data


# ---------------------------------------------------------------- inject

@pytest.mark.parametrize("fault", inject.FAULTS)
def test_injection_changes_only_inside_interval(fault):
    f = synthetic_flight()
    g, lab = inject.inject(f, fault, np.random.default_rng(1), severity=1.0)
    w0, w1 = flight_windows(f), flight_windows(g)
    y = inject.window_labels(w1.t, WIN, lab["t0"], lab["t1"])
    diff = np.abs(w1.X - w0.X).sum(1)
    assert diff[y == 1].mean() > 10 * (diff[y == 0].mean() + 1e-9)


def test_gnss_injection_refuses_flights_without_gnss():
    f = synthetic_flight()
    f["topics"]["gps"]["eph"][:] = 0
    f["topics"]["gps"]["sats"][:] = 0
    with pytest.raises(ValueError):
        inject.inject(f, "gnss_degradation", np.random.default_rng(0))


def test_window_labels():
    t = np.arange(0, 20, 1.0)
    y = inject.window_labels(t, 2.0, 5.0, 10.0)
    assert y[5] == 1 and y[8] == 1          # fully inside
    assert y[0] == 0 and y[15] == 0         # clear of the fault
    assert y[4] == 1 and y[9] == 1          # 50% overlap counts
    assert y[3] == 0 and y[10] == 0         # touches only the edge


# ---------------------------------------------------------------- signatures

def test_nmf_recovers_planted_signatures():
    rng = np.random.default_rng(0)
    W_true = rng.gamma(0.3, 1.0, (3, 30))
    W_true /= W_true.sum(1, keepdims=True)
    H = rng.gamma(1.0, 1.0, (2000, 3))
    X = H @ W_true + rng.uniform(0, 1e-3, (2000, 30))
    _, W = _nmf(X, 3, seed=0)
    cos = (W_true / np.linalg.norm(W_true, axis=1, keepdims=True)) @ (W / np.linalg.norm(W, axis=1, keepdims=True)).T
    assert cos.max(1).min() > 0.98


def test_nnls_refit_is_nonnegative_and_exact_on_the_span():
    rng = np.random.default_rng(1)
    W = rng.random((4, 20))
    h = np.array([[0.5, 0.0, 2.0, 1.0]])
    assert np.allclose(nnls_rows(h @ W, W), h, atol=1e-6)
    assert (nnls_rows(rng.random((10, 20)), W) >= 0).all()


def test_persistence_removes_spikes_keeps_sustained_changes():
    z = np.zeros(60)
    z[10] = 50          # one-window transient
    z[30:45] = 5        # sustained change
    p = persist(z)
    assert p[10] == 0
    assert (p[32:43] == 5).all()


# ---------------------------------------------------------------- detection

@pytest.fixture(scope="module")
def fleet():
    return [flight_windows(synthetic_flight(seed=s, fid=f"f{s}")) for s in range(8)]


def test_detector_finds_and_diagnoses_injected_fault(fleet):
    det = ChannelZDetector().fit([w.X for w in fleet])
    f = synthetic_flight(seed=99)
    g, lab = inject.inject(f, "battery_sag", np.random.default_rng(3), severity=1.5)
    w = flight_windows(g)
    events = det.events(w.t, det.score(w.X))
    hit = [e for e in events if e["t0"] < lab["t1"] and e["t1"] > lab["t0"]]
    assert hit, "injected battery sag was not detected"
    assert hit[0]["subsystem"] == "power"


def test_signature_model_fits_and_scores(fleet):
    m = SignatureModel.fit(np.vstack([w.X for w in fleet]), k=4, flights=[w.X for w in fleet])
    assert m.W.shape == (4, len(CHANNEL_NAMES))
    assert np.allclose(m.W.sum(1), 1)
    sc = m.score_flight(fleet[0].X)
    assert sc["score"].shape == (len(fleet[0].t),)
    assert len(m.component_names) == 4 + len(set(SUBSYSTEM.values()))
