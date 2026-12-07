"""
Synthetic fault injection into real flight logs.

Public logs have no fault labels, so detection is benchmarked by adding a
known fault to a copy of a real flight's raw topics over a known interval,
then asking each detector to find it. Faults are injected *before* feature
extraction, so they go through exactly the same pipeline as real data.

Each fault is a simplified physical model, not a simulation of the closed
loop. The README lists what each one does and does not capture.
"""

from __future__ import annotations

import copy

import numpy as np

from ulog_extract import airborne_intervals

FAULTS = ["prop_damage", "motor_degradation", "gnss_degradation", "battery_sag", "control_oscillation"]

# The subsystem a correct diagnosis should point to.
EXPECTED_SUBSYSTEM = {
    "prop_damage": {"vibration"},
    "motor_degradation": {"propulsion"},
    "gnss_degradation": {"navigation", "position"},
    "battery_sag": {"power"},
    "control_oscillation": {"attitude", "vibration"},
}


def _ramp(t, a, b, rise=1.0):
    """0 outside [a, b], 1 inside, with a short linear ramp at each end."""
    return np.clip(np.minimum((t - a) / rise, (b - t) / rise), 0, 1)


def inject(flight: dict, fault: str, rng: np.random.Generator, duration: tuple[float, float] = (15, 30),
           severity: float | None = None) -> tuple[dict, dict]:
    """Return (modified copy of flight, label {fault, t0, t1, severity})."""
    spans = [(a + 8, b - 8) for a, b in airborne_intervals(flight) if b - a > 16 + duration[0]]
    if not spans:
        raise ValueError("flight too short for injection")
    a, b = spans[rng.integers(len(spans))]
    dur = float(min(rng.uniform(*duration), b - a))
    t0 = float(rng.uniform(a, b - dur))
    t1 = t0 + dur
    sev = float(severity if severity is not None else rng.uniform(0.5, 1.5))

    f = copy.deepcopy(flight)
    T = f["topics"]

    if fault == "gnss_degradation":
        gps = T.get("gps")
        if gps is None or not np.nanmedian(gps["eph"]) > 0 or not np.nanmedian(gps["sats"]) > 0:
            raise ValueError("flight has no GNSS (indoor / vision-based navigation)")

    if fault == "prop_damage":
        # A chipped / unbalanced prop: a once-per-rev vibration line. Real rotor
        # speeds are ~100+ Hz and alias; we place the line in-band (12-40 Hz).
        imu = T["imu"]
        g = _ramp(imu["t"], t0, t1)
        freq = rng.uniform(12, 40)
        ph = rng.uniform(0, 2 * np.pi, 6)
        amp_a, amp_g = 1.5 * sev, 0.08 * sev
        for i, k in enumerate(("ax", "ay", "az")):
            imu[k] = imu[k] + g * amp_a * (1.0 if k != "az" else 0.6) * np.sin(2 * np.pi * freq * imu["t"] + ph[i])
        for i, k in enumerate(("gx", "gy", "gz")):
            imu[k] = imu[k] + g * amp_g * np.sin(2 * np.pi * freq * imu["t"] + ph[3 + i])

    elif fault == "motor_degradation":
        # A weak motor: the allocator commands it harder to hold attitude, so
        # its command sits persistently above the others.
        mot = T["motors"]
        g = _ramp(mot["t"], t0, t1, rise=3.0)
        m = int(rng.integers(4))
        d = 0.10 * sev
        for i in range(4):
            mot[f"m{i}"] = np.clip(mot[f"m{i}"] + g * (d if i == m else -d / 3), 0, 1)
        att = T["att"]
        ga = _ramp(att["t"], t0, t1, rise=3.0)
        att["roll"] = att["roll"] + ga * np.radians(1.0 * sev) * np.sin(2 * np.pi * 0.7 * att["t"])

    elif fault == "gnss_degradation":
        # Multipath / partial sky view: accuracy collapses, satellites drop,
        # the EKF's GNSS innovation test ratios climb and the position wanders.
        gps = T.get("gps")
        if gps is not None:
            g = _ramp(gps["t"], t0, t1)
            k = 1 + 5 * sev * g
            gps["eph"] = gps["eph"] * k
            gps["epv"] = gps["epv"] * k
            gps["sats"] = np.clip(gps["sats"] - np.round(6 * sev * g), 4, None)
        est = T.get("est")
        if est is not None:
            g = _ramp(est["t"], t0, t1)
            est["pos"] = est["pos"] + g * 0.8 * sev
            est["vel"] = est["vel"] + g * 0.5 * sev
        pos = T["pos"]
        g = _ramp(pos["t"], t0, t1)
        dt = np.diff(pos["t"], prepend=pos["t"][0])
        walk = np.cumsum(rng.normal(0, 1, (2, len(dt))) * np.sqrt(np.clip(dt, 0, 1)), axis=1)
        walk -= walk[:, [np.searchsorted(pos["t"], t0)]]
        pos["x"] = pos["x"] + g * 1.2 * sev * walk[0]
        pos["y"] = pos["y"] + g * 1.2 * sev * walk[1]
        pos["eph"] = pos["eph"] * (1 + 3 * sev * g)

    elif fault == "battery_sag":
        # A failing cell / high internal resistance: extra voltage drop
        # proportional to current.
        bt = T["batt"]
        g = _ramp(bt["t"], t0, t1, rise=2.0)
        i = np.nan_to_num(bt["current"].astype(float))
        i_med = np.median(i[i > 0.5]) if np.any(i > 0.5) else 1.0
        v_med = np.median(bt["voltage"][bt["voltage"] > 1])
        drop = 0.05 * sev * v_med * np.clip(i / i_med, 0.3, 3)
        bt["voltage"] = bt["voltage"] - g * drop

    elif fault == "control_oscillation":
        # Over-tuned rate loop / loose arm: a low-frequency roll-pitch
        # oscillation visible in attitude, body rates and motor commands.
        freq = rng.uniform(1.5, 4.0)
        amp = np.radians(3.0 * sev)
        att = T["att"]
        att["roll"] = att["roll"] + _ramp(att["t"], t0, t1) * amp * np.sin(2 * np.pi * freq * att["t"])
        att["pitch"] = att["pitch"] + _ramp(att["t"], t0, t1) * 0.6 * amp * np.cos(2 * np.pi * freq * att["t"])
        imu = T["imu"]
        gi = _ramp(imu["t"], t0, t1)
        w = 2 * np.pi * freq
        imu["gx"] = imu["gx"] + gi * amp * w * np.cos(w * imu["t"])
        imu["gy"] = imu["gy"] - gi * 0.6 * amp * w * np.sin(w * imu["t"])
        mot = T["motors"]
        gm = _ramp(mot["t"], t0, t1)
        osc = 0.04 * sev * np.sin(w * mot["t"])
        for i, s in enumerate((1, -1, 1, -1)):
            mot[f"m{i}"] = np.clip(mot[f"m{i}"] + gm * s * osc, 0, 1)
    else:
        raise ValueError(f"unknown fault {fault!r}; choose from {FAULTS}")

    return f, {"fault": fault, "t0": t0, "t1": t1, "severity": sev}


def window_labels(t_start: np.ndarray, win: float, t0: float, t1: float) -> np.ndarray:
    """+1 = window at least half inside the fault, 0 = clear of it, -1 = partial (ignored)."""
    overlap = np.clip(np.minimum(t_start + win, t1) - np.maximum(t_start, t0), 0, None) / win
    lab = np.where(overlap >= 0.5, 1, np.where(overlap == 0, 0, -1))
    return lab
