"""
Convert a PX4 ULog file into a compact, standardised per-flight cache.

Every flight becomes one .npz with a fixed set of "topics" (dicts of arrays
sharing a time base in seconds from log start), so the rest of the engine
never touches ULog details or firmware-version differences.

Privacy: GPS latitude/longitude are never extracted. Positions are kept only
in the EKF's local frame (metres from the takeoff reference).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pyulog import ULog

# PX4 nav_state values worth naming in the UI (vehicle_status.msg).
NAV_STATES = {
    0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Loiter",
    5: "RTL", 10: "Acro", 12: "Descend", 13: "Termination", 14: "Offboard",
    15: "Stabilized", 17: "Takeoff", 18: "Land", 19: "Follow", 20: "Precland",
    21: "Orbit", 22: "VTOL takeoff",
}


class ExtractError(ValueError):
    """The log is missing something the analysis needs."""


def _topic(ulog: ULog, name: str, multi_id: int | None = None):
    best = None
    for d in ulog.data_list:
        if d.name != name:
            continue
        if multi_id is not None and d.multi_id != multi_id:
            continue
        # Prefer the instance with the most samples (some are 1-sample stubs).
        if best is None or len(d.data["timestamp"]) > len(best.data["timestamp"]):
            best = d
    return best


def _quat_to_euler(q0, q1, q2, q3):
    roll = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    yaw = np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    return roll, pitch, yaw


def extract(path: str | Path, log_id: str | None = None) -> dict:
    """Parse one ULog and return {"topics": {topic: {field: array}}, "meta", "messages"}."""
    ulog = ULog(str(path))
    t0 = ulog.start_timestamp

    def ts(d):
        return (d.data["timestamp"].astype(np.int64) - t0) / 1e6

    out: dict[str, dict[str, np.ndarray]] = {}

    sc = _topic(ulog, "sensor_combined")
    if sc is None:
        raise ExtractError("no sensor_combined")
    out["imu"] = {
        "t": ts(sc),
        **{f"a{a}": sc.data[f"accelerometer_m_s2[{i}]"] for i, a in enumerate("xyz")},
        **{f"g{a}": sc.data[f"gyro_rad[{i}]"] for i, a in enumerate("xyz")},
    }

    att = _topic(ulog, "vehicle_attitude")
    if att is None:
        raise ExtractError("no vehicle_attitude")
    r, p, y = _quat_to_euler(*(att.data[f"q[{i}]"] for i in range(4)))
    out["att"] = {"t": ts(att), "roll": r, "pitch": p, "yaw": y}

    asp = _topic(ulog, "vehicle_attitude_setpoint")
    if asp is None or "q_d[0]" not in asp.data:
        raise ExtractError("no vehicle_attitude_setpoint")
    r, p, y = _quat_to_euler(*(asp.data[f"q_d[{i}]"] for i in range(4)))
    out["att_sp"] = {"t": ts(asp), "roll": r, "pitch": p, "yaw": y, "thrust": -asp.data["thrust_body[2]"]}

    rsp = _topic(ulog, "vehicle_rates_setpoint")
    if rsp is not None:
        out["rates_sp"] = {"t": ts(rsp), "p": rsp.data["roll"], "q": rsp.data["pitch"], "r": rsp.data["yaw"]}

    lp = _topic(ulog, "vehicle_local_position")
    if lp is None:
        raise ExtractError("no vehicle_local_position")
    out["pos"] = {"t": ts(lp), **{k: lp.data[k] for k in ("x", "y", "z", "vx", "vy", "vz", "eph", "epv")}}

    lsp = _topic(ulog, "vehicle_local_position_setpoint")
    if lsp is not None:
        out["pos_sp"] = {"t": ts(lsp), **{k: lsp.data[k] for k in ("x", "y", "z", "vx", "vy", "vz")}}

    # Normalised motor commands (0..1). actuator_motors exists from v1.13 on.
    am = _topic(ulog, "actuator_motors")
    if am is None:
        raise ExtractError("no actuator_motors")
    n_ctrl = sum(1 for k in am.data if k.startswith("control["))
    motors = np.stack([am.data[f"control[{i}]"] for i in range(n_ctrl)], axis=1)
    used = [i for i in range(n_ctrl)
            if np.isfinite(motors[:, i]).mean() > 0.5 and np.nanmax(motors[:, i]) > 0.05]
    if len(used) != 4:
        raise ExtractError(f"expected 4 motors, found {len(used)}")
    out["motors"] = {"t": ts(am), **{f"m{j}": np.nan_to_num(motors[:, i]) for j, i in enumerate(used)}}

    bs = _topic(ulog, "battery_status", 0)
    if bs is None or np.nanmax(bs.data["voltage_v"]) < 3:
        raise ExtractError("no usable battery_status")
    out["batt"] = {"t": ts(bs), "voltage": bs.data["voltage_v"], "current": bs.data["current_a"],
                   "remaining": bs.data["remaining"]}

    gps = _topic(ulog, "vehicle_gps_position")
    if gps is not None:
        g = gps.data
        zeros = np.zeros_like(g["eph"])
        out["gps"] = {"t": ts(gps), "eph": g["eph"], "epv": g["epv"],
                      "sats": g["satellites_used"], "fix": g["fix_type"],
                      "noise": g.get("noise_per_ms", zeros), "jamming": g.get("jamming_indicator", zeros)}

    es = _topic(ulog, "estimator_status", 0) or _topic(ulog, "estimator_status")
    if es is not None:
        nan = np.full(len(es.data["timestamp"]), np.nan)
        out["est"] = {"t": ts(es), **{k: es.data.get(f"{k}_test_ratio", nan) for k in ("vel", "pos", "hgt", "hdg")}}

    ld = _topic(ulog, "vehicle_land_detected")
    if ld is None:
        raise ExtractError("no vehicle_land_detected")
    out["land"] = {"t": ts(ld), "landed": ld.data["landed"]}

    vs = _topic(ulog, "vehicle_status")
    if vs is not None:
        out["status"] = {"t": ts(vs), "nav_state": vs.data["nav_state"],
                         "armed": (vs.data["arming_state"] == 2), "failsafe": vs.data["failsafe"]}

    fd = _topic(ulog, "failure_detector_status")
    if fd is not None:
        out["fd"] = {"t": ts(fd), **{k: v for k, v in fd.data.items()
                                     if k.startswith("fd_") or k == "imbalanced_prop_metric"}}

    # Warnings and errors the autopilot itself logged: the closest thing a
    # public log has to a human label.
    messages = [
        {"t": round((m.timestamp - t0) / 1e6, 2), "level": m.log_level_str(), "text": m.message.strip()}
        for m in ulog.logged_messages
        if m.log_level_str() in ("WARNING", "ERROR", "CRITICAL", "ALERT", "EMERGENCY")
    ]

    info = ulog.msg_info_dict
    imu_t = out["imu"]["t"]
    meta = {
        "id": log_id or Path(path).stem,
        "hardware": info.get("ver_hw", "unknown"),
        "firmware": info.get("ver_sw_release_str") or _fw(info.get("ver_sw_release")),
        "imu_hz": float(len(imu_t) / max(1e-6, imu_t[-1] - imu_t[0])),
        "log_duration_s": float(imu_t[-1]),
    }

    airborne = out["land"]["landed"] < 0.5
    if not airborne.any():
        raise ExtractError("never airborne")
    meta["airborne_s"] = _interval_total(out["land"]["t"], airborne, float(imu_t[-1]))
    if meta["airborne_s"] < 60:
        raise ExtractError(f"only {meta['airborne_s']:.0f}s airborne")
    if meta["imu_hz"] < 90:
        raise ExtractError(f"IMU logged at {meta['imu_hz']:.0f} Hz (<90)")

    for d in out.values():
        for k in list(d):
            d[k] = np.asarray(d[k], dtype=np.float64 if k == "t" else np.float32)
    return {"topics": out, "meta": meta, "messages": messages}


def _fw(v) -> str:
    if not v:
        return "unknown"
    return f"v{(v >> 24) & 0xFF}.{(v >> 16) & 0xFF}.{(v >> 8) & 0xFF}"


def _interval_total(t: np.ndarray, mask: np.ndarray, t_end: float) -> float:
    nxt = np.append(t[1:], t_end)
    return float(np.sum(np.clip(nxt - t, 0, None)[mask]))


def airborne_intervals(flight: dict) -> list[tuple[float, float]]:
    """[(start, end)] seconds during which the vehicle was in the air."""
    land = flight["topics"]["land"]
    t, landed = land["t"], land["landed"] > 0.5
    t_end = float(flight["topics"]["imu"]["t"][-1])
    spans, start = [], None
    for ti, l in zip(t, landed):
        if not l and start is None:
            start = float(ti)
        elif l and start is not None:
            spans.append((start, float(ti)))
            start = None
    if start is not None:
        spans.append((start, t_end))
    return spans


def save(flight: dict, path: str | Path) -> None:
    arrays = {f"{topic}.{k}": v for topic, d in flight["topics"].items() for k, v in d.items()}
    blob = json.dumps({"meta": flight["meta"], "messages": flight["messages"]}).encode()
    arrays["__meta__"] = np.frombuffer(blob, dtype=np.uint8)
    np.savez_compressed(path, **arrays)


def load(path: str | Path) -> dict:
    with np.load(path) as z:
        extra = json.loads(bytes(z["__meta__"]).decode())
        topics: dict[str, dict[str, np.ndarray]] = {}
        for key in z.files:
            if key != "__meta__":
                topic, field = key.split(".", 1)
                topics.setdefault(topic, {})[field] = z[key]
    return {"topics": topics, "meta": extra["meta"], "messages": extra["messages"]}


def load_all(data_dir: str | Path | None = None) -> list[dict]:
    """Every extracted flight in <data_dir>/flights, sorted by id."""
    import os
    root = Path(data_dir or os.environ.get("FLIGHT_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
    return [load(p) for p in sorted((root / "flights").glob("*.npz"))]


def nav_state_name(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "Unknown"
    return NAV_STATES.get(int(v), f"Mode {int(v)}")
