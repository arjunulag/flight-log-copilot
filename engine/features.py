"""
Telemetry -> windowed, non-negative feature channels.

A flight is cut into 2 s windows (1 s hop) while airborne. Each window becomes
a vector of 46 non-negative channels in 7 subsystems. Non-negativity matters:
the signature model (signatures.py) is NMF, which explains each window as an
additive mix of non-negative patterns, the same way a tumour's mutation
catalogue is explained as a mix of mutational signatures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ulog_extract import airborne_intervals

WIN = 2.0   # window length, s
HOP = 1.0   # hop, s
SAT_OK = 10  # fewer satellites than this degrades a GNSS fix; above it, counts barely matter
EDGE = 3.0  # skip this long after takeoff / before landing (ground-contact transients)

# Vibration bands (Hz). Upper edge 45 Hz keeps every band below Nyquist for
# logs that record the IMU at >= 90 Hz (checked at extraction).
BANDS = [(2, 5), (5, 10), (10, 20), (20, 35), (35, 45)]


def _band_name(lo, hi):
    return f"{lo}-{hi}Hz"


CHANNELS: list[tuple[str, str, str]] = []  # (name, subsystem, unit)
for axis, label in (("acc_xy", "accel horizontal"), ("acc_z", "accel vertical"),
                    ("gyr_xy", "gyro roll/pitch"), ("gyr_z", "gyro yaw")):
    for lo, hi in BANDS:
        unit = "m/s² rms" if axis.startswith("acc") else "rad/s rms"
        CHANNELS.append((f"vib.{axis}.{_band_name(lo, hi)}", "vibration", unit))
CHANNELS += [
    ("att.err_rp", "attitude", "deg"),
    ("att.err_yaw", "attitude", "deg"),
    ("att.rate_err_rp", "attitude", "deg/s"),
    ("att.rate_err_yaw", "attitude", "deg/s"),
    ("nav.pos_err_h", "position", "m"),
    ("nav.pos_err_v", "position", "m"),
    ("nav.vel_err_h", "position", "m/s"),
    ("mot.speed_h", "motion", "m/s"),
    ("mot.speed_v", "motion", "m/s"),
    ("mot.tilt", "motion", "deg"),
    ("mot.yaw_rate", "motion", "deg/s"),
    ("prop.thrust", "propulsion", "0-1"),
    ("prop.imbalance", "propulsion", "0-1"),
    ("prop.activity", "propulsion", "0-1"),
    ("prop.saturation", "propulsion", "fraction"),
    ("pwr.current_rel", "power", "× flight median"),
    ("pwr.sag", "power", "% of V"),
    ("pwr.sag_peak", "power", "% of V"),
    ("gnss.eph", "navigation", "m"),
    ("gnss.epv", "navigation", "m"),
    ("gnss.sat_deficit", "navigation", "satellites short of 10 (10 = none)"),
    ("gnss.dropout", "navigation", "s without GNSS data"),
    ("ekf.vel_ratio", "navigation", "test ratio"),
    ("ekf.pos_ratio", "navigation", "test ratio"),
    ("ekf.hgt_ratio", "navigation", "test ratio"),
    ("ekf.hdg_ratio", "navigation", "test ratio"),
]
CHANNEL_NAMES = [c[0] for c in CHANNELS]
SUBSYSTEM = {c[0]: c[1] for c in CHANNELS}
UNITS = {c[0]: c[2] for c in CHANNELS}
SUBSYSTEMS = ["vibration", "attitude", "position", "motion", "propulsion", "power", "navigation"]


@dataclass
class Windows:
    flight_id: str
    t: np.ndarray          # window start times, s
    X: np.ndarray          # (n_windows, n_channels), non-negative
    mode: np.ndarray       # nav_state at window centre (float, NaN if unknown)


def _sel(t, a, b):
    i, j = np.searchsorted(t, [a, b])
    return slice(i, j)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _finite_interp(t_new, t, v, max_age: float = 1.0):
    """Interpolate a setpoint onto t_new, but only where it is defined and
    fresh: no value across NaN gaps, and none more than `max_age` s after the
    last published sample (a controller that stopped publishing is not
    tracking that setpoint any more)."""
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full_like(t_new, np.nan, dtype=np.float64)
    out = np.interp(t_new, t[ok], v[ok])
    gap = np.interp(t_new, t, ok.astype(float)) < 0.5
    tk = t[ok]
    prev = np.clip(np.searchsorted(tk, t_new, side="right") - 1, 0, len(tk) - 1)
    stale = (t_new - tk[prev] > max_age) | (t_new < tk[0])
    out[gap | stale] = np.nan
    return out


def _max_gap(t: np.ndarray, a: float, b: float, nominal: float = 1.0) -> float:
    """Longest stretch without a sample that overlaps [a, b], beyond `nominal` s."""
    if len(t) < 2:
        return 0.0
    lo = max(0, int(np.searchsorted(t, a)) - 1)
    hi = min(len(t) - 1, int(np.searchsorted(t, b)))
    if hi <= lo:
        return 0.0
    return max(0.0, float(np.diff(t[lo:hi + 1]).max()) - nominal)


def _band_rms(sig: np.ndarray, fs: float) -> np.ndarray:
    """RMS amplitude of `sig` in each vibration band (Hann-windowed periodogram)."""
    n = len(sig)
    if n < 32:
        return np.zeros(len(BANDS))
    x = (sig - sig.mean()) * np.hanning(n)
    spec = np.abs(np.fft.rfft(x)) ** 2
    spec *= 2.0 / (np.sum(np.hanning(n) ** 2) * n)   # so the sum ~ variance
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return np.sqrt([spec[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS])


def _battery_model(batt: dict, spans: list[tuple[float, float]]):
    """Per-flight fit V ≈ a + b·t + c·I over airborne samples; returns predicted V."""
    t, v, i = batt["t"], batt["voltage"].astype(float), batt["current"].astype(float)
    air = np.zeros(len(t), bool)
    for a, b in spans:
        air |= (t >= a) & (t <= b)
    ok = air & np.isfinite(v) & np.isfinite(i) & (v > 1)
    if ok.sum() < 10:
        return t, v, np.full_like(v, np.nan)
    A = np.column_stack([np.ones(ok.sum()), t[ok] - t[ok][0], i[ok]])
    w = np.ones(ok.sum())
    for _ in range(3):  # iteratively down-weight outliers (sags we want to find)
        coef, *_ = np.linalg.lstsq(A * w[:, None], v[ok] * w, rcond=None)
        r = v[ok] - A @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3
        w = 1.0 / np.maximum(1.0, np.abs(r) / (2.5 * s))
    vhat = coef[0] + coef[1] * (t - t[ok][0]) + coef[2] * i
    return t, v, vhat


def flight_windows(flight: dict) -> Windows:
    T = flight["topics"]
    fid = flight["meta"]["id"]
    spans = airborne_intervals(flight)

    starts = []
    for a, b in spans:
        a, b = a + EDGE, b - EDGE
        s = a
        while s + WIN <= b:
            starts.append(s)
            s += HOP
    starts = np.asarray(starts)
    X = np.zeros((len(starts), len(CHANNELS)), np.float64)
    if len(starts) == 0:
        return Windows(fid, starts, X, np.zeros(0))

    imu = T["imu"]
    fs = flight["meta"]["imu_hz"]
    gyro_s = {k: np.convolve(imu[k], np.ones(5) / 5, mode="same") for k in ("gx", "gy", "gz")}

    att, asp = T["att"], T["att_sp"]
    sp_r = _finite_interp(att["t"], asp["t"], asp["roll"])
    sp_p = _finite_interp(att["t"], asp["t"], asp["pitch"])
    sp_y = _finite_interp(att["t"], asp["t"], np.unwrap(np.nan_to_num(asp["yaw"])))
    err_rp = np.degrees(np.hypot(att["roll"] - sp_r, att["pitch"] - sp_p))
    err_y = np.degrees(np.abs(_wrap(np.unwrap(att["yaw"]) - sp_y)))
    tilt = np.degrees(np.arccos(np.clip(np.cos(att["roll"]) * np.cos(att["pitch"]), -1, 1)))

    rsp = T.get("rates_sp")
    if rsp is not None:
        rp_err = np.degrees(np.hypot(gyro_s["gx"] - np.interp(imu["t"], rsp["t"], rsp["p"]),
                                     gyro_s["gy"] - np.interp(imu["t"], rsp["t"], rsp["q"])))
        ry_err = np.degrees(np.abs(gyro_s["gz"] - np.interp(imu["t"], rsp["t"], rsp["r"])))
    else:
        rp_err = ry_err = np.zeros(len(imu["t"]))

    pos, psp = T["pos"], T.get("pos_sp")
    if psp is not None:
        ex = pos["x"] - _finite_interp(pos["t"], psp["t"], psp["x"])
        ey = pos["y"] - _finite_interp(pos["t"], psp["t"], psp["y"])
        ez = pos["z"] - _finite_interp(pos["t"], psp["t"], psp["z"])
        evx = pos["vx"] - _finite_interp(pos["t"], psp["t"], psp["vx"])
        evy = pos["vy"] - _finite_interp(pos["t"], psp["t"], psp["vy"])
        pe_h, pe_v, ve_h = np.hypot(ex, ey), np.abs(ez), np.hypot(evx, evy)
    else:
        pe_h = pe_v = ve_h = np.full(len(pos["t"]), np.nan)
    sp_h, sp_v = np.hypot(pos["vx"], pos["vy"]), np.abs(pos["vz"])

    mot = T["motors"]
    M = np.column_stack([mot[f"m{i}"] for i in range(4)])
    m_mean = M.mean(1)
    m_dev = M - m_mean[:, None]
    m_act = np.abs(np.diff(M, axis=0, prepend=M[:1])).mean(1)
    m_sat = ((M > 0.98) | (M < 0.02)).any(1).astype(float)

    bt, bv, bvhat = _battery_model(T["batt"], spans)
    bi = T["batt"]["current"].astype(float)
    air_i = np.concatenate([bi[_sel(bt, a, b)] for a, b in spans]) if spans else bi
    i_med = np.nanmedian(air_i[air_i > 0.5]) if np.any(air_i > 0.5) else np.nan
    v_med = np.nanmedian(bv[bv > 1]) if np.any(bv > 1) else np.nan
    sag = 100 * (bvhat - bv) / v_med

    gps, est = T.get("gps"), T.get("est")
    status = T.get("status")
    modes = np.full(len(starts), np.nan)

    def mean_in(t, v, a, b, fn=np.nanmean):
        s = _sel(t, a, b)
        x = v[s]
        x = x[np.isfinite(x)]
        return float(fn(x)) if len(x) else 0.0

    for w, a in enumerate(starts):
        b = a + WIN
        s = _sel(imu["t"], a, b)
        f = []
        if s.stop - s.start >= 32:
            ax_, ay_, az_ = (_band_rms(imu[k][s], fs) for k in ("ax", "ay", "az"))
            gx_, gy_, gz_ = (_band_rms(imu[k][s], fs) for k in ("gx", "gy", "gz"))
            f += list(np.hypot(ax_, ay_)) + list(az_) + list(np.hypot(gx_, gy_)) + list(gz_)
        else:
            f += [0.0] * (4 * len(BANDS))
        f += [mean_in(att["t"], err_rp, a, b), mean_in(att["t"], err_y, a, b),
              mean_in(imu["t"], rp_err, a, b), mean_in(imu["t"], ry_err, a, b)]
        f += [mean_in(pos["t"], pe_h, a, b), mean_in(pos["t"], pe_v, a, b), mean_in(pos["t"], ve_h, a, b)]
        f += [mean_in(pos["t"], sp_h, a, b), mean_in(pos["t"], sp_v, a, b),
              mean_in(att["t"], tilt, a, b), mean_in(imu["t"], np.degrees(np.abs(gyro_s["gz"])), a, b)]
        sm = _sel(mot["t"], a, b)
        if sm.stop > sm.start:
            f += [float(m_mean[sm].mean()), float(np.abs(m_dev[sm].mean(0)).max()),
                  float(m_act[sm].mean()), float(m_sat[sm].mean())]
        else:
            f += [0.0] * 4
        cur = mean_in(bt, bi, a, b)
        f += [cur / i_med if np.isfinite(i_med) and i_med > 0 else 0.0,
              max(0.0, mean_in(bt, sag, a, b)), max(0.0, mean_in(bt, sag, a, b, np.nanmax))]
        if gps is not None:
            # A window with no GNSS samples is a dropout, not "0 satellites":
            # accuracy and satellite count come only from samples that exist,
            # and the gap itself is its own channel.
            sg = _sel(gps["t"], a - 1, b)
            sats = gps["sats"][sg]
            f += [mean_in(gps["t"], gps["eph"], a - 1, b), mean_in(gps["t"], gps["epv"], a - 1, b),
                  max(0.0, SAT_OK - float(np.nanmin(sats))) if len(sats) else 0.0,
                  _max_gap(gps["t"], a, b)]
        else:
            f += [0.0] * 4
        if est is not None:
            f += [mean_in(est["t"], est[k], a - 1, b, np.nanmax) for k in ("vel", "pos", "hgt", "hdg")]
        else:
            f += [0.0] * 4
        X[w] = f
        if status is not None and len(status["t"]):
            k = max(0, np.searchsorted(status["t"], a + WIN / 2) - 1)
            modes[w] = status["nav_state"][k]

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    # GNSS accuracies are capped: a receiver with no fix reports eph of 1000s of m.
    for name, cap in (("gnss.eph", 50.0), ("gnss.epv", 50.0), ("nav.pos_err_h", 100.0),
                      ("nav.pos_err_v", 50.0), ("nav.vel_err_h", 30.0), ("gnss.dropout", 60.0)):
        j = CHANNEL_NAMES.index(name)
        X[:, j] = np.clip(X[:, j], 0, cap)
    return Windows(fid, starts, np.clip(X, 0, None), modes)
