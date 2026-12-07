"""
Query engine over the fleet. server.py exposes it over HTTP; the web app's
agent tools and the dashboard both call it.

On first start it extracts windows for every flight, fits the NMF signature
model and the event detector on the whole fleet, and caches the result in
data/engine_cache.pkl (rebuilt automatically when the flight set changes).
"""

from __future__ import annotations

import json
import os
import pickle
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from detect import ChannelZDetector
from features import CHANNEL_NAMES, SUBSYSTEM, SUBSYSTEMS, UNITS, WIN, flight_windows
from signatures import SignatureModel
from ulog_extract import airborne_intervals, load, nav_state_name

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FLIGHT_DATA_DIR", ROOT.parent / "data"))
CACHE_VERSION = 5
SIG_LETTERS = "ABCDEFGHIJKL"


def _r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _downsample(t: np.ndarray, cols: dict[str, np.ndarray], n: int):
    """Min/max-preserving downsample to about n points, so spikes stay visible."""
    if len(t) <= n:
        return t, cols
    edges = np.linspace(0, len(t), n // 2 + 1).astype(int)
    idx = []
    ref = next(iter(cols.values()))
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = np.nan_to_num(ref[a:b], nan=0.0)
        i, j = a + int(np.argmin(seg)), a + int(np.argmax(seg))
        idx += sorted({i, j})
    idx = np.array(idx)
    return t[idx], {k: v[idx] for k, v in cols.items()}


class FleetEngine:
    def __init__(self, data_dir: Path = DATA):
        t0 = time.time()
        self.data_dir = Path(data_dir)
        paths = sorted((self.data_dir / "flights").glob("*.npz"))
        if not paths:
            raise RuntimeError(f"No flights in {self.data_dir / 'flights'}. Run: python fleet.py fetch")
        self.flights = {}
        for p in paths:
            f = load(p)
            self.flights[f["meta"]["id"]] = f
        self._fit([p.name for p in paths])
        self._index()
        print(f"engine ready: {len(self.flights)} flights, {len(self.events)} events ({time.time() - t0:.1f}s)")

    # ------------------------------------------------------------ build
    def _fit(self, names: list[str]) -> None:
        cache = self.data_dir / "engine_cache.pkl"
        if cache.exists():
            c = pickle.loads(cache.read_bytes())
            if c.get("version") == CACHE_VERSION and c["names"] == names:
                self.windows, self.model, self.detector = c["windows"], c["model"], c["detector"]
                return
        self.windows = {fid: flight_windows(f) for fid, f in self.flights.items()}
        Xs = [w.X for w in self.windows.values() if len(w.t) >= 20]
        self.model = SignatureModel.fit(np.vstack(Xs), seed=0, flights=Xs)
        self.detector = ChannelZDetector().fit(Xs)
        try:
            cache.write_bytes(pickle.dumps({"version": CACHE_VERSION, "names": names, "windows": self.windows,
                                            "model": self.model, "detector": self.detector}))
        except OSError as e:  # read-only filesystem (e.g. a serverless deployment)
            print(f"could not write {cache}: {e}")

    def _index(self) -> None:
        K = len(self.model.W)
        self.sig_names = [f"S{SIG_LETTERS[k]}" for k in range(K)]
        self.scored, self.exposures, self.events = {}, {}, []
        flight_medians = []
        for fid, w in self.windows.items():
            if len(w.t) == 0:
                continue
            sc = self.detector.score(w.X)
            self.scored[fid] = sc
            comps = self.model.components(w.X)
            self.exposures[fid] = comps[:, :K]
            flight_medians.append(np.median(comps[:, :K], axis=0))
            for n, e in enumerate(self.detector.events(w.t, sc), start=1):
                e["id"] = f"{fid[:8]}-{n}"
                e["flight"] = fid
                e["mode"] = self._mode_at(fid, e["t_peak"])
                self.events.append(e)
        self.fleet_exposure = np.array(flight_medians)
        # Fleet-wide per-signature reference for "how unusual is this flight".
        all_exp = np.vstack(list(self.exposures.values()))
        self.exp_p50 = np.median(all_exp, axis=0)
        self.exp_p95 = np.percentile(all_exp, 95, axis=0)
        self.fleet_channel_median = np.median(np.vstack([w.X for w in self.windows.values() if len(w.t)]), axis=0)
        bench = ROOT / "results" / "benchmark.json"
        self.benchmark = json.loads(bench.read_text()) if bench.exists() else None

    # ---------------------------------------------------------- helpers
    def resolve(self, q: str) -> str:
        q = q.strip().lower()
        hits = [fid for fid in self.flights if fid.startswith(q)]
        if not hits:
            raise ValueError(f"No flight id starts with '{q}'")
        return hits[0]

    def _mode_at(self, fid: str, t: float) -> str:
        st = self.flights[fid]["topics"].get("status")
        if st is None or not len(st["t"]):
            return "Unknown"
        k = max(0, int(np.searchsorted(st["t"], t)) - 1)
        return nav_state_name(float(st["nav_state"][k]))

    def _modes(self, fid: str) -> list[str]:
        st = self.flights[fid]["topics"].get("status")
        if st is None:
            return []
        spans = airborne_intervals(self.flights[fid])
        seen: list[str] = []
        for t, v in zip(st["t"], st["nav_state"]):
            if any(a <= t <= b for a, b in spans) or not seen:
                name = nav_state_name(float(v))
                if name not in seen:
                    seen.append(name)
        return seen

    def _public_event(self, e: dict) -> dict:
        return {k: v for k, v in e.items() if k not in ("profile", "windows")}

    def _in_flight_messages(self, fid: str) -> list[dict]:
        spans = airborne_intervals(self.flights[fid])
        return [m for m in self.flights[fid]["messages"] if any(a - 5 <= m["t"] <= b + 5 for a, b in spans)]

    def _flight_summary(self, fid: str) -> dict:
        f = self.flights[fid]
        m = f["meta"]
        evs = [e for e in self.events if e["flight"] == fid]
        exp = self.exposures.get(fid)
        comp = (np.median(exp, axis=0) / (self.exp_p50 + 1e-9)) if exp is not None and len(exp) else None
        sc = self.scored.get(fid)
        return {
            "id": fid, "short_id": fid[:8], "hardware": m["hardware"], "firmware": m["firmware"],
            "airframe": m.get("airframe", ""), "airborne_s": round(m["airborne_s"]), "modes": self._modes(fid),
            "n_events": len(evs),
            "peak_score": _r(max((e["peak_score"] for e in evs), default=float(sc["score"].max()) if sc else 0), 2),
            "event_subsystems": dict(Counter(e["subsystem"] for e in evs)),
            "n_px4_warnings": len(self._in_flight_messages(fid)),
            # Median exposure of each signature relative to the fleet median (1.0 = typical).
            "signature_vs_fleet": {self.sig_names[k]: _r(v, 2) for k, v in enumerate(comp)} if comp is not None else {},
        }

    # ------------------------------------------------------------ queries
    def fleet_summary(self) -> dict:
        hours = sum(f["meta"]["airborne_s"] for f in self.flights.values()) / 3600
        return {
            "n_flights": len(self.flights),
            "airborne_hours": round(hours, 2),
            "n_windows": int(sum(len(w.t) for w in self.windows.values())),
            "hardware": dict(Counter(f["meta"]["hardware"] for f in self.flights.values()).most_common()),
            "firmware": dict(Counter(f["meta"]["firmware"].split("-")[0] for f in self.flights.values()).most_common()),
            "n_events": len(self.events),
            "events_by_subsystem": dict(Counter(e["subsystem"] for e in self.events).most_common()),
            "flights_with_events": len({e["flight"] for e in self.events}),
            "signatures": [{"id": self.sig_names[k], "name": self.model.names[k]} for k in range(len(self.model.W))],
            "detector": {"threshold": _r(self.detector.threshold, 2), "target_alarm_rate": self.detector.target_rate},
            "benchmark_summary": self.benchmark["summary"] if self.benchmark else None,
        }

    def list_flights(self, hardware: str | None = None, subsystem: str | None = None,
                     sort_by: str = "peak_score", descending: bool = True, limit: int = 20) -> dict:
        rows = [self._flight_summary(fid) for fid in self.flights]
        if hardware:
            rows = [r for r in rows if hardware.lower() in r["hardware"].lower()]
        if subsystem:
            rows = [r for r in rows if subsystem in r["event_subsystems"]]
        if sort_by in self.sig_names:
            key = lambda r: r["signature_vs_fleet"].get(sort_by) or 0
        elif sort_by in ("peak_score", "n_events", "airborne_s", "n_px4_warnings"):
            key = lambda r: r[sort_by] or 0
        else:
            raise ValueError(f"sort_by must be one of peak_score, n_events, airborne_s, n_px4_warnings, {', '.join(self.sig_names)}")
        rows.sort(key=key, reverse=descending)
        return {"total_matching": len(rows), "sorted_by": sort_by, "flights": rows[:limit]}

    def flight(self, q: str) -> dict:
        fid = self.resolve(q)
        f, w = self.flights[fid], self.windows[fid]
        sc = self.scored.get(fid)
        pos = f["topics"]["pos"]
        tt, cols = _downsample(pos["t"], {"x": pos["x"], "y": pos["y"], "alt": -pos["z"]}, 600)
        st = f["topics"].get("status")
        modes = []
        if st is not None:
            last = None
            for t, v in zip(st["t"], st["nav_state"]):
                name = nav_state_name(float(v))
                if name != last:
                    modes.append({"t": _r(t, 1), "mode": name})
                    last = name
        exp = self.exposures.get(fid)
        return {
            **self._flight_summary(fid),
            "airborne": [[_r(a, 1), _r(b, 1)] for a, b in airborne_intervals(f)],
            "duration_s": round(f["meta"]["log_duration_s"]),
            "events": [self._public_event(e) for e in self.events if e["flight"] == fid],
            "px4_messages": self._in_flight_messages(fid)[:60],
            "mode_changes": modes,
            "trajectory": {"t": [_r(v, 1) for v in tt], **{k: [_r(x, 2) for x in v] for k, v in cols.items()}},
            "timeline": {
                "t": [_r(v + WIN / 2, 1) for v in w.t],
                "score": [_r(v, 2) for v in sc["score"]] if sc else [],
                "exposures": {self.sig_names[k]: [_r(v, 3) for v in exp[:, k]] for k in range(exp.shape[1])} if exp is not None else {},
            },
            "threshold": _r(self.detector.threshold, 2),
        }

    def signals(self, q: str, groups: list[str], t0: float | None = None, t1: float | None = None,
                max_points: int = 500) -> dict:
        fid = self.resolve(q)
        T = self.flights[fid]["topics"]
        out = {}
        for g in groups:
            series = _signal_group(T, g)
            if series is None:
                out[g] = {"error": f"unknown or unavailable group '{g}'"}
                continue
            t, cols = series
            if t0 is not None or t1 is not None:
                m = (t >= (t0 if t0 is not None else -np.inf)) & (t <= (t1 if t1 is not None else np.inf))
                t, cols = t[m], {k: v[m] for k, v in cols.items()}
            t, cols = _downsample(t, cols, max_points)
            out[g] = {"t": [_r(v, 2) for v in t], "series": {k: [_r(x, 4) for x in v] for k, v in cols.items()},
                      "unit": SIGNAL_UNITS.get(g, "")}
        return {"flight": fid, "groups": out}

    def search_events(self, subsystem: str | None = None, min_score: float | None = None,
                      hardware: str | None = None, limit: int = 20) -> dict:
        ev = self.events
        if subsystem:
            ev = [e for e in ev if e["subsystem"] == subsystem or subsystem in e["subsystems"]]
        if min_score is not None:
            ev = [e for e in ev if e["peak_score"] >= min_score]
        if hardware:
            ev = [e for e in ev if hardware.lower() in self.flights[e["flight"]]["meta"]["hardware"].lower()]
        ev = sorted(ev, key=lambda e: -e["peak_score"])
        return {"total_matching": len(ev), "events": [
            {**self._public_event(e), "hardware": self.flights[e["flight"]]["meta"]["hardware"]} for e in ev[:limit]]}

    def _event(self, event_id: str) -> dict:
        for e in self.events:
            if e["id"] == event_id or e["id"] == event_id.lower():
                return e
        raise ValueError(f"No event '{event_id}'. Event ids look like '1adad63c-2' (flight prefix - number).")

    def explain(self, event_id: str) -> dict:
        e = self._event(event_id)
        fid = e["flight"]
        w = self.windows[fid]
        a, b = e["windows"]
        X = w.X
        med = np.median(X, axis=0)
        fleet_med = self.fleet_channel_median
        channels = []
        for c in e["top_channels"]:
            j = CHANNEL_NAMES.index(c["channel"])
            channels.append({"channel": c["channel"], "subsystem": SUBSYSTEM[c["channel"]], "unit": UNITS[c["channel"]],
                             "z": _r(c["z"], 2), "during_event": _r(X[a:b + 1, j].mean(), 4),
                             "flight_typical": _r(med[j], 4), "fleet_typical": _r(fleet_med[j], 4)})
        exp = self.exposures[fid]
        exp_med = np.median(exp, axis=0)
        sig_change = []
        for k in range(exp.shape[1]):
            during = float(exp[a:b + 1, k].mean())
            sig_change.append({"signature": self.sig_names[k], "name": self.model.names[k],
                               "during_event": _r(during), "flight_typical": _r(exp_med[k]),
                               "ratio": _r(during / (exp_med[k] + 1e-6), 2)})
        sig_change.sort(key=lambda s: -(s["ratio"] or 0))
        msgs = [m for m in self.flights[fid]["messages"] if e["t0"] - 10 <= m["t"] <= e["t1"] + 10]
        return {"event": self._public_event(e), "hardware": self.flights[fid]["meta"]["hardware"],
                "channels": channels, "signature_change": sig_change[:4], "px4_messages_nearby": msgs[:15]}

    def similar(self, event_id: str, limit: int = 8, other_flights_only: bool = True) -> dict:
        """Events elsewhere in the fleet whose channel-z profile points the same way (cosine)."""
        e = self._event(event_id)
        p = e["profile"] / (np.linalg.norm(e["profile"]) + 1e-9)
        hits = []
        for o in self.events:
            if o is e or (other_flights_only and o["flight"] == e["flight"]):
                continue
            q = o["profile"] / (np.linalg.norm(o["profile"]) + 1e-9)
            hits.append((float(p @ q), o))
        hits.sort(key=lambda h: -h[0])
        return {"query": self._public_event(e), "matches": [
            {**self._public_event(o), "similarity": _r(s, 3), "hardware": self.flights[o["flight"]]["meta"]["hardware"]}
            for s, o in hits[:limit]]}

    def signatures(self) -> dict:
        K = len(self.model.W)
        out = []
        for k in range(K):
            p = self.model.profile(k)
            fl = self.fleet_exposure[:, k]
            top_flights = np.argsort(-fl)[:3]
            ids = [fid for fid in self.exposures]
            out.append({"id": self.sig_names[k], **p,
                        "fleet_median_exposure": _r(self.exp_p50[k]),
                        "highest_flights": [ids[i][:8] for i in top_flights]})
        return {"k": K, "k_selection": self.model.k_table, "signatures": out,
                "subsystems": SUBSYSTEMS, "channels": [{"name": c, "subsystem": SUBSYSTEM[c], "unit": UNITS[c]} for c in CHANNEL_NAMES]}


SIGNAL_UNITS = {"vibration": "m/s² rms", "attitude": "deg", "rates": "deg/s", "position": "m", "motors": "0-1",
                "battery": "V / A", "gnss": "m / count", "ekf": "test ratio", "altitude": "m"}
SIGNAL_GROUPS = list(SIGNAL_UNITS)


def _signal_group(T: dict, g: str):
    if g == "vibration":
        imu = T["imu"]
        n = max(1, int(round(len(imu["t"]) / max(1e-6, imu["t"][-1] - imu["t"][0]) / 10)))  # 0.1 s blocks
        m = len(imu["t"]) // n * n
        def hp_rms(v):
            v = v[:m].reshape(-1, n)
            return np.sqrt(((v - v.mean(1, keepdims=True)) ** 2).mean(1))
        return imu["t"][:m:n], {"accel_x": hp_rms(imu["ax"]), "accel_y": hp_rms(imu["ay"]), "accel_z": hp_rms(imu["az"])}
    if g == "attitude":
        a, s = T["att"], T["att_sp"]
        sp = lambda v: np.degrees(np.interp(a["t"], s["t"], np.nan_to_num(v)))
        return a["t"], {"roll": np.degrees(a["roll"]), "roll_sp": sp(s["roll"]),
                        "pitch": np.degrees(a["pitch"]), "pitch_sp": sp(s["pitch"])}
    if g == "rates":
        imu = T["imu"]
        return imu["t"], {"roll_rate": np.degrees(imu["gx"]), "pitch_rate": np.degrees(imu["gy"]), "yaw_rate": np.degrees(imu["gz"])}
    if g == "position":
        p = T["pos"]
        return p["t"], {"x": p["x"], "y": p["y"]}
    if g == "altitude":
        p = T["pos"]
        cols = {"alt": -p["z"]}
        if "pos_sp" in T:
            cols["alt_sp"] = -np.interp(p["t"], T["pos_sp"]["t"], np.nan_to_num(T["pos_sp"]["z"], nan=np.nan))
        return p["t"], cols
    if g == "motors":
        m = T["motors"]
        return m["t"], {f"m{i}": m[f"m{i}"] for i in range(4)}
    if g == "battery":
        b = T["batt"]
        return b["t"], {"voltage": b["voltage"], "current": b["current"]}
    if g == "gnss" and "gps" in T:
        gp = T["gps"]
        return gp["t"], {"eph": gp["eph"], "satellites": gp["sats"]}
    if g == "ekf" and "est" in T:
        e = T["est"]
        return e["t"], {k: e[k] for k in ("vel", "pos", "hgt", "hdg")}
    return None


@lru_cache(maxsize=1)
def get_engine() -> FleetEngine:
    return FleetEngine()
