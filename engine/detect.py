"""
Event detector: calibrated, persistent, per-channel within-flight z-scores.

This is the detector the app uses for alarms, because it won the benchmark
(results/benchmark.json): best mean AUC and best diagnosis accuracy of the
four methods tried, including the NMF signature detector. Signatures are used
to *explain* events and compare flights instead (engine.py).

Per window and channel:
  1. log1p of the channel divided by its fleet 95th percentile;
  2. robust z against the same flight's median / MAD, with a fleet-level floor
     on the MAD so steady flights do not turn noise into huge z;
  3. a 5-window rolling median (a fault lasts; a mode-switch spike does not);
  4. divided by the channel's own 99.5th percentile over normal fleet flight,
     so every channel alarms equally often.
Window score = max over channels. Threshold = exceeded by 1% of fleet windows.
"""

from __future__ import annotations

import numpy as np

from features import CHANNEL_NAMES, HOP, SUBSYSTEM, WIN
from signatures import MIN_SPREAD, fleet_scale, persist, robust_center_scale, transform


class Standardiser:
    """Per-flight robust z of transformed channels, with fleet-level spread floors."""

    def __init__(self, log: bool = True):
        self.log = log

    def fit(self, X_list: list[np.ndarray]) -> "Standardiser":
        self.scale = fleet_scale(np.vstack(X_list), self.log)[0]
        Xs = [transform(X, self.scale, self.log) for X in X_list if len(X) >= 20]
        mads = np.array([robust_center_scale(X, 0.0)[1] for X in Xs])
        p95 = np.percentile(np.vstack(Xs), 95, axis=0)
        self.floor = np.maximum.reduce([np.median(mads, axis=0), 0.05 * p95, np.full(len(p95), MIN_SPREAD)])
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Xs = transform(X, self.scale, self.log)
        med, sc = robust_center_scale(Xs, self.floor)
        return (Xs - med) / sc


class ChannelZDetector:
    def __init__(self, log: bool = True, target_rate: float = 0.01):
        self.log, self.target_rate = log, target_rate

    def fit(self, X_list: list[np.ndarray]) -> "ChannelZDetector":
        self.std = Standardiser(self.log).fit(X_list)
        self.q = np.ones(len(CHANNEL_NAMES))
        Z = np.vstack([self._raw(X) for X in X_list])
        self.q = np.maximum(np.quantile(Z, 0.995, axis=0), 1.0)
        self.threshold = float(np.quantile((Z / self.q).max(1), 1 - self.target_rate))
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        return persist(np.clip(self.std(X), 0, None))

    def score(self, X: np.ndarray) -> dict:
        Z = self._raw(X) / self.q
        return {"Z": Z, "score": Z.max(1), "top_channel": Z.argmax(1)}

    def events(self, t: np.ndarray, scored: dict, merge_gap: int = 2) -> list[dict]:
        """Contiguous runs of windows above threshold (gaps <= merge_gap windows merged)."""
        s, Z = scored["score"], scored["Z"]
        above = np.where(s > self.threshold)[0]
        runs: list[list[int]] = []
        for i in above:
            # Also split where windows are not consecutive in time (separate airborne spans).
            if runs and i - runs[-1][-1] <= merge_gap + 1 and t[i] - t[runs[-1][-1]] <= (merge_gap + 1) * HOP + 1e-6:
                runs[-1].append(i)
            else:
                runs.append([i])
        out = []
        for r in runs:
            idx = np.arange(r[0], r[-1] + 1)
            peak = idx[np.argmax(s[idx])]
            zmean = Z[idx].mean(0)
            order = np.argsort(-zmean)[:5]
            sub: dict[str, float] = {}
            for j in order:
                if zmean[j] > 0.5:
                    sub[SUBSYSTEM[CHANNEL_NAMES[j]]] = sub.get(SUBSYSTEM[CHANNEL_NAMES[j]], 0.0) + float(zmean[j])
            out.append({
                "t0": float(t[idx[0]]), "t1": float(t[idx[-1]] + WIN), "t_peak": float(t[peak]),
                "peak_score": float(s[peak]),
                "subsystem": SUBSYSTEM[CHANNEL_NAMES[int(np.argmax(zmean))]],
                "subsystems": dict(sorted(sub.items(), key=lambda kv: -kv[1])),
                "top_channels": [{"channel": CHANNEL_NAMES[j], "z": float(zmean[j])} for j in order if zmean[j] > 0.3],
                "profile": zmean,  # used for similarity search; stripped before JSON
                "windows": (int(idx[0]), int(idx[-1])),
            })
        return out
