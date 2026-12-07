"""
Telemetry signatures: NMF over windowed flight-log features.

The idea is borrowed from mutational-signature analysis. There, a tumour's
mutation counts are modelled as a non-negative mix of a few "signatures"
(mutational processes). Here, each 2 s window of a flight is modelled as a
non-negative mix of a few telemetry signatures (operating regimes and fault
processes: hover load, fast forward flight, high-frequency vibration, GNSS
degradation, ...).

    X (windows Ã— channels)  â‰ˆ  H (windows Ã— K)  Â·  W (K Ã— channels)

1. fit():   NMF on the fleet, with K chosen by bootstrap stability.
2. refit(): NNLS of any window onto the fixed W (signature exposures), plus the
            residual the signatures cannot explain.
3. score(): within-flight robust z-scores of exposures and residuals, so an
            event is "this flight suddenly looks different from itself".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment, nnls
from sklearn.decomposition import NMF

from features import CHANNEL_NAMES, SUBSYSTEM, SUBSYSTEMS

CLIP = 20.0  # scaled channel values are clipped here before fitting
# Smallest within-flight spread a component may have. Channels that are almost
# always 0 (satellite deficit, GNSS dropout) would otherwise turn any tiny
# change into an enormous z. In log1p space 0.1 is about a 10% change.
MIN_SPREAD = 0.1


def _nmf(X: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    m = NMF(n_components=k, init="nndsvda", solver="cd", beta_loss="frobenius",
            max_iter=600, tol=1e-5, random_state=seed)
    H = m.fit_transform(X)
    W = m.components_
    # Normalise each signature to unit sum (a distribution over channels), as
    # with mutational signatures; exposures absorb the scale.
    s = W.sum(1, keepdims=True) + 1e-12
    return H * s.T, W / s


def _cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A @ B.T


def choose_k(X: np.ndarray, ks=range(3, 11), n_boot: int = 8, seed: int = 0, min_stability: float = 0.85):
    """Bootstrap stability per K: refit NMF on resampled windows, match each
    run's signatures to the full-data fit (Hungarian on cosine), and record the
    worst-matched signature. Pick the largest K whose mean worst-match cosine
    stays >= min_stability (the same logic as SigProfilerExtractor's stability
    criterion), so every signature in the model is reproducible."""
    rng = np.random.default_rng(seed)
    table = []
    for k in ks:
        _, W_ref = _nmf(X, k, seed)
        worst = []
        for b in range(n_boot):
            idx = rng.integers(0, len(X), len(X))
            _, Wb = _nmf(X[idx], k, seed + b + 1)
            c = _cos(W_ref, Wb)
            r, col = linear_sum_assignment(-c)
            worst.append(c[r, col].min())
        H, W = _nmf(X, k, seed)
        err = np.linalg.norm(X - H @ W) / np.linalg.norm(X)
        table.append({"k": k, "stability": float(np.mean(worst)), "rel_error": float(err)})
    ok = [row for row in table if row["stability"] >= min_stability]
    best = max(ok, key=lambda r: r["k"]) if ok else max(table, key=lambda r: r["stability"])
    return best["k"], table


def fleet_scale(X: np.ndarray, log: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel scale = fleet 95th percentile, so channels with different
    units contribute comparably. With log=True the scaled values are passed
    through log1p: vibration and tracking errors are multiplicative (3× the
    usual level matters whatever the baseline), and the log keeps natural
    heavy-tailed spikes from dominating the fit. Returns (scale, transformed X)."""
    scale = np.percentile(X, 95, axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    return scale, transform(X, scale, log)


def transform(X: np.ndarray, scale: np.ndarray, log: bool = True) -> np.ndarray:
    Xs = np.clip(X / scale, 0, CLIP)
    return np.log1p(Xs) if log else Xs


PERSIST = 5  # windows (~6 s of flight)


def persist(z: np.ndarray, n: int = PERSIST) -> np.ndarray:
    """Rolling median over time. A real fault lasts; a mode-switch or
    waypoint-jump transient (1-2 windows) does not survive this."""
    if len(z) < n:
        return z
    return median_filter(z, size=(n,) + (1,) * (z.ndim - 1), mode="nearest")


def nnls_rows(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    Wt = W.T
    return np.array([nnls(Wt, x, maxiter=200)[0] for x in X]) if len(X) else np.zeros((0, len(W)))


def robust_center_scale(v: np.ndarray, floor: np.ndarray | float):
    med = np.median(v, axis=0)
    mad = 1.4826 * np.median(np.abs(v - med), axis=0)
    return med, np.maximum(mad, floor)


@dataclass
class SignatureModel:
    scale: np.ndarray            # per-channel fleet scale (95th percentile)
    W: np.ndarray                # (K, C) signatures, rows sum to 1
    names: list[str]
    k_table: list[dict] = field(default_factory=list)
    floors: np.ndarray | None = None   # per-component minimum within-flight spread
    comp_q: np.ndarray | None = None   # per-component z calibration (99.5th pct on normal flight)
    threshold: float = 6.0             # event threshold on the window score
    log: bool = True                   # fit on log1p(scaled channels)
    agg: str = "max"                   # window score: "max" or "l2" over component z

    # ---------------------------------------------------------------- fit
    @classmethod
    def fit(cls, X: np.ndarray, k: int | None = None, seed: int = 0,
            flights: list[np.ndarray] | None = None, target_rate: float = 0.01,
            log: bool = True, agg: str = "max") -> "SignatureModel":
        scale, Xs = fleet_scale(X, log)
        k_table = []
        if k is None:
            k, k_table = choose_k(Xs, seed=seed)
        _, W = _nmf(Xs, k, seed)
        order = np.argsort([-_dominant(w)[1] for w in W])  # stable display order
        W = W[order]
        model = cls(scale=scale, W=W, names=[name_signature(w) for w in W], k_table=k_table, log=log, agg=agg)
        model._calibrate(flights or [X], target_rate)
        return model

    def _calibrate(self, flights: list[np.ndarray], target_rate: float) -> None:
        # Floor on within-flight spread: the fleet median of per-flight MADs, so
        # a very steady flight does not turn tiny wobbles into huge z-scores.
        # Two more floors: 5% of the component's fleet-wide 95th percentile,
        # and MIN_SPREAD, for near-constant components whose in-flight MAD is ~0.
        comps = [self.components(X) for X in flights if len(X) >= 20]
        mads = np.array([robust_center_scale(c, 0.0)[1] for c in comps])
        p95 = np.percentile(np.vstack(comps), 95, axis=0)
        self.floors = np.maximum.reduce([np.median(mads, axis=0), 0.05 * p95, np.full(len(p95), MIN_SPREAD)])
        # Per-component calibration: divide each component's z by its own
        # 99.5th percentile over the fleet, so a noisy component (position
        # error at waypoint jumps) and a quiet one (battery sag) alarm equally
        # often. After this, 1.0 = "as unusual as the top 0.5% of normal flight".
        Zs = [self._z(c) for c in comps]
        self.comp_q = np.maximum(np.quantile(np.vstack(Zs), 0.995, axis=0), 1.0)
        scores = np.concatenate([self._agg(z / self.comp_q) for z in Zs])
        # Event threshold = the score exceeded by `target_rate` of real fleet windows.
        self.threshold = float(np.quantile(scores, 1 - target_rate))

    # -------------------------------------------------------------- refit
    def scaled(self, X: np.ndarray) -> np.ndarray:
        return transform(X, self.scale, self.log)

    def refit(self, X: np.ndarray):
        Xs = self.scaled(X)
        H = nnls_rows(Xs, self.W)
        R = Xs - H @ self.W
        return Xs, H, R

    @property
    def component_names(self) -> list[str]:
        return list(self.names) + [f"Unexplained {s}" for s in SUBSYSTEMS]

    def components(self, X: np.ndarray) -> np.ndarray:
        """Per window: K signature exposures, then the positive residual energy
        of each subsystem (what the signature mix does not explain). A
        per-channel residual was also tried: it catches more faults but nearly
        triples the alarm rate on unmodified flights (README, Benchmark)."""
        _, H, R = self.refit(X)
        Rp = np.clip(R, 0, None)
        groups = np.column_stack([
            np.sqrt((Rp[:, [SUBSYSTEM[c] == s for c in CHANNEL_NAMES]] ** 2).sum(1)) for s in SUBSYSTEMS
        ])
        return np.hstack([H, groups])

    def _z(self, comps: np.ndarray) -> np.ndarray:
        med, sc = robust_center_scale(comps, self.floors)
        return persist(np.clip((comps - med) / sc, 0, None))

    def _agg(self, Z: np.ndarray) -> np.ndarray:
        return Z.max(1) if self.agg == "max" else np.sqrt((Z ** 2).sum(1))

    # -------------------------------------------------------------- score
    def score_flight(self, X: np.ndarray) -> dict:
        """Within-flight anomaly scores for one flight's windows."""
        comps = self.components(X)
        Z = self._z(comps) / self.comp_q
        top = Z.argmax(1)
        return {"exposures": comps[:, : len(self.W)], "components": comps, "Z": Z,
                "score": self._agg(Z), "top_component": top}

    def attribution(self, X_row: np.ndarray, comps_row: np.ndarray, z_row: np.ndarray, med_comps: np.ndarray) -> dict:
        """Explain one window: which components fired, and which channels drove them."""
        K = len(self.W)
        order = np.argsort(-z_row)[:3]
        fired = [{"component": self.component_names[i], "z": float(z_row[i]),
                  "kind": "signature" if i < K else "residual"} for i in order if z_row[i] > 0]
        # Channel-level excess over the flight's typical window, through the model.
        excess = (comps_row[:K] - med_comps[:K]).clip(0) @ self.W
        _, _, R = self.refit(X_row[None])
        excess = excess + R[0].clip(0)
        sub = {s: float(excess[[SUBSYSTEM[c] == s for c in CHANNEL_NAMES]].sum()) for s in SUBSYSTEMS}
        top_ch = np.argsort(-excess)[:5]
        i0 = order[0]
        subsystem = _dominant(self.W[i0])[0] if i0 < K else SUBSYSTEMS[i0 - K]
        return {"subsystem": subsystem, "fired": fired, "subsystem_excess": sub,
                "top_channels": [{"channel": CHANNEL_NAMES[j], "excess": float(excess[j])} for j in top_ch if excess[j] > 0]}

    def profile(self, k: int) -> dict:
        w = self.W[k]
        share = {s: float(w[[SUBSYSTEM[c] == s for c in CHANNEL_NAMES]].sum()) for s in SUBSYSTEMS}
        top = np.argsort(-w)[:8]
        return {"index": k, "name": self.names[k], "subsystem_share": share,
                "weights": {c: float(v) for c, v in zip(CHANNEL_NAMES, w)},
                "top_channels": [{"channel": CHANNEL_NAMES[j], "weight": float(w[j])} for j in top]}


def _dominant(w: np.ndarray, top: int = 6) -> tuple[str, float]:
    """Subsystem carrying most of the signature's top-weighted channels.
    (Summing all channels would favour vibration, which has 20 small ones.)"""
    idx = np.argsort(-w)[:top]
    share: dict[str, float] = {}
    for j in idx:
        share[SUBSYSTEM[CHANNEL_NAMES[j]]] = share.get(SUBSYSTEM[CHANNEL_NAMES[j]], 0.0) + float(w[j])
    s = max(share, key=share.get)
    return s, share[s] / float(w[idx].sum() + 1e-12)


_LABEL = {
    "vibration": "Vibration", "attitude": "Attitude tracking", "position": "Position tracking",
    "motion": "Manoeuvring", "propulsion": "Motor load", "power": "Battery load",
    "navigation": "GNSS / estimator",
}


def name_signature(w: np.ndarray) -> str:
    """Readable name from a signature's dominant subsystem and top channel."""
    sub, share = _dominant(w)
    in_sub = np.array([SUBSYSTEM[c] == sub for c in CHANNEL_NAMES])
    top = CHANNEL_NAMES[int(np.argmax(np.where(in_sub, w, -1)))]
    detail = top.split(".", 1)[1].replace("_", " ")
    if sub == "vibration":
        axis, band = top.split(".")[1:]
        detail = f"{'accel' if axis.startswith('acc') else 'gyro'} {axis.split('_')[1]} {band}"
    label = _LABEL[sub]
    return f"{label} ({detail})" if share < 0.85 or sub == "vibration" else label
