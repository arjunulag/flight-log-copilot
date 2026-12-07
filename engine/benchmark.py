"""
Leave-flights-out benchmark of fault detection and diagnosis.

    python benchmark.py            # writes results/benchmark.json

For each of 5 folds (split by flight, so no flight is in both train and test):
  * fit every detector on the training flights' unmodified windows;
  * for each test flight and each fault type, inject one fault (inject.py)
    and score every window;
  * windows mostly inside the fault are positives, windows clear of it are
    negatives (partial overlaps are ignored).

Detectors (all get the same 5-window persistence filter, signatures.persist)
  nmf_signatures    this project: NMF signatures + NNLS refit; within-flight
                    z of signature exposures and unexplained residual
  channel_z         per-channel within-flight robust z, calibrated per channel,
                    max over channels (detect.py): "one alarm per signal"
  isolation_forest  Isolation Forest on per-flight standardised channels
  pca               PCA (same rank as the NMF) reconstruction error on
                    per-flight standardised channels

K (number of signatures) is chosen once by bootstrap stability on the whole
fleet's unmodified windows. That step uses no fault labels.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

import inject
from features import CHANNEL_NAMES, SUBSYSTEM, WIN, flight_windows
from detect import ChannelZDetector
from signatures import SignatureModel, choose_k, fleet_scale, persist
from ulog_extract import load_all

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "benchmark.json"
CACHE = Path(os.environ.get("FLIGHT_DATA_DIR", ROOT.parent / "data")) / "benchmark_windows.pkl"
METHODS = ["nmf_signatures", "channel_z", "isolation_forest", "pca"]
TARGET_RATE = 0.01  # each detector's threshold: exceeded by 1% of training windows
SEED = 0


class Baselines:
    def __init__(self, k: int, seed: int, log: bool):
        self.k, self.seed, self.log = k, seed, log

    def fit(self, train_X: list[np.ndarray]):
        self.cz = ChannelZDetector(self.log, TARGET_RATE).fit(train_X)
        self.std = self.cz.std
        Z = np.vstack([self.std(X) for X in train_X])
        self.iforest = IsolationForest(n_estimators=200, random_state=self.seed).fit(Z)
        self.pca = PCA(n_components=self.k, random_state=self.seed).fit(Z)
        self.thr = {"channel_z": self.cz.threshold}
        for m in ("isolation_forest", "pca"):
            s = np.concatenate([self.score(X)[m][0] for X in train_X])
            self.thr[m] = float(np.quantile(s, 1 - TARGET_RATE))
        return self

    def score(self, X):
        cz = self.cz.score(X)
        Z = self.std(X)
        err = (Z - self.pca.inverse_transform(self.pca.transform(Z))) ** 2
        return {
            "channel_z": (cz["score"], cz["top_channel"]),
            "isolation_forest": (persist(-self.iforest.score_samples(Z)), persist(Z ** 2).argmax(1)),
            "pca": (persist(np.sqrt(err.sum(1))), persist(err).argmax(1)),
        }


def _alarms(score, thr):
    """Contiguous runs above threshold, one alarm per run."""
    above = score > thr
    if not len(above):
        return 0
    return int(above[0] + np.sum(above[1:] & ~above[:-1]))


def _windows_for(args):
    """Worker: clean windows + one injected copy per fault for one flight."""
    idx, path = args
    from ulog_extract import load
    f = load(path)
    clean = flight_windows(f)
    injected = {}
    for j, fault in enumerate(inject.FAULTS):
        rng = np.random.default_rng([SEED, idx, j])
        try:
            g, lab = inject.inject(f, fault, rng)
        except ValueError:
            continue
        w = flight_windows(g)
        injected[fault] = (w.t, w.X, lab)
    return f["meta"]["id"], clean.t, clean.X, injected


def build_cache() -> dict:
    data_dir = CACHE.parent
    paths = sorted((data_dir / "flights").glob("*.npz"))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = list(pool.map(_windows_for, list(enumerate(map(str, paths)))))
    cache = {"paths": [p.name for p in paths], "rows": rows}
    CACHE.write_bytes(pickle.dumps(cache))
    return cache


def load_cache() -> dict:
    names = sorted(p.name for p in (CACHE.parent / "flights").glob("*.npz"))
    if CACHE.exists():
        cache = pickle.loads(CACHE.read_bytes())
        if cache["paths"] == names:
            return cache
    return build_cache()


def run(folds: int = 5, log: bool = True, agg: str = "max") -> dict:
    t_start = time.time()
    rows = [r for r in load_cache()["rows"] if len(r[1]) >= 40]
    ids = [r[0] for r in rows]
    clean = {r[0]: r[2] for r in rows}
    injected = {r[0]: r[3] for r in rows}
    print(f"{len(ids)} flights, windows ready ({time.time() - t_start:.0f}s)")

    k, k_table = choose_k(fleet_scale(np.vstack(list(clean.values())), log)[1], seed=SEED)
    print(f"K = {k}  ({[(r['k'], round(r['stability'], 3)) for r in k_table]})")

    per_fault = {f: {m: {"y": [], "s": []} for m in METHODS} for f in inject.FAULTS}
    detect = {f: {m: [] for m in METHODS} for f in inject.FAULTS}
    diagnose = {f: {m: [] for m in METHODS} for f in inject.FAULTS}
    alarm_counts = {m: 0 for m in METHODS}
    clean_hours = 0.0

    for fold, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=SEED).split(ids)):
        train_X = [clean[ids[i]] for i in tr]
        nmf = SignatureModel.fit(np.vstack(train_X), k=k, seed=SEED, flights=train_X,
                                 target_rate=TARGET_RATE, log=log, agg=agg)
        base = Baselines(k, SEED, log).fit(train_X)
        thr = {"nmf_signatures": nmf.threshold, **base.thr}

        def score_all(X):
            sc = nmf.score_flight(X)
            return {"nmf_signatures": (sc["score"], sc), **base.score(X)}

        for i in te:
            fid = ids[i]
            res = score_all(clean[fid])
            clean_hours += len(clean[fid]) / 3600.0  # 1 s hop
            for m in METHODS:
                alarm_counts[m] += _alarms(res[m][0], thr[m])
            for fault, (t, X, lab) in injected[fid].items():
                y = inject.window_labels(t, WIN, lab["t0"], lab["t1"])
                if (y == 1).sum() == 0:
                    continue
                res = score_all(X)
                keep = y >= 0
                pos = np.where(y == 1)[0]
                for m in METHODS:
                    s = res[m][0]
                    per_fault[fault][m]["y"].append(y[keep])
                    per_fault[fault][m]["s"].append(s[keep])
                    detect[fault][m].append(bool((s[pos] > thr[m]).any()))
                    j = pos[np.argmax(s[pos])]
                    if m == "nmf_signatures":
                        sc = res[m][1]
                        med = np.median(sc["components"], axis=0)
                        sub = nmf.attribution(X[j], sc["components"][j], sc["Z"][j], med)["subsystem"]
                    else:
                        sub = SUBSYSTEM[CHANNEL_NAMES[res[m][1][j]]]
                    diagnose[fault][m].append(sub in inject.EXPECTED_SUBSYSTEM[fault])
        print(f"fold {fold + 1}/{folds} done ({time.time() - t_start:.0f}s)")

    results = {"n_flights": len(ids), "k": k, "log_transform": log, "aggregation": agg, "k_selection": k_table, "folds": folds,
               "target_alarm_rate": TARGET_RATE, "clean_flight_hours": round(clean_hours, 2),
               "faults": {}, "summary": {}}
    for fault in inject.FAULTS:
        results["faults"][fault] = {}
        for m in METHODS:
            y = np.concatenate(per_fault[fault][m]["y"])
            s = np.concatenate(per_fault[fault][m]["s"])
            results["faults"][fault][m] = {
                "auc": float(roc_auc_score(y, s)),
                "avg_precision": float(average_precision_score(y, s)),
                "prevalence": float(y.mean()),
                "detection_rate": float(np.mean(detect[fault][m])),
                "diagnosis_accuracy": float(np.mean(diagnose[fault][m])),
                "n_injections": len(detect[fault][m]),
            }
    for m in METHODS:
        r = [results["faults"][f][m] for f in inject.FAULTS]
        results["summary"][m] = {
            "mean_auc": float(np.mean([x["auc"] for x in r])),
            "mean_detection_rate": float(np.mean([x["detection_rate"] for x in r])),
            "mean_diagnosis_accuracy": float(np.mean([x["diagnosis_accuracy"] for x in r])),
            "alarms_per_clean_hour": round(alarm_counts[m] / max(clean_hours, 1e-9), 1),
        }
    results["runtime_s"] = round(time.time() - t_start, 1)
    return results


def report(r: dict) -> None:
    print(f"\n{'':20}" + "".join(f"{m:>18}" for m in METHODS))
    for fault, v in r["faults"].items():
        print(f"{fault:20}" + "".join(f"  AUC {v[m]['auc']:.3f} D {v[m]['detection_rate']:.2f}" for m in METHODS))
    for key in ("mean_auc", "mean_detection_rate", "mean_diagnosis_accuracy", "alarms_per_clean_hour"):
        print(f"{key:20}" + "".join(f"{r['summary'][m][key]:>18.3f}" for m in METHODS))


if __name__ == "__main__":
    r = run()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1))
    report(r)
