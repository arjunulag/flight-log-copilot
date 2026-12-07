"""
Build the fleet: real, public PX4 quadrotor flight logs from PX4 Flight Review
(https://review.px4.io), converted into the standardised cache.

    python fleet.py select --n 70     # pick candidates from the public index -> fleet_manifest.json
    python fleet.py fetch             # download + extract every manifest entry -> data/flights/*.npz

Raw .ulg files are deleted after extraction unless --keep-raw is given. Logs
are never committed to the repo; the manifest (log ids only) is, so anyone
can rebuild the exact same fleet.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ulog_extract

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "fleet_manifest.json"
DATA = Path(__import__("os").environ.get("FLIGHT_DATA_DIR", ROOT.parent / "data"))
REVIEW = "https://review.px4.io"
UA = {"User-Agent": "flight-log-copilot/0.1 (research fetcher)"}


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _duration(s: str) -> int:
    m = re.match(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", s)
    h, mi, se = (int(x or 0) for x in m.groups())
    return h * 3600 + mi * 60 + se


def select(n: int, pages: int, seed: int, per_hardware: int) -> list[dict]:
    """Real-hardware quadrotors, firmware >= v1.14, 2-15 min, flown in an assisted/auto mode."""
    rows = []
    for p in range(pages):
        q = urllib.parse.urlencode({
            "draw": 1, "start": p * 500, "length": 500, "search[value]": "Quadrotor",
            "order[0][column]": 1, "order[0][dir]": "desc",
        })
        rows += json.loads(_get(f"{REVIEW}/browse_data_retrieval?{q}"))["data"]

    cands, seen = [], set()
    for r in rows:
        lid = re.search(r"log=([0-9a-f-]+)", r[1]).group(1)
        vtype, airframe, hw, ver, dur, modes = r[3], r[4], r[5], r[6], _duration(r[7]), r[9]
        fw = re.match(r"v1\.(\d+)", ver)
        if (vtype != "Quadrotor" or "SITL" in hw.upper() or not fw or int(fw.group(1)) < 14
                or not 120 <= dur <= 900 or not re.search(r"Position|Mission|Altitude|Hold|Loiter", modes)
                or lid in seen):
            continue
        seen.add(lid)
        cands.append({"id": lid, "hardware": hw, "firmware": ver, "airframe": airframe,
                      "duration_s": dur, "modes": modes})

    # Spread the fleet over many flight controllers instead of one popular board.
    random.Random(seed).shuffle(cands)
    picked, per = [], {}
    for c in cands:
        if per.get(c["hardware"], 0) < per_hardware:
            picked.append(c)
            per[c["hardware"]] = per.get(c["hardware"], 0) + 1
        if len(picked) == n:
            break
    return picked


def _fetch_one(entry: dict, keep_raw: bool) -> tuple[str, str]:
    out = DATA / "flights" / f"{entry['id']}.npz"
    if out.exists():
        return entry["id"], "cached"
    raw = DATA / "raw" / f"{entry['id']}.ulg"
    try:
        if not raw.exists():
            raw.write_bytes(_get(f"{REVIEW}/download?log={entry['id']}", timeout=300))
        flight = ulog_extract.extract(raw, entry["id"])
        flight["meta"]["airframe"] = entry.get("airframe", "")
        ulog_extract.save(flight, out)
        return entry["id"], "ok"
    except ulog_extract.ExtractError as e:
        return entry["id"], f"skip: {e}"
    except Exception as e:  # network / corrupt log
        return entry["id"], f"error: {type(e).__name__}: {e}"
    finally:
        if not keep_raw and raw.exists():
            raw.unlink()


def _dedupe(entries: list[dict]) -> list[dict]:
    """The same log is sometimes uploaded twice under different ids; keep one."""
    import hashlib
    import numpy as np
    seen, keep = {}, []
    for e in entries:
        p = DATA / "flights" / f"{e['id']}.npz"
        with np.load(p) as z:
            fp = hashlib.sha1(z["imu.ax"][:5000].tobytes() + z["imu.t"][:5000].tobytes()).hexdigest()
        if fp in seen:
            print(f"{e['id']}  duplicate of {seen[fp]}, removed")
            p.unlink()
            continue
        seen[fp] = e["id"]
        keep.append(e)
    return keep


def fetch(keep_raw: bool, workers: int, prune: bool) -> None:
    manifest = json.loads(MANIFEST.read_text())
    (DATA / "flights").mkdir(parents=True, exist_ok=True)
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    status = {}
    with ThreadPoolExecutor(workers) as pool:
        for lid, st in pool.map(lambda e: _fetch_one(e, keep_raw), manifest["flights"]):
            status[lid] = st
            print(f"{lid}  {st}", flush=True)
    ok = [e for e in manifest["flights"] if status[e["id"]] in ("ok", "cached")]
    ok = _dedupe(ok)
    print(f"\n{len(ok)}/{len(manifest['flights'])} flights usable")
    if prune:
        manifest["flights"] = ok
        manifest["note"] = "Pruned to flights that pass extraction checks (see ulog_extract.py)."
        MANIFEST.write_text(json.dumps(manifest, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--n", type=int, default=70)
    s.add_argument("--pages", type=int, default=6)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--per-hardware", type=int, default=5)
    f = sub.add_parser("fetch")
    f.add_argument("--keep-raw", action="store_true")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--prune", action="store_true", help="drop unusable flights from the manifest")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        flights = select(a.n, a.pages, a.seed, a.per_hardware)
        MANIFEST.write_text(json.dumps({"source": f"{REVIEW} public logs", "flights": flights}, indent=1))
        print(f"wrote {len(flights)} candidates to {MANIFEST.name}")
    else:
        fetch(a.keep_raw, a.workers, a.prune)


if __name__ == "__main__":
    sys.exit(main())
