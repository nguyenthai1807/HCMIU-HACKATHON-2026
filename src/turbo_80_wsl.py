#!/usr/bin/env python3
"""
Turbo 2-Weapon WSL Runner for pushing all <80% sets in 251..500 over 80%+.
Runs natively on WSL ext4 (~/hack_run) using all 8 idle cores:
  - Stage 1: solver_v29x (real CPU time -> triggers internal sparrow_separate)
             Skips checker.py whenever new_n <= old_n for massive speedup!
  - Stage 2: Official Rust Sparrow (jagua-rs 2.0.0, continuous rotation) targeting n+1
             on all sets still <80%.
  - Stage 3: Deep boost (v29x --step=2.0 --angles=24 --time=75 + Sparrow discrete 16-MABR)
             on any remaining <80% sets.
Every single accepted upgrade is verified 100% by exact checker.py (VALID=True, gap>=1.0005).
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path.home() / "hack_run"
TRAIN = BASE / "train"
RES_DIR = BASE / "results"
OUT_DIR = BASE / "out"
CHECKER = BASE / "checker.py"
V29X = BASE / "solver_v29x"
SPARROW = BASE / "sparrow"
SEP = 1.005

BATCHES = [
    (251, 300, "251_300"),
    (301, 350, "301_350"),
    (351, 400, "351_400"),
    (401, 450, "401_450"),
    (451, 500, "451_500"),
]
CSV_FIELDS = ["id", "file", "n", "n_upper", "wa", "util", "min_gap", "solver_ms", "grid", "valid", "version"]
RE_DONE = re.compile(r"DONE in [0-9.]+s: N=(\d+)/(\d+)")
RE_BEST = re.compile(r"\[(\d+\.\d+)s\] New best: N=(\d+)/(\d+) .* via (\S+)")
RE_CHK = re.compile(
    r"VALID=(True|False)\s*\|\s*n=(\d+)\s*\|\s*WA=([0-9.]+)\s*mm2\s*\|\s*Util=([0-9.]+)%\s*\|\s*min_gap=([0-9.]+)\s*mm\s*\|\s*errors=(\d+)"
)
LOCK = threading.Lock()


def batch_for(sid: int) -> str:
    for a, b, name in BATCHES:
        if a <= sid <= b:
            return name
    raise ValueError(sid)


def load_rows():
    rows = {}
    for _, _, bn in BATCHES:
        p = RES_DIR / f"results_{bn}.csv"
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows[int(r["id"])] = r
    return rows


def save_batch_csv(bn: str, rows: dict):
    a, b = [x[:2] for x in BATCHES if x[2] == bn][0]
    p = RES_DIR / f"results_{bn}.csv"
    tmp = p.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for sid in range(a, b + 1):
            if sid in rows:
                w.writerow({k: rows[sid].get(k, "") for k in CSV_FIELDS})
    os.replace(tmp, p)


def verify_and_commit(sid: int, cand_path: Path, dt_ms: float, grid: str, version: str, rows: dict):
    inp = TRAIN / f"set_{sid:06d}.json"
    chk = subprocess.run([sys.executable, str(CHECKER), str(inp), str(cand_path)],
                         capture_output=True, text=True, timeout=240)
    m = RE_CHK.search(chk.stdout)
    if chk.returncode != 0 or not m or m.group(1) != "True" or int(m.group(6)) != 0:
        return False, f"CHK_FAIL"
    new_n = int(m.group(2))
    new_wa = float(m.group(3))
    new_util = float(m.group(4))
    new_gap = float(m.group(5))
    if new_gap < 1.0005:
        return False, f"LOW_GAP({new_gap:.4f})"

    with LOCK:
        old_n = int(rows[sid]["n"])
        if new_n <= old_n:
            return False, "NO_GAIN"
        bn = batch_for(sid)
        dst_dir = OUT_DIR / bn
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"out_set_{sid:06d}.json"
        shutil.copy2(cand_path, dst)
        old_u = float(rows[sid]["util"])
        rows[sid] = {
            "id": str(sid),
            "file": f"set_{sid:06d}.json",
            "n": str(new_n),
            "n_upper": rows[sid]["n_upper"],
            "wa": f"{new_wa:.2f}",
            "util": f"{new_util:.2f}",
            "min_gap": f"{new_gap:.4f}",
            "solver_ms": f"{dt_ms:.1f}",
            "grid": grid,
            "valid": "True",
            "version": version,
        }
        save_batch_csv(bn, rows)
        return True, f"n {old_n}->{new_n}/{rows[sid]['n_upper']} (+{new_n-old_n}) | {old_u:.2f}%->{new_util:.2f}% | gap={new_gap:.4f} | {dt_ms/1000:.1f}s ({version}:{grid})"


def run_v29x_one(sid: int, rows: dict, time_s: int, stall_s: int, threads: int, angles: int, step: float, tag: str):
    inp = TRAIN / f"set_{sid:06d}.json"
    old_n = int(rows[sid]["n"])
    fd, tmp_s = tempfile.mkstemp(prefix=f"v29x_{sid}_", suffix=".json")
    os.close(fd)
    tmp = Path(tmp_s)
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(V29X), str(inp), str(tmp),
             f"--time={time_s}", f"--stall={stall_s}", f"--threads={threads}",
             f"--angles={angles}", f"--step={step}"],
            capture_output=True, text=True, timeout=time_s + 25
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        m = RE_DONE.search(proc.stderr)
        cand_n = int(m.group(1)) if m else 0
        if proc.returncode != 0 or cand_n <= old_n or not tmp.exists() or tmp.stat().st_size < 10:
            return sid, False, f"keep({cand_n}<={old_n}, {dt_ms/1000:.1f}s)"
        meth = "v29x_substrip"
        for line in proc.stderr.splitlines():
            mb = RE_BEST.search(line)
            if mb and int(mb.group(2)) == cand_n:
                meth = mb.group(4).split(":", 1)[-1]
        ok, msg = verify_and_commit(sid, tmp, dt_ms, meth, tag, rows)
        return sid, ok, msg
    except Exception as e:
        return sid, False, f"EXC:{e}"
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def mabr_angle(vertices):
    pts = sorted(set(map(tuple, vertices)))
    if len(pts) < 2:
        return 0.0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    best = (float("inf"), 0.0)
    for a, b in zip(hull, hull[1:] + hull[:1]):
        ang = -math.atan2(b[1] - a[1], b[0] - a[0])
        c, s = math.cos(ang), math.sin(ang)
        xs = [c * x - s * y for x, y in hull]
        ys = [s * x + c * y for x, y in hull]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area < best[0]:
            best = (area, math.degrees(ang))
    return best[1]


def run_sparrow_one(sid: int, rows: dict, mode: str, seconds: int, threads: int):
    inp_path = TRAIN / f"set_{sid:06d}.json"
    original = json.loads(inp_path.read_text(encoding="utf-8"))
    old_n = int(rows[sid]["n"])
    n_up = int(rows[sid]["n_upper"])
    target_n = old_n + 1
    if target_n > n_up:
        return sid, False, "AT_UPPER"

    with tempfile.TemporaryDirectory(prefix=f"sp_{sid}_") as td:
        rd = Path(td)
        items = []
        for i, piece in enumerate(original["pieces"]):
            if "radius" in piece:
                r = float(piece["radius"]) + 0.01
                verts = [[r * math.cos(2 * math.pi * j / 64), r * math.sin(2 * math.pi * j / 64)] for j in range(64)]
                angles = [0.0]
            else:
                verts = piece["vertices"]
                base = mabr_angle(verts)
                angles = [round((base + 22.5 * j) % 360.0, 8) for j in range(16)]
            rot = {"mode": "continuous"} if mode == "continuous" else {"mode": "discrete", "angles": angles}
            items.append({"id": i, "demand": int(piece["quantity"]) * target_n,
                          "orientation": {"rotation": rot},
                          "shape": {"type": "simple_polygon", "data": verts}})
        name = f"s{sid}_n{target_n}_{mode}"
        sp_in = rd / "input.json"
        sp_in.write_text(json.dumps({"name": name, "items": items,
                                     "strip_height": float(original["W"]),
                                     "min_item_separation": SEP}), encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(SPARROW), "--input", str(sp_in), "--global-time", str(seconds), "--workers", str(threads)],
            cwd=rd, capture_output=True, text=True, timeout=seconds + 30
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        sol_p = rd / "output" / f"final_{name}.json"
        if proc.returncode != 0 or not sol_p.exists():
            return sid, False, f"sparrow_err({proc.returncode})"
        sol = json.loads(sol_p.read_text(encoding="utf-8"))["solution"]
        width = float(sol["strip_width"])
        if width > min(6000.0, float(original["L"])) + 1e-6:
            return sid, False, f"w={width:.1f}>6000 ({dt_ms/1000:.1f}s)"

        counts = [0] * len(original["pieces"])
        placements = []
        for item in sol["layout"]["placed_items"]:
            idx = int(item["item_id"])
            piece = original["pieces"][idx]
            tr = item["transformation"]
            ang = math.radians(float(tr["rotation"]))
            tx, ty = map(float, tr["translation"])
            c, s = math.cos(ang), math.sin(ang)
            set_id = counts[idx] // int(piece["quantity"]) + 1
            counts[idx] += 1
            if "radius" in piece:
                placements.append({"set_id": set_id, "piece_id": piece["id"], "center": [round(tx, 9), round(ty, 9)]})
            else:
                verts = [[round(c * x - s * y + tx, 9), round(s * x + c * y + ty, 9)] for x, y in piece["vertices"]]
                placements.append({"set_id": set_id, "piece_id": piece["id"], "vertices": verts})
        cand = rd / "cand.json"
        cand.write_text(json.dumps({"placements": placements}), encoding="utf-8")
        ok, msg = verify_and_commit(sid, cand, dt_ms, f"sparrow-{mode}", "sparrow-sota", rows)
        return sid, ok, msg


def summary(rows: dict, label: str):
    vals = [rows[i] for i in range(251, 501) if i in rows]
    tot_n = sum(int(r["n"]) for r in vals)
    tot_up = sum(int(r["n_upper"]) for r in vals)
    mean_u = sum(float(r["util"]) for r in vals) / len(vals)
    ge80 = sum(1 for r in vals if float(r["util"]) >= 80.0)
    lt75 = sum(1 for r in vals if float(r["util"]) < 75.0)
    wa = sum(float(r["wa"]) for r in vals)
    print(f"=== {label}: n={tot_n}/{tot_up} ({100*tot_n/tot_up:.2f}% cap) | mean={mean_u:.2f}% | >=80%: {ge80}/250 | <80%: {250-ge80} | <75%: {lt75} | WA={wa:,.1f} ===", flush=True)


def run_stage(name, fn, sids, workers, rows):
    print(f"\n>>> STAGE {name}: {len(sids)} targets (workers={workers}) <<<", flush=True)
    t0 = time.time()
    wins = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, sid): sid for sid in sids}
        for fut in as_completed(futs):
            sid, ok, msg = fut.result()
            done += 1
            if ok:
                wins += 1
                print(f"  [{done:2d}/{len(sids)}] WIN  set_{sid:06d}: {msg}", flush=True)
            elif done % 15 == 0 or done == len(sids):
                print(f"  ... {done}/{len(sids)} ({time.time()-t0:.0f}s) | wins={wins}", flush=True)
    summary(rows, f"AFTER {name} ({time.time()-t0:.0f}s, +{wins} wins)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "v29x", "sparrow", "deep"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    rows = load_rows()
    summary(rows, "START")

    def get_lt80():
        s = [i for i in range(251, 501) if float(rows[i]["util"]) < 80.0 and int(rows[i]["n"]) < int(rows[i]["n_upper"])]
        s.sort(key=lambda i: float(rows[i]["util"]))
        return s

    if args.stage in ("all", "v29x"):
        sids = get_lt80()
        run_stage("1: v29x_idle (35s, step=3.0, ang=16)",
                  lambda sid: run_v29x_one(sid, rows, 35, 14, args.threads, 16, 3.0, "v29x_wsl"),
                  sids, args.workers, rows)

    if args.stage in ("all", "sparrow"):
        sids = get_lt80()
        if sids:
            run_stage("2: Sparrow SOTA continuous (40s)",
                      lambda sid: run_sparrow_one(sid, rows, "continuous", 40, args.threads),
                      sids, args.workers, rows)

    if args.stage in ("all", "deep"):
        sids = get_lt80()
        if sids:
            run_stage("3: v29x fine-grid (60s, step=2.0, ang=24)",
                      lambda sid: run_v29x_one(sid, rows, 60, 22, args.threads, 24, 2.0, "v29x_fine"),
                      sids, args.workers, rows)
        sids = get_lt80()
        if sids:
            run_stage("4: Sparrow SOTA discrete-16MABR (45s)",
                      lambda sid: run_sparrow_one(sid, rows, "discrete", 45, args.threads),
                      sids, args.workers, rows)


if __name__ == "__main__":
    main()
