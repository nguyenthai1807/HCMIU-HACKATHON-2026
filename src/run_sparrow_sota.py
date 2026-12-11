"""Improve existing contest outputs with the prebuilt Sparrow binary on uit-hpc.

Run on the server, where _train_data/train and Sparrow are installed. Each
candidate must pass the official checker before replacing a result row.
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "_train_data" / "train"
CHECKER = ROOT / "src" / "checker.py"
SPARROW = Path("/datastore/binhvp/CaoNguyenThai/sparrow_sota/sparrow/target/release/sparrow")
WORK = Path("/datastore/binhvp/CaoNguyenThai/sparrow_sota/runs_20261211")
SEP = 1.005
LOCKS = {start: threading.Lock() for start in (251, 301, 351, 401, 451)}
CHECK = re.compile(r"VALID=(True|False) \| n=(\d+) \| WA=([\d.]+) mm2 \| Util=([\d.]+)% \| min_gap=([\d.]+) mm \| errors=(\d+)")


def batch_name(sid):
    start = 251 + (sid - 251) // 50 * 50
    return f"{start}_{start + 49}"


def csv_path(sid):
    return ROOT / "results" / f"results_{batch_name(sid)}.csv"


def output_path(sid):
    return ROOT / "outputs" / batch_name(sid) / f"out_set_{sid:06d}.json"


def get_row(sid):
    with csv_path(sid).open(newline="", encoding="utf-8") as f:
        return next(r for r in csv.DictReader(f) if int(r["id"]) == sid)


def mabr_angle(vertices):
    """Angle (degrees) that aligns a minimum area bounding rectangle to X."""
    pts = sorted(set(map(tuple, vertices)))
    if len(pts) < 2:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    best = (float("inf"), 0.0)
    for a, b in zip(hull, hull[1:] + hull[:1]):
        angle = -math.atan2(b[1] - a[1], b[0] - a[0])
        c, s = math.cos(angle), math.sin(angle)
        xs = [c * x - s * y for x, y in hull]
        ys = [s * x + c * y for x, y in hull]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area < best[0]:
            best = (area, math.degrees(angle))
    return best[1]


def make_input(sid, n, mode, run_dir):
    with (TRAIN / f"set_{sid:06d}.json").open(encoding="utf-8") as f:
        original = json.load(f)
    items = []
    for i, piece in enumerate(original["pieces"]):
        if "radius" in piece:
            radius = float(piece["radius"]) + 0.01
            vertices = [[radius * math.cos(2 * math.pi * j / 64), radius * math.sin(2 * math.pi * j / 64)] for j in range(64)]
            angles = [0.0]
        else:
            vertices = piece["vertices"]
            base = mabr_angle(vertices)
            angles = [round((base + 22.5 * j) % 360.0, 8) for j in range(16)]
        rotation = {"mode": "continuous"} if mode == "continuous" else {"mode": "discrete", "angles": angles}
        items.append({"id": i, "demand": int(piece["quantity"]) * n,
                      "orientation": {"rotation": rotation},
                      "shape": {"type": "simple_polygon", "data": vertices}})
    name = f"s{sid}_n{n}_{mode}"
    input_path = run_dir / "input.json"
    with input_path.open("w", encoding="utf-8") as f:
        json.dump({"name": name, "items": items, "strip_height": float(original["W"]),
                   "min_item_separation": SEP}, f)
    return original, name, input_path


def convert(original, placed):
    counts = [0] * len(original["pieces"])
    placements = []
    for item in placed:
        idx = int(item["item_id"])
        piece = original["pieces"][idx]
        tr = item["transformation"]
        angle = math.radians(float(tr["rotation"]))
        tx, ty = map(float, tr["translation"])
        c, s = math.cos(angle), math.sin(angle)
        set_id = counts[idx] // int(piece["quantity"]) + 1
        counts[idx] += 1
        if "radius" in piece:
            placements.append({"set_id": set_id, "piece_id": piece["id"],
                               "center": [round(tx, 9), round(ty, 9)]})
        else:
            vertices = [[round(c * x - s * y + tx, 9), round(s * x + c * y + ty, 9)]
                        for x, y in piece["vertices"]]
            placements.append({"set_id": set_id, "piece_id": piece["id"], "vertices": vertices})
    return {"placements": placements}


def try_candidate(sid, n, mode, seconds, workers):
    run_dir = WORK / f"s{sid}_n{n}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    original, name, input_path = make_input(sid, n, mode, run_dir)
    start = time.perf_counter()
    proc = subprocess.run([str(SPARROW), "--input", str(input_path),
                           "--global-time", str(seconds), "--workers", str(workers)],
                          cwd=run_dir, capture_output=True, text=True)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    (run_dir / "sparrow.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    solution_path = run_dir / "output" / f"final_{name}.json"
    if proc.returncode != 0 or not solution_path.exists():
        return None, f"solver exit={proc.returncode}"
    solution = json.loads(solution_path.read_text(encoding="utf-8"))["solution"]
    width = float(solution["strip_width"])
    if width > min(6000.0, float(original["L"])) + 1e-6:
        return None, f"width={width:.1f}"
    candidate = run_dir / "candidate.json"
    candidate.write_text(json.dumps(convert(original, solution["layout"]["placed_items"])), encoding="utf-8")
    checked = subprocess.run([sys.executable, str(CHECKER),
                              str(TRAIN / f"set_{sid:06d}.json"), str(candidate)],
                             capture_output=True, text=True)
    report = CHECK.search(checked.stdout)
    if (checked.returncode != 0 or not report or report[1] != "True" or
            int(report[2]) != n or int(report[6]) != 0 or float(report[5]) < 1.0005):
        return None, checked.stdout.strip()[-300:]
    return {"n": n, "wa": float(report[3]), "util": float(report[4]),
            "min_gap": float(report[5]), "solver_ms": elapsed_ms,
            "grid": f"sparrow-{mode}", "valid": "True", "version": "sparrow-sota",
            "candidate": candidate}, "checker PASS"


def save_if_better(sid, result):
    with LOCKS[251 + (sid - 251) // 50 * 50]:
        current = get_row(sid)
        if result["n"] <= int(current["n"]):
            return False
        path = csv_path(sid)
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if int(row["id"]) == sid:
                for key in ("n", "wa", "util", "min_gap", "solver_ms", "grid", "valid", "version"):
                    row[key] = str(result[key])
                break
        output = output_path(sid)
        with tempfile.NamedTemporaryFile("w", dir=output.parent, suffix=".json", delete=False,
                                         encoding="utf-8") as f:
            f.write(result["candidate"].read_text(encoding="utf-8"))
            output_tmp = f.name
        os.replace(output_tmp, output)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".csv", delete=False,
                                         encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            csv_tmp = f.name
        os.replace(csv_tmp, path)
        return True


def run_mode(sid, mode, seconds, workers):
    start_n = int(get_row(sid)["n"])
    upper = int(get_row(sid)["n_upper"])
    messages = []
    for n in range(start_n + 1, min(start_n + 2, upper) + 1):
        result, reason = try_candidate(sid, n, mode, seconds, workers)
        if result is None:
            messages.append(f"n={n} {reason}")
            break
        saved = save_if_better(sid, result)
        messages.append(f"n={n} PASS{' SAVED' if saved else ' already better'}")
    return sid, mode, "; ".join(messages)


def warm_source(sid, threshold):
    """Pick the closest unaccepted n+1 Sparrow result for a second pass."""
    current = int(get_row(sid)["n"])
    choices = []
    for run_dir in WORK.glob(f"s{sid}_n*_*/*"):
        if run_dir.name != "output":
            continue
        match = re.fullmatch(r"s\d+_n(\d+)_(mabr16|continuous)", run_dir.parent.name)
        if not match or int(match[1]) != current + 1:
            continue
        source = run_dir / f"final_{run_dir.parent.name}.json"
        if not source.exists():
            continue
        try:
            width = float(json.loads(source.read_text(encoding="utf-8"))["solution"]["strip_width"])
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
        if 6000 < width <= threshold:
            choices.append((width, source, int(match[1]), match[2]))
    return min(choices, default=None)


def run_warm(sid, source, n, mode, seconds, workers):
    run_dir = WORK / f"warm_s{sid}_n{n}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    proc = subprocess.run([str(SPARROW), "--input", str(source),
                           "--global-time", str(seconds), "--workers", str(workers)],
                          cwd=run_dir, capture_output=True, text=True)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    (run_dir / "sparrow.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    final = run_dir / "output" / source.name
    if proc.returncode != 0 or not final.exists():
        return sid, mode, f"warm solver exit={proc.returncode}"
    solution = json.loads(final.read_text(encoding="utf-8"))["solution"]
    width = float(solution["strip_width"])
    if width > 6000.0 + 1e-6:
        return sid, mode, f"warm width={width:.1f}"
    original = json.loads((TRAIN / f"set_{sid:06d}.json").read_text(encoding="utf-8"))
    candidate = run_dir / "candidate.json"
    candidate.write_text(json.dumps(convert(original, solution["layout"]["placed_items"])), encoding="utf-8")
    checked = subprocess.run([sys.executable, str(CHECKER),
                              str(TRAIN / f"set_{sid:06d}.json"), str(candidate)],
                             capture_output=True, text=True)
    report = CHECK.search(checked.stdout)
    if (checked.returncode != 0 or not report or report[1] != "True" or
            int(report[2]) != n or int(report[6]) != 0 or float(report[5]) < 1.0005):
        return sid, mode, checked.stdout.strip()[-300:]
    prior_sec = float(json.loads(source.read_text(encoding="utf-8"))["solution"].get("run_time_sec", 0))
    result = {"n": n, "wa": float(report[3]), "util": float(report[4]),
              "min_gap": float(report[5]), "solver_ms": round(prior_sec * 1000 + elapsed_ms, 1),
              "grid": f"sparrow-{mode}-warm", "valid": "True", "version": "sparrow-sota",
              "candidate": candidate}
    saved = save_if_better(sid, result)
    return sid, mode, f"warm n={n} PASS{' SAVED' if saved else ' already better'}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["low", "mid", "warm"], required=True)
    parser.add_argument("--batch", type=int, choices=[251, 301, 351, 401, 451])
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=6300.0)
    args = parser.parse_args()
    assert args.processes * args.workers <= 16
    assert TRAIN.is_dir() and SPARROW.is_file()
    if args.stage == "warm":
        jobs = []
        for sid in range(251, 501):
            if args.batch is not None and not args.batch <= sid < args.batch + 50:
                continue
            source = warm_source(sid, args.threshold)
            if source:
                width, path, n, mode = source
                jobs.append((sid, path, n, mode, width))
        print(f"STAGE=warm BATCH={args.batch} JOBS={len(jobs)}", flush=True)
        with ThreadPoolExecutor(max_workers=args.processes) as pool:
            futures = [pool.submit(run_warm, sid, path, n, mode, args.seconds, args.workers)
                       for sid, path, n, mode, width in jobs]
            for future in as_completed(futures):
                try:
                    sid, mode, message = future.result()
                    print(f"set_{sid:06d} {mode}: {message}", flush=True)
                except Exception as exc:
                    print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
        return
    targets = []
    for sid in range(251, 501):
        if args.batch is not None and not args.batch <= sid < args.batch + 50:
            continue
        row = get_row(sid)
        util = float(row["util"])
        if int(row["n"]) < int(row["n_upper"]) and ((args.stage == "low" and util < 75) or
            (args.stage == "mid" and 75 <= util < 80)):
            targets.append(sid)
    print(f"STAGE={args.stage} BATCH={args.batch} TARGETS={len(targets)} JOBS={len(targets) * 2}", flush=True)
    with ThreadPoolExecutor(max_workers=args.processes) as pool:
        jobs = [pool.submit(run_mode, sid, mode, args.seconds, args.workers)
                for sid in targets for mode in ("mabr16", "continuous")]
        for future in as_completed(jobs):
            try:
                sid, mode, message = future.result()
                print(f"set_{sid:06d} {mode}: {message}", flush=True)
            except Exception as exc:
                print(f"ERROR {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
