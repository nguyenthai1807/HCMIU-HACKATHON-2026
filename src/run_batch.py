import csv
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import checker

ROOT = r"g:\My Drive\ITHackathon_2026_Test"
SOLVER = os.path.join(ROOT, "solver.exe")
TRAIN_DIR = os.path.join(ROOT, "repo", "train")


def process_one(idx, out_dir):
    fname = f"set_{idx:06d}.json"
    in_path = os.path.join(TRAIN_DIR, fname)
    out_path = os.path.join(out_dir, f"out_{fname}")

    t0 = time.perf_counter()
    res = subprocess.run(
        [SOLVER, in_path, out_path],
        capture_output=True,
        text=True,
        check=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stdout = res.stdout.strip()

    # Parse solver stdout: n=27/35 | WA=2224935.61 | Util=75.28% | prep=5.0ms | total=1357.5ms [2mm]
    m = re.search(
        r"n=(\d+)/(\d+)\s*\|\s*WA=([\d.]+)\s*\|\s*Util=([\d.]+)%\s*\|\s*prep=([\d.]+)ms\s*\|\s*total=([\d.]+)ms\s*\[([^\]]+)\]",
        stdout,
    )
    if not m:
        raise RuntimeError(f"Unexpected solver output for {fname}: {stdout}")
    n_sets = int(m.group(1))
    n_upper = int(m.group(2))
    wa = float(m.group(3))
    util = float(m.group(4))
    solver_ms = float(m.group(6))
    grid_tag = m.group(7)

    # Run exact vector checker
    # Suppress stdout of checker.verify by calling logic or capturing
    chk = subprocess.run(
        [sys.executable, os.path.join(ROOT, "checker.py"), in_path, out_path],
        capture_output=True,
        text=True,
    )
    chk_out = chk.stdout.strip()
    valid = (chk.returncode == 0) and ("VALID=True" in chk_out)
    mg = re.search(r"min_gap=([\d.]+)", chk_out)
    min_gap = float(mg.group(1)) if mg else -1.0

    return {
        "id": idx,
        "file": fname,
        "n": n_sets,
        "n_upper": n_upper,
        "wa": wa,
        "util": util,
        "min_gap": min_gap,
        "solver_ms": solver_ms,
        "wall_ms": wall_ms,
        "grid": grid_tag,
        "valid": valid,
        "chk_out": chk_out,
    }


def main():
    start_id = int(sys.argv[1]) if len(sys.argv) > 1 else 251
    end_id = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, min(8, (os.cpu_count() or 4)))

    out_dir = os.path.join(ROOT, f"out_{start_id}_{end_id}")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(ROOT, f"results_{start_id}_{end_id}.csv")

    ids = list(range(start_id, end_id + 1))
    print(f"Running {len(ids)} datasets ({start_id}..{end_id}) with {workers} workers...", flush=True)
    t_all = time.perf_counter()

    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_one, i, out_dir): i for i in ids}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            if done % 10 == 0 or done == len(ids) or not r["valid"]:
                print(
                    f"[{done:2d}/{len(ids)}] {r['file']} => n={r['n']}/{r['n_upper']} "
                    f"Util={r['util']:.2f}% gap={r['min_gap']:.2f}mm "
                    f"t={r['solver_ms']:.0f}ms [{r['grid']}] VALID={r['valid']}",
                    flush=True,
                )

    results.sort(key=lambda x: x["id"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id", "file", "n", "n_upper", "wa", "util", "min_gap", "solver_ms", "grid", "valid"
            ],
        )
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in w.fieldnames})

    total_wall = time.perf_counter() - t_all
    n_valid = sum(1 for r in results if r["valid"])
    avg_util = sum(r["util"] for r in results) / len(results)
    avg_ms = sum(r["solver_ms"] for r in results) / len(results)
    max_ms = max(r["solver_ms"] for r in results)
    min_util_r = min(results, key=lambda x: x["util"])
    max_util_r = max(results, key=lambda x: x["util"])
    total_n = sum(r["n"] for r in results)
    total_n_up = sum(r["n_upper"] for r in results)
    total_wa = sum(r["wa"] for r in results)

    print("\n================ SUMMARY ================")
    print(f"Datasets      : {start_id}..{end_id} ({len(results)} files)")
    print(f"Valid         : {n_valid}/{len(results)} (100% check)")
    print(f"Total sets n  : {total_n} / {total_n_up} ({total_n/total_n_up*100:.2f}% of theoretical upper bound)")
    print(f"Avg Util      : {avg_util:.2f}% (min={min_util_r['util']:.2f}% on {min_util_r['file']}, max={max_util_r['util']:.2f}% on {max_util_r['file']})")
    print(f"Total WA      : {total_wa:,.2f} mm2")
    print(f"Avg solver ms : {avg_ms:.1f} ms (max={max_ms:.1f} ms)")
    print(f"Wall time     : {total_wall:.1f} s")
    print(f"CSV saved     : {csv_path}")
    print(f"Outputs dir   : {out_dir}")


if __name__ == "__main__":
    main()
