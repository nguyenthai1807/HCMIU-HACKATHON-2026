"""Nhiệm vụ #7 Bước 2: Thử v29 + Pha 2 core_solver (cổng 3800/800) trên:
  - Chế độ '5loss': 5 file v29 thua race2 (117, 136, 197, 202, 250)
  - Chế độ 's25':   25 file mẫu data_s25 (so v29 thuần vs v29+core)
"""
import csv
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import load_spec
from src.checker import check
from src import solver_v29


def load_v29_ref():
    ref = {}
    p = os.path.join(ROOT, "outputs", "v29_000_250", "summary.csv")
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fn = r["file"]
            if not fn.endswith(".json"):
                fn += ".json"
            ref[fn] = r
    return ref


def run_batch(label, files, phase2=True, angles=16, step=3.0, p2_budget=35.0,
              p2_gates=(3800.0, 800.0, 0.0), v29_time_cap=None, workers=14, timeout=110.0):
    ref = load_v29_ref()
    out_dir = os.path.join(ROOT, "outputs", f"probe_{label}")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t_all = time.perf_counter()

    for i, fp in enumerate(files, 1):
        fn = os.path.basename(fp)
        spec = load_spec(fp)
        t0 = time.perf_counter()
        sol, info = solver_v29.solve(
            spec, time_limit=timeout, workers=workers,
            angles=angles, step=step, phase2=phase2,
            p2_budget=p2_budget, p2_gates=p2_gates,
            v29_time_cap=v29_time_cap,
        )
        wall = round(time.perf_counter() - t0, 2)
        rs = check(spec, sol, mode="safe")
        ro = check(spec, sol, mode="official")
        r_ref = ref.get(fn, {})
        n_v29_ref = int(r_ref["n"]) if r_ref else -1
        n_race2 = int(r_ref["ref"]) if r_ref else -1
        row = {
            "file": fn,
            "n": rs["n"],
            "n_v29_cur": info.get("v29_n", rs["n"]),
            "core_gain": info.get("core_gain", 0),
            "n_v29_ref": n_v29_ref,
            "n_race2": n_race2,
            "n_upper": info["n_upper"],
            "util_pct": round(100.0 * rs["utilization"], 2),
            "time_s": wall,
            "v29_s": info.get("v29_wall_s", 0.0),
            "t_best": info.get("t_best", ""),
            "p2_s": info.get("p2_wall_s", 0.0),
            "valid_safe": rs["valid"],
            "valid_official": ro["valid"],
            "method": info["method"],
        }
        rows.append(row)
        print(
            f"[{label} {i:02d}/{len(files)}] {fn}: n={row['n']} (v29={row['n_v29_cur']}, core=+{row['core_gain']}, ref_v29={n_v29_ref}, r2={n_race2}) "
            f"| util={row['util_pct']:.2f}% | t={wall:.2f}s (v29={row['v29_s']:.2f}s, p2={row['p2_s']:.2f}s) | ok={rs['valid'] and ro['valid']}",
            flush=True,
        )

    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sum_n = sum(r["n"] for r in rows)
    sum_ref = sum(r["n_v29_ref"] for r in rows if r["n_v29_ref"] >= 0)
    sum_r2 = sum(r["n_race2"] for r in rows if r["n_race2"] >= 0)
    avg_u = sum(r["util_pct"] for r in rows) / len(rows)
    avg_t = sum(r["time_s"] for r in rows) / len(rows)
    max_t = max(r["time_s"] for r in rows)
    ok = sum(1 for r in rows if r["valid_safe"] and r["valid_official"])
    wins = sum(1 for r in rows if r["n"] > r["n_v29_ref"])
    ties = sum(1 for r in rows if r["n"] == r["n_v29_ref"])
    losses = sum(1 for r in rows if r["n"] < r["n_v29_ref"])
    core_w = sum(1 for r in rows if r["core_gain"] > 0)
    print(
        f"==> [{label}] sum_n={sum_n} (vs v29_ref={sum_ref}: {sum_n - sum_ref:+d}, W/T/L={wins}/{ties}/{losses} | vs race2={sum_r2}: {sum_n - sum_r2:+d}) "
        f"| core_wins={core_w} | util={avg_u:.2f}% | avg_t={avg_t:.2f}s (max={max_t:.2f}s) | valid={ok}/{len(rows)} | wall={time.perf_counter()-t_all:.1f}s",
        flush=True,
    )
    return rows


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "5loss"
    if mode == "5loss":
        ids = [117, 136, 197, 202, 250]
        files = [os.path.join(ROOT, "data_251", f"set_{i:06d}.json") for i in ids]
        run_batch("v29_p2_5loss", files, phase2=True, p2_budget=35.0, p2_gates=(3800.0, 800.0, 0.0))
    elif mode == "s25":
        files = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
        run_batch("v29_base_s25", files, phase2=False)
        run_batch("v29_p2_s25", files, phase2=True, p2_budget=35.0, p2_gates=(3800.0, 800.0, 0.0))


if __name__ == "__main__":
    main()
