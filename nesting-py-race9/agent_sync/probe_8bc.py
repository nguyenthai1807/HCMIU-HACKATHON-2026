"""Nhiệm vụ #8 Bước B & C:
  - stability: chạy cấu hình race5 (v29x --stall=15 + core) 2 lần trên data_s25, đo độ dao động của n.
  - oracle6:   đo chi tiết v29x + core (kèm emin_area từng lát) trên 6 file dưới oracle (111,117,136,140,202,250)
               và 5 file core=+1 của race5 (110,197,205,234,235) để căn chỉnh cổng core sớm.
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


def load_race5_ref():
    p = os.path.join(ROOT, "outputs", "race5_000_250", "summary.csv")
    return {r["file"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def run_stability():
    files = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
    r5 = load_race5_ref()
    runs = []
    for k in (1, 2):
        rows = []
        t_all = time.perf_counter()
        for i, fp in enumerate(files, 1):
            fn = os.path.basename(fp)
            spec = load_spec(fp)
            t0 = time.perf_counter()
            sol, info = solver_v29.solve(spec, time_limit=110.0, workers=14)
            dt = round(time.perf_counter() - t0, 2)
            rs = check(spec, sol, mode="safe")
            ro = check(spec, sol, mode="official")
            rows.append({
                "file": fn,
                "n": rs["n"],
                "n_r5": int(r5[fn]["n"]),
                "v29_n": info.get("v29_n", rs["n"]),
                "core_gain": info.get("core_gain", 0),
                "util_pct": round(100.0 * rs["utilization"], 2),
                "time_s": dt,
                "v29_s": info.get("v29_wall_s", 0.0),
                "p2_s": info.get("p2_wall_s", 0.0),
                "ok": rs["valid"] and ro["valid"],
            })
            print(
                f"[stab#{k} {i:02d}/25] {fn}: n={rs['n']} (r5={r5[fn]['n']}, core=+{info.get('core_gain',0)}) "
                f"| t={dt:.2f}s (v29={info.get('v29_wall_s',0):.1f}s, p2={info.get('p2_wall_s',0):.1f}s)",
                flush=True,
            )
        runs.append(rows)
        sn = sum(r["n"] for r in rows)
        avg_t = sum(r["time_s"] for r in rows) / len(rows)
        print(f"==> [stab#{k}] sum_n={sn} | avg_t={avg_t:.2f}s | max_t={max(r['time_s'] for r in rows):.2f}s | wall={time.perf_counter()-t_all:.1f}s", flush=True)

    # Đối chiếu dao động giữa run1, run2, race5
    diffs = []
    out_csv = os.path.join(ROOT, "outputs", "stability_s25_r5.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "n_r5", "n_run1", "n_run2", "spread", "t_run1", "t_run2"])
        for a, b in zip(runs[0], runs[1]):
            vals = [a["n_r5"], a["n"], b["n"]]
            sp = max(vals) - min(vals)
            w.writerow([a["file"], a["n_r5"], a["n"], b["n"], sp, a["time_s"], b["time_s"]])
            if sp > 0:
                diffs.append((a["file"], a["n_r5"], a["n"], b["n"], sp))
    print(f"\n=== STABILITY SUMMARY (25 files, 3 runs: race5 + run1 + run2) ===", flush=True)
    print(f"sum_n: r5={sum(r['n_r5'] for r in runs[0])}, run1={sum(r['n'] for r in runs[0])}, run2={sum(r['n'] for r in runs[1])}", flush=True)
    print(f"Files with spread > 0 ({len(diffs)}/25): {diffs}", flush=True)


def run_oracle6():
    r5 = load_race5_ref()
    ids = [111, 117, 136, 140, 202, 250]
    print("=== ORACLE-6 ANALYSIS (v29x + core forced, no skip-util) ===", flush=True)
    for idx in ids:
        fn = f"set_{idx:06d}.json"
        fp = os.path.join(ROOT, "data_251", fn)
        spec = load_spec(fp)
        t0 = time.perf_counter()
        sol, info = solver_v29.solve(
            spec, time_limit=110.0, workers=14,
            phase2=True, p2_budget=35.0, p2_gates=(3800.0, 800.0, 0.0),
            p2_max_util=0.99, p2_max_next_util=0.99,
        )
        dt = round(time.perf_counter() - t0, 2)
        rs = check(spec, sol, mode="safe")
        print(
            f"{fn}: n={rs['n']} (r5={r5[fn]['n']}, v29={info.get('v29_n')}, core=+{info.get('core_gain')}) "
            f"| util={100*rs['utilization']:.2f}% | t={dt}s (v29={info.get('v29_wall_s')}s, t_best={info.get('t_best')}s, p2={info.get('p2_wall_s')}s) | {info['method']}",
            flush=True,
        )


def run_verify_fast():
    r5 = load_race5_ref()
    print("=== VERIFY 5 CORE-WIN FILES (gate0=6000, min_util=76%, max_v29=42s) ===", flush=True)
    for idx in (110, 197, 205, 234, 235):
        fn = f"set_{idx:06d}.json"
        spec = load_spec(os.path.join(ROOT, "data_251", fn))
        t0 = time.perf_counter()
        sol, info = solver_v29.solve(spec, time_limit=110.0, workers=14)
        dt = round(time.perf_counter() - t0, 2)
        rs = check(spec, sol, mode="safe")
        ro = check(spec, sol, mode="official")
        print(
            f"{fn}: n={rs['n']} (r5={r5[fn]['n']}, core=+{info.get('core_gain',0)}) "
            f"| t={dt}s (v29={info.get('v29_wall_s',0):.1f}s, p2={info.get('p2_wall_s',0):.1f}s) | ok={rs['valid'] and ro['valid']} | {info['method']}",
            flush=True,
        )

    print("\n=== VERIFY data_s25 (gate0=6000, min_util=76%, max_v29=42s) ===", flush=True)
    files = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
    ns, ts, ok_cnt, cw = [], [], 0, 0
    for i, fp in enumerate(files, 1):
        fn = os.path.basename(fp)
        spec = load_spec(fp)
        t0 = time.perf_counter()
        sol, info = solver_v29.solve(spec, time_limit=110.0, workers=14)
        dt = round(time.perf_counter() - t0, 2)
        rs = check(spec, sol, mode="safe")
        ro = check(spec, sol, mode="official")
        ns.append(rs["n"])
        ts.append(dt)
        if rs["valid"] and ro["valid"]:
            ok_cnt += 1
        if info.get("core_gain", 0) > 0:
            cw += 1
        print(
            f"[fast {i:02d}/25] {fn}: n={rs['n']} (r5={r5[fn]['n']}, core=+{info.get('core_gain',0)}) "
            f"| t={dt:.2f}s (v29={info.get('v29_wall_s',0):.1f}s, p2={info.get('p2_wall_s',0):.1f}s)",
            flush=True,
        )
    print(
        f"==> [fast_s25] sum_n={sum(ns)} (vs r5=491) | core_wins={cw} | avg_t={sum(ts)/len(ts):.2f}s | max_t={max(ts):.2f}s | valid={ok_cnt}/25",
        flush=True,
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "stability"
    if mode == "stability":
        run_stability()
    elif mode == "oracle6":
        run_oracle6()
    elif mode == "verify_fast":
        run_verify_fast()


if __name__ == "__main__":
    main()
