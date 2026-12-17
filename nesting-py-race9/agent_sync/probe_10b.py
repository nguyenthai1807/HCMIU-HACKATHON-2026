"""Nhiệm vụ #10 Phần B: Thử 2 lần trên 10 file hay dao động:
  016, 031, 110, 145, 204, 205, 234, 235, 246, 248.
Báo n min/max và thời gian, lưu vào outputs/probe_10b_fluct10.csv.
"""
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import load_spec
from src.checker import check
from src import solver_v29

IDS = [16, 31, 110, 145, 204, 205, 234, 235, 246, 248]


def load_ref(path):
    return {r["file"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def main():
    r5 = load_ref(os.path.join(ROOT, "outputs", "race5_000_250", "summary.csv"))
    r7 = load_ref(os.path.join(ROOT, "outputs", "race7_000_250", "summary.csv"))

    rows = []
    t_all = time.perf_counter()
    for i, idx in enumerate(IDS, 1):
        fn = f"set_{idx:06d}.json"
        spec = load_spec(os.path.join(ROOT, "data_251", fn))
        res_pair = []
        for k in (1, 2):
            t0 = time.perf_counter()
            sol, info = solver_v29.solve(spec, time_limit=110.0, workers=14)
            dt = round(time.perf_counter() - t0, 2)
            rs = check(spec, sol, mode="safe")
            ro = check(spec, sol, mode="official")
            res_pair.append((rs["n"], dt, rs["valid"] and ro["valid"], info["method"], info.get("v29_gain2", 0), info.get("core_gain", 0)))
            print(
                f"[{i:02d}/10 #{k}] {fn}: n={rs['n']} (r5={r5[fn]['n']}, r7={r7[fn]['n']}) "
                f"| t={dt:.2f}s | ok={rs['valid'] and ro['valid']} | {info['method']}",
                flush=True,
            )
        n1, t1, ok1, m1, g1, c1 = res_pair[0]
        n2, t2, ok2, m2, g2, c2 = res_pair[1]
        rows.append({
            "file": fn,
            "n_r5": int(r5[fn]["n"]),
            "n_r7": int(r7[fn]["n"]),
            "n_run1": n1,
            "n_run2": n2,
            "n_min": min(n1, n2),
            "n_max": max(n1, n2),
            "t_run1": t1,
            "t_run2": t2,
            "ok": ok1 and ok2,
            "method1": m1,
            "method2": m2,
        })

    out_csv = os.path.join(ROOT, "outputs", "probe_10b_fluct10.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    s_r5 = sum(r["n_r5"] for r in rows)
    s_r7 = sum(r["n_r7"] for r in rows)
    s1 = sum(r["n_run1"] for r in rows)
    s2 = sum(r["n_run2"] for r in rows)
    s_min = sum(r["n_min"] for r in rows)
    s_max = sum(r["n_max"] for r in rows)
    ts = [r["t_run1"] for r in rows] + [r["t_run2"] for r in rows]
    print(
        f"\n==> [10 FLUCT FILES x2] sum_n: run1={s1}, run2={s2}, min={s_min}, max={s_max} "
        f"(vs r5={s_r5}, r7={s_r7}) | avg_t={sum(ts)/len(ts):.2f}s | max_t={max(ts):.2f}s | wall={time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
