"""Nhiệm vụ #9 Phần B: Đo cấu hình v29x (1-2 seed) + core (1-2 seed khi sát đích) trên:
  1. 5 file thua của race6 (205, 234, 235, 246, 248)
  2. 6 file dưới oracle (111, 117, 136, 140, 202, 250)
  3. 25 file mẫu data_s25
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


def load_ref(path):
    return {r["file"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def run_set(label, files, r5, r6):
    print(f"\n=== {label} ({len(files)} files) ===", flush=True)
    ns, n5s, n6s, ts, ok_cnt = [], [], [], [], 0
    for i, fp in enumerate(files, 1):
        fn = os.path.basename(fp)
        spec = load_spec(fp)
        t0 = time.perf_counter()
        sol, info = solver_v29.solve(spec, time_limit=110.0, workers=14)
        dt = round(time.perf_counter() - t0, 2)
        rs = check(spec, sol, mode="safe")
        ro = check(spec, sol, mode="official")
        n_cur = rs["n"]
        n5 = int(r5[fn]["n"])
        n6 = int(r6[fn]["n"])
        ns.append(n_cur)
        n5s.append(n5)
        n6s.append(n6)
        ts.append(dt)
        if rs["valid"] and ro["valid"]:
            ok_cnt += 1
        print(
            f"[{label} {i:02d}/{len(files)}] {fn}: n={n_cur} (r5={n5}, r6={n6}, v29g2=+{info.get('v29_gain2',0)}, core=+{info.get('core_gain',0)}) "
            f"| t={dt:.2f}s (v29={info.get('v29_wall_s',0):.1f}s, p2={info.get('p2_wall_s',0):.1f}s) | {info['method']}",
            flush=True,
        )
    print(
        f"==> [{label}] sum_n={sum(ns)} (vs r5={sum(n5s)}: {sum(ns)-sum(n5s):+d} | vs r6={sum(n6s)}: {sum(ns)-sum(n6s):+d}) "
        f"| avg_t={sum(ts)/len(ts):.2f}s | max_t={max(ts):.2f}s | valid={ok_cnt}/{len(files)}",
        flush=True,
    )


def main():
    r5 = load_ref(os.path.join(ROOT, "outputs", "race5_000_250", "summary.csv"))
    r6 = load_ref(os.path.join(ROOT, "outputs", "race6_000_250", "summary.csv"))
    loss5 = [os.path.join(ROOT, "data_251", f"set_{i:06d}.json") for i in (205, 234, 235, 246, 248)]
    oracle6 = [os.path.join(ROOT, "data_251", f"set_{i:06d}.json") for i in (111, 117, 136, 140, 202, 250)]
    s25 = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
    run_set("loss5_r6", loss5, r5, r6)
    run_set("oracle6", oracle6, r5, r6)
    run_set("s25", s25, r5, r6)


if __name__ == "__main__":
    main()
