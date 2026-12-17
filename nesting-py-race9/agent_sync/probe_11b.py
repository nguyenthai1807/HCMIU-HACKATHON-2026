"""Nhiệm vụ #11 Phần B: Đo Pha 3 NFP (gate hình học chặt) trên:
  1. 3 file race2 > race7: 117, 136, 250
  2. 20 file ngẫu nhiên (seed=42) mà race7 đã bằng oracle (để đo chi phí thời gian khi không thắng)
Lưu vào outputs/probe_11b_p3.csv.
"""
import csv
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import load_spec
from src.checker import check
from src import solver_v29


def load_ref(path):
    return {r["file"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def main():
    r2 = load_ref(os.path.join(ROOT, "outputs", "race2_000_250_110s_ALL.csv"))
    r5 = load_ref(os.path.join(ROOT, "outputs", "race5_000_250", "summary.csv"))
    r7 = load_ref(os.path.join(ROOT, "outputs", "race7_000_250", "summary.csv"))
    v29_raw = csv.DictReader(open(os.path.join(ROOT, "outputs", "v29_000_250", "summary.csv"), encoding="utf-8-sig"))
    v29 = {(r["file"] + ".json" if not r["file"].endswith(".json") else r["file"]): r for r in v29_raw}

    targets = ["set_000117.json", "set_000136.json", "set_000250.json"]
    oracle_ties = []
    for fn in sorted(r7):
        if fn in targets:
            continue
        orc = max(int(r2[fn]["n"]), int(r5[fn]["n"]), int(r7[fn]["n"]), int(v29[fn]["n"]))
        if int(r7[fn]["n"]) == orc:
            oracle_ties.append(fn)
    rng = random.Random(42)
    rand20 = sorted(rng.sample(oracle_ties, 20))

    rows = []
    for grp, fns in (("target3", targets), ("rand20_oracle", rand20)):
        print(f"\n=== {grp} ({len(fns)} files) ===", flush=True)
        ns, n7s, ts, t7s, p3_cnt, p3_wins, ok_cnt = [], [], [], [], 0, 0, 0
        for i, fn in enumerate(fns, 1):
            spec = load_spec(os.path.join(ROOT, "data_251", fn))
            t0 = time.perf_counter()
            sol, info = solver_v29.solve(spec, time_limit=110.0, workers=14)
            dt = round(time.perf_counter() - t0, 2)
            rs = check(spec, sol, mode="safe")
            ro = check(spec, sol, mode="official")
            n_cur = rs["n"]
            n7 = int(r7[fn]["n"])
            t7 = float(r7[fn]["time_s"])
            p3_s = float(info.get("p3_wall_s", 0.0))
            if p3_s > 0:
                p3_cnt += 1
            if info.get("p3_gain", 0) > 0:
                p3_wins += 1
            if rs["valid"] and ro["valid"]:
                ok_cnt += 1
            ns.append(n_cur); n7s.append(n7); ts.append(dt); t7s.append(t7)
            rows.append({
                "group": grp, "file": fn, "n": n_cur, "n_r7": n7, "n_r2": int(r2[fn]["n"]),
                "p3_gain": info.get("p3_gain", 0), "time_s": dt, "t_r7": t7,
                "v29_s": info.get("v29_wall_s", 0.0), "p2_s": info.get("p2_wall_s", 0.0),
                "p3_s": p3_s, "ok": rs["valid"] and ro["valid"], "method": info["method"],
            })
            print(
                f"[{grp} {i:02d}/{len(fns)}] {fn}: n={n_cur} (r7={n7}, r2={r2[fn]['n']}, p3=+{info.get('p3_gain',0)}) "
                f"| t={dt:.2f}s (r7={t7:.2f}s, p3={p3_s:.1f}s) | {info['method']}",
                flush=True,
            )
        print(
            f"==> [{grp}] sum_n={sum(ns)} (vs r7={sum(n7s)}: {sum(ns)-sum(n7s):+d}) "
            f"| p3_triggered={p3_cnt}/{len(fns)} (wins={p3_wins}) "
            f"| avg_t={sum(ts)/len(ts):.2f}s (vs r7={sum(t7s)/len(t7s):.2f}s, diff={sum(ts)/len(ts)-sum(t7s)/len(t7s):+.2f}s) "
            f"| max_t={max(ts):.2f}s | ok={ok_cnt}/{len(fns)}",
            flush=True,
        )

    out_csv = os.path.join(ROOT, "outputs", "probe_11b_p3.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
