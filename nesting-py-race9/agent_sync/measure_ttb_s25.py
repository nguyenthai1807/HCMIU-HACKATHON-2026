"""Bước 1 (#6): Đo time-to-best không cắt sớm (110 s, 14 workers) trên 25 file data_s25.

Xuất:
  - outputs/ttb_s25.csv: file, n_final, t_first_best_v7, t_first_best_v10, t_core_success
  - outputs/ttb_s25_detail.jsonl: toàn bộ timeline (t, n) của v7.3, v10, và các lát emin của core_solver
    để phân tích chính xác đường cong đánh đổi (n vs thời gian) cho Bước 2.
"""
import csv
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import load_spec
from src.checker import check
from src import solver_race
from main import write_and_verify


def main():
    in_dir = os.path.join(ROOT, "data_s25")
    out_dir = os.path.join(ROOT, "outputs", "ttb_s25_runs")
    csv_out = os.path.join(ROOT, "outputs", "ttb_s25.csv")
    jsonl_out = os.path.join(ROOT, "outputs", "ttb_s25_detail.jsonl")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(jsonl_out):
        os.remove(jsonl_out)

    files = sorted(glob.glob(os.path.join(in_dir, "set_*.json")))
    print(f"Đo time-to-best trên {len(files)} file (110s, 14 workers, tắt dừng sớm Pha 1 & Pha 2)...", flush=True)

    rows = []
    sum_n = 0
    for idx, fpath in enumerate(files, 1):
        fname = os.path.basename(fpath)
        t0 = time.perf_counter()
        spec = load_spec(fpath)
        # Tắt dừng sớm (patience1=0, p2_budget=0, stop_on_upper=False, v7_early_stop=False)
        # để ghi nhận trung thực toàn bộ quỹ đạo time-to-best suốt 110 s!
        sol, info = solver_race.solve(
            spec, time_limit=110.0, workers=14,
            patience1=0.0, p2_budget=0.0, stop_on_upper=False, v7_early_stop=False
        )
        out_json = os.path.join(out_dir, fname.replace(".json", ".out.json"))
        reread, rep_safe = write_and_verify(spec, sol, out_json)
        wall = round(time.perf_counter() - t0, 2)
        rep_off = check(spec, reread, mode="official")
        assert rep_safe["valid"] and rep_off["valid"], f"Invalid solution on {fname}"

        ttb = info["ttb"]
        n_final = int(rep_safe["n"])
        sum_n += n_final

        row = {
            "file": fname,
            "n_final": n_final,
            "t_first_best_v7": "" if ttb["t_first_best_v7"] is None else ttb["t_first_best_v7"],
            "t_first_best_v10": "" if ttb["t_first_best_v10"] is None else ttb["t_first_best_v10"],
            "t_core_success": "" if ttb["t_core_success"] is None else ttb["t_core_success"],
        }
        rows.append(row)

        # Ghi incremental CSV và JSONL ngay sau từng file
        with open(csv_out, "w", newline="", encoding="utf-8") as fc:
            w = csv.DictWriter(fc, fieldnames=["file", "n_final", "t_first_best_v7", "t_first_best_v10", "t_core_success"])
            w.writeheader()
            w.writerows(rows)

        detail = dict(ttb, file=fname, wall_s=wall, util_pct=round(100.0 * rep_safe["utilization"], 2),
                      valid_safe=rep_safe["valid"], valid_official=rep_off["valid"], method=info["method"])
        with open(jsonl_out, "a", encoding="utf-8") as fj:
            fj.write(json.dumps(detail, ensure_ascii=False) + "\n")

        print(
            f"[{idx}/{len(files)}] {fname}: n={n_final}/{spec.n_upper} ({100*rep_safe['utilization']:.2f}%) | "
            f"t_v7={row['t_first_best_v7']}s (n7={ttb['v7_n']}) | "
            f"t_v10={row['t_first_best_v10']}s (n10={ttb['v10_n']}) | "
            f"t_core={row['t_core_success']} | wall={wall}s",
            flush=True
        )

    print(f"\nHoàn tất đo TTB 25 file | Tổng n = {sum_n} | CSV: {csv_out}", flush=True)


if __name__ == "__main__":
    main()
