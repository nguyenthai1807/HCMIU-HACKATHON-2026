"""Bước 2 (#6): Quét các bộ tham số dừng sớm trên 25 file data_s25 (14 workers, trần 110 s)
để dựng đường cong đánh đổi (tổng n vs thời gian TB) và chọn cấu hình tốt nhất cho 251 file.

Ghi kết quả tổng hợp vào outputs/sweep_s25_summary.csv và chi tiết từng cấu hình vào outputs/sweep_s25_<label>/summary.csv.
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

CONFIGS = [
    {
        "label": "P1_aggressive",
        "patience1": 5.5,
        "p2_budget": 24.0,
        "p2_gates": (5000.0, 2200.0, 400.0),
        "adaptive_patience": True,
    },
    {
        "label": "P2_fast",
        "patience1": 8.5,
        "p2_budget": 34.0,
        "p2_gates": (6000.0, 2600.0, 550.0),
        "adaptive_patience": True,
    },
    {
        "label": "P3_balanced",
        "patience1": 11.0,
        "p2_budget": 42.0,
        "p2_gates": (7000.0, 3000.0, 650.0),
        "adaptive_patience": True,
    },
    {
        "label": "P4_thorough",
        "patience1": 15.0,
        "p2_budget": 48.0,
        "p2_gates": (8500.0, 3600.0, 800.0),
        "adaptive_patience": True,
    },
]


def run_config(cfg, files, r2_map):
    lbl = cfg["label"]
    out_dir = os.path.join(ROOT, "outputs", f"sweep_s25_{lbl}")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t_cfg_0 = time.perf_counter()

    for idx, fpath in enumerate(files, 1):
        fname = os.path.basename(fpath)
        t0 = time.perf_counter()
        spec = load_spec(fpath)
        sol, info = solver_race.solve(
            spec,
            time_limit=110.0,
            workers=14,
            patience1=cfg["patience1"],
            p2_budget=cfg["p2_budget"],
            p2_gates=cfg["p2_gates"],
            adaptive_patience=cfg["adaptive_patience"],
            log_ttb=False,
        )
        out_json = os.path.join(out_dir, fname.replace(".json", ".out.json"))
        reread, rep_safe = write_and_verify(spec, sol, out_json)
        wall = round(time.perf_counter() - t0, 2)
        rep_off = check(spec, reread, mode="official")
        valid = bool(rep_safe["valid"] and rep_off["valid"])
        assert valid, f"[{lbl}] Invalid solution on {fname}!"
        assert wall <= 110.0, f"[{lbl}] Exceeded 110s on {fname}: {wall}s!"

        ttb = info["ttb"]
        rows.append({
            "file": fname,
            "n": int(rep_safe["n"]),
            "n_race2": int(r2_map[fname]["n"]),
            "n_upper": spec.n_upper,
            "util_pct": round(100.0 * rep_safe["utilization"], 2),
            "time_s": wall,
            "p1_s": ttb["p1_wall_s"],
            "p2_s": ttb["p2_wall_s"],
            "p1_stop": ttb["p1_stop_reason"],
            "valid_safe": rep_safe["valid"],
            "valid_official": rep_off["valid"],
            "method": info["method"],
        })

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sum_n = sum(r["n"] for r in rows)
    avg_u = round(sum(r["util_pct"] for r in rows) / len(rows), 2)
    avg_t = round(sum(r["time_s"] for r in rows) / len(rows), 2)
    max_t = round(max(r["time_s"] for r in rows), 2)
    wins = sum(1 for r in rows if r["n"] > r["n_race2"])
    ties = sum(1 for r in rows if r["n"] == r["n_race2"])
    losses = sum(1 for r in rows if r["n"] < r["n_race2"])
    wall_cfg = round(time.perf_counter() - t_cfg_0, 1)

    summary = {
        "label": lbl,
        "patience1": cfg["patience1"],
        "p2_budget": cfg["p2_budget"],
        "p2_gates": f"{int(cfg['p2_gates'][0])}/{int(cfg['p2_gates'][1])}/{int(cfg['p2_gates'][2])}",
        "sum_n": sum_n,
        "diff_vs_484": sum_n - 484,
        "util_avg_pct": avg_u,
        "time_avg_s": avg_t,
        "time_max_s": max_t,
        "vs_race2_win_tie_lose": f"{wins}/{ties}/{losses}",
        "valid": f"{len(rows)}/{len(rows)}",
        "sweep_wall_s": wall_cfg,
    }
    print(
        f"[{lbl}] sum_n={sum_n} (vs 484: {sum_n-484:+d}, W/T/L={wins}/{ties}/{losses}) | "
        f"util={avg_u:.2f}% | avg_t={avg_t:.2f}s (max={max_t:.2f}s) | wall={wall_cfg}s",
        flush=True,
    )
    return summary


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
    r2_csv = os.path.join(ROOT, "outputs", "race2_s25_110s", "summary.csv")
    r2_map = {r["file"]: r for r in csv.DictReader(open(r2_csv, encoding="utf-8-sig"))}

    sum_csv = os.path.join(ROOT, "outputs", "sweep_s25_summary.csv")
    summaries = []
    for cfg in CONFIGS:
        s = run_config(cfg, files, r2_map)
        summaries.append(s)
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)


if __name__ == "__main__":
    main()
