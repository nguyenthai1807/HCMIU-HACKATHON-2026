"""Chạy tiếp 2 cấu hình sạch sau khi sửa 2 bug (#6 Bước 2):
  - P5_fast:    patience1=7.5,  p2_budget=34.0, gates=3800/800/0
  - P6_optimal: patience1=10.5, p2_budget=40.0, gates=3800/800/0
Nối kết quả vào outputs/sweep_s25_summary.csv để giữ trọn đường cong 6 điểm Pareto.
"""
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent_sync.sweep_s25 import run_config

NEW_CONFIGS = [
    {
        "label": "P8_sweet",
        "patience1": 9.0,
        "p2_budget": 40.0,
        "p2_gates": (3800.0, 800.0, 0.0),
        "adaptive_patience": True,
    },
]


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
    r2_csv = os.path.join(ROOT, "outputs", "race2_s25_110s", "summary.csv")
    r2_map = {r["file"]: r for r in csv.DictReader(open(r2_csv, encoding="utf-8-sig"))}

    sum_csv = os.path.join(ROOT, "outputs", "sweep_s25_summary.csv")
    summaries = []
    if os.path.exists(sum_csv):
        summaries = list(csv.DictReader(open(sum_csv, encoding="utf-8")))
        summaries = [s for s in summaries if s["label"] != "P8_sweet"]

    for cfg in NEW_CONFIGS:
        s = run_config(cfg, files, r2_map)
        summaries.append(s)
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)


if __name__ == "__main__":
    main()
