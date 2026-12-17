"""Nhiệm vụ #7 Bước 3: Quét nhanh --angles (16/24/36) x --step (3.0/2.5) cho v29 trên data_s25.
Lưu bảng tổng hợp vào outputs/sweep_v29_s25_summary.csv.
"""
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent_sync.probe_v29_p2 import run_batch

GRID = [
    (16, 2.5),
    (24, 3.0),
    (24, 2.5),
    (36, 3.0),
    (36, 2.5),
]


def summarize(label, angles, step, rows):
    sum_n = sum(int(r["n"]) for r in rows)
    sum_ref = sum(int(r["n_v29_ref"]) for r in rows if int(r["n_v29_ref"]) >= 0)
    avg_u = sum(float(r["util_pct"]) for r in rows) / len(rows)
    avg_t = sum(float(r["time_s"]) for r in rows) / len(rows)
    max_t = max(float(r["time_s"]) for r in rows)
    ok = sum(1 for r in rows if str(r["valid_safe"]) == "True" and str(r["valid_official"]) == "True")
    w = sum(1 for r in rows if int(r["n"]) > int(r["n_v29_ref"]))
    t = sum(1 for r in rows if int(r["n"]) == int(r["n_v29_ref"]))
    l = sum(1 for r in rows if int(r["n"]) < int(r["n_v29_ref"]))
    return {
        "label": label,
        "angles": angles,
        "step": step,
        "sum_n": sum_n,
        "diff_vs_490": sum_n - sum_ref,
        "util_avg_pct": round(avg_u, 2),
        "time_avg_s": round(avg_t, 2),
        "time_max_s": round(max_t, 2),
        "vs_v29ref_wtl": f"{w}/{t}/{l}",
        "valid": f"{ok}/{len(rows)}",
    }


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data_s25", "set_*.json")))
    summaries = []

    # Nạp mốc (16, 3.0) đã chạy ở probe_v29_base_s25
    base_csv = os.path.join(ROOT, "outputs", "probe_v29_base_s25", "summary.csv")
    if os.path.exists(base_csv):
        base_rows = list(csv.DictReader(open(base_csv, encoding="utf-8")))
        summaries.append(summarize("a16_s3.0", 16, 3.0, base_rows))

    sum_csv = os.path.join(ROOT, "outputs", "sweep_v29_s25_summary.csv")
    for ang, st in GRID:
        lbl = f"a{ang}_s{st:.1f}"
        rows = run_batch(f"v29_{lbl}_s25", files, phase2=False, angles=ang, step=st, workers=14, timeout=110.0)
        summaries.append(summarize(lbl, ang, st, rows))
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)

    print("\n=== SWEEP v29 PARAMS (data_s25) ===", flush=True)
    for s in summaries:
        print(s, flush=True)


if __name__ == "__main__":
    main()
