"""Phân tích đặc trưng hình học toàn bộ 251 file để tìm gate chặt cho Pha 3 NFP (Nhiệm vụ #11 Phần A).
So sánh 3 file race2 > race7 (117, 136, 250) với 248 file còn lại.
"""
import csv
import glob
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import load_spec


def convex_hull_area(pts):
    pts = sorted(set((float(x), float(y)) for x, y in pts))
    if len(pts) < 3:
        return 0.0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    a = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def feat_of(fp, r7_row, r2_row):
    spec = load_spec(fp)
    pieces = spec["pieces"]
    n_types = len(pieces)
    pps = sum(p["qty"] for p in pieces)
    areas, ch_ratios, bb_fills, n_verts, aspects = [], [], [], [], []
    n_circles = 0
    for p in pieces:
        a = float(p["area"])
        q = int(p["qty"])
        verts = p.get("verts")
        if verts is None:
            verts = p.get("vertices")
        if p.get("circle") or p.get("shape") == "circle" or p.get("is_circle") or verts is None or len(verts) == 0:
            n_circles += q
            ch_r = 1.0
            bb_f = math.pi / 4.0
            nv = 0
            asp = 1.0
        else:
            verts = [(float(v[0]), float(v[1])) for v in verts]
            nv = len(verts)
            cha = convex_hull_area(verts)
            ch_r = (a / cha) if cha > 1e-9 else 1.0
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            bb_f = a / max(1e-9, w * h)
            asp = max(w, h) / max(1e-9, min(w, h))
        for _ in range(q):
            areas.append(a)
            ch_ratios.append(ch_r)
            bb_fills.append(bb_f)
            n_verts.append(nv)
            aspects.append(asp)
    w_ch = sum(a * c for a, c in zip(areas, ch_ratios)) / sum(areas)
    w_bb = sum(a * b for a, b in zip(areas, bb_fills)) / sum(areas)
    size_ratio = max(areas) / max(1e-9, min(areas))
    cv_area = statistics.pstdev(areas) / statistics.mean(areas) if len(areas) > 1 else 0.0
    return {
        "file": os.path.basename(fp),
        "n7": int(r7_row["n"]),
        "n2": int(r2_row["n"]),
        "n_up": int(r7_row["n_upper"]),
        "util7": float(r7_row["util_pct"]),
        "t7": float(r7_row["time_s"]),
        "types": n_types,
        "pps": pps,
        "w_ch": round(w_ch, 4),
        "min_ch": round(min(ch_ratios), 4),
        "w_bb": round(w_bb, 4),
        "size_ratio": round(size_ratio, 2),
        "cv_area": round(cv_area, 3),
        "max_asp": round(max(aspects), 2),
        "max_v": max(n_verts),
        "circles": n_circles,
        "gap_up": int(r7_row["n_upper"]) - int(r7_row["n"]),
    }


def main():
    r7 = {r["file"]: r for r in csv.DictReader(open(os.path.join(ROOT, "outputs", "race7_000_250", "summary.csv"), encoding="utf-8-sig"))}
    r2 = {r["file"]: r for r in csv.DictReader(open(os.path.join(ROOT, "outputs", "race2_000_250_110s_ALL.csv"), encoding="utf-8-sig"))}
    files = sorted(glob.glob(os.path.join(ROOT, "data_251", "set_*.json")))
    feats = [feat_of(fp, r7[os.path.basename(fp)], r2[os.path.basename(fp)]) for fp in files]

    targets = [f for f in feats if f["n2"] > f["n7"]]
    others = [f for f in feats if f["n2"] <= f["n7"]]
    print(f"Targets (race2 > race7): {len(targets)}")
    for t in targets:
        print(" ", t)

    print("\n--- Feature percentiles (all 251 vs 3 targets) ---")
    for k in ("types", "pps", "util7", "gap_up", "w_ch", "min_ch", "w_bb", "size_ratio", "cv_area", "max_asp", "max_v", "circles", "n_up", "t7"):
        vals = sorted(f[k] for f in feats)
        tvals = [t[k] for t in targets]
        p10, p50, p90 = vals[int(0.1*len(vals))], vals[len(vals)//2], vals[int(0.9*len(vals))]
        print(f"  {k:10s}: targets={tvals} | p10={p10} med={p50} p90={p90}")


if __name__ == "__main__":
    main()
