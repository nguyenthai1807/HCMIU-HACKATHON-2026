"""Chạy song song v7.3 (nfp_solver, nhiều luồng) và v10 (bạn cùng nhóm, 1 luồng/tiến trình) trên mỗi file,
tổng thời gian <= ~2 phút/file; giữ lời giải hợp lệ (safe + official) có n lớn hơn.

python agent_sync/race_v10.py --input data_251 --files 0,10,20 --output outputs/race_v10 --budget 110 --v7-workers 12
"""
import argparse, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.problem import ProblemSpec          # noqa: E402
from src.checker import check                # noqa: E402
from src import solver_v7                    # noqa: E402

V10 = os.path.join(ROOT, "exe_ab", "v10.exe")


def run_v10(inp, out, start_n, budget):
    t = time.perf_counter()
    r = subprocess.run([V10, inp, out, str(start_n), str(budget)], capture_output=True, text=True)
    return r.stdout.strip(), time.perf_counter() - t


def valid_n(spec, sol):
    a, b = check(spec, sol, mode="safe"), check(spec, sol, mode="official")
    return (a["n"] if a["valid"] and b["valid"] else -1), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data_251")
    ap.add_argument("--files", required=True, help="danh sách chỉ số, vd 0,10,20")
    ap.add_argument("--output", default="outputs/race_v10")
    ap.add_argument("--budget", type=float, default=110.0)
    ap.add_argument("--v7-workers", type=int, default=12)
    ap.add_argument("--v10-n", type=int, default=2, help="số tiến trình v10 (mỗi cái 1 luồng, start_n khác nhau -> seed khác)")
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)
    rows = []
    for i in [int(x) for x in a.files.split(",")]:
        name = f"set_{i:06d}.json"
        inp = os.path.join(ROOT, a.input, name)
        raw = json.load(open(inp, encoding="utf-8"))
        spec = ProblemSpec(raw)
        n_up = int(spec.L * spec.W // spec.A_set)
        t0 = time.perf_counter()
        outs = [os.path.join(a.output, f"v10_{k}_{name}") for k in range(a.v10_n)]
        for o in outs:
            if os.path.exists(o):
                os.remove(o)
        with ThreadPoolExecutor(a.v10_n + 1) as ex:
            # v10 #0: leo từ 1 bộ; v10 #1: bắt đầu thử từ ~75% n_upper (nhảy cóc, tiết kiệm thời gian)
            up = n_up or 30
            # v10 không hỗ trợ vùng cấm / góc giới hạn / khe khác 1 mm -> đề có ràng buộc thì chỉ chạy v7.3 (đủ luồng)
            constrained = bool(raw.get("forbidden_zones")) or float(raw.get("gap", 1.0)) != 1.0 or \
                any(p.get("allowed_angles") for p in raw["pieces"])
            starts = [0] + [max(0, int((0.66 + 0.04 * k) * up) - 1) for k in range(a.v10_n - 1)]
            f10 = [] if constrained else [ex.submit(run_v10, inp, outs[k], starts[k], a.budget) for k in range(a.v10_n)]
            w7 = a.v7_workers + (a.v10_n if constrained else 0)
            f7 = ex.submit(solver_v7.solve, spec, time_limit=a.budget, workers=w7)
            sol7, info7 = f7.result()
            r10 = [f.result() for f in f10]
        wall = time.perf_counter() - t0
        n7, rep7 = valid_n(spec, sol7)
        n10, sol10 = -1, None
        for o in outs:
            if os.path.exists(o):
                s = json.load(open(o))
                n, _ = valid_n(spec, s)
                if n > n10:
                    n10, sol10 = n, s
        best = "v10" if n10 > n7 else "v7.3"
        bsol = sol10 if best == "v10" else sol7
        json.dump(bsol, open(os.path.join(a.output, name.replace(".json", ".out.json")), "w"))
        nb = max(n7, n10)
        util = 100.0 * nb * spec.A_set / (spec.L * spec.W) if nb > 0 else 0.0
        row = dict(file=name, n_upper=up, n_v73=n7, n_v10=n10, n_best=nb, winner=best if n10 != n7 else "tie",
                   util_best=round(util, 2), wall_s=round(wall, 1), v10_log=" || ".join(x[0] for x in r10))
        rows.append(row)
        print(f"{name}: v7.3={n7} v10={n10} -> {nb} ({util:.2f}%) {wall:.1f}s", flush=True)
        with open(os.path.join(a.output, "race.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"util TB {sum(r['util_best'] for r in rows)/len(rows):.2f}% | v10 thắng "
          f"{sum(r['winner']=='v10' for r in rows)} | v7.3 thắng {sum(r['winner']=='v7.3' for r in rows)} | "
          f"hòa {sum(r['winner']=='tie' for r in rows)} | wall max {max(r['wall_s'] for r in rows)}s")


if __name__ == "__main__":
    main()
