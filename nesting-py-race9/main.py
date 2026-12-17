#!/usr/bin/env python3
"""
main.py — LỚP 4: Điểm chạy một lệnh.
  JSON đề -> ProblemSpec (Lớp 1) -> solver (Lớp 3, dùng geometry_kernel Lớp 2) -> ghi JSON >= 9 chữ số thập phân
  -> ĐỌC LẠI file vừa ghi và chạy checker -> (tùy chọn) SVG.

  Một file :  python main.py --input data/set_000000.json --output outputs/ --workers 14 --timeout 110 --svg
  Một thư mục: python main.py --input path/to/train --start 0 --end 250 --output outputs/ --timeout 20
              -> outputs/summary.csv
  Solver: --solver v5 (mặc định) | v6 (v5 + lõi C++ cpp_core) | v7 (lõi NFP C++, thử nghiệm) | optimized (bản p4) | auto (portfolio v4+v7) | race (v7.3 ∥ v10, khuyến nghị cho đề lý tưởng) | baseline
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.problem import load_spec as load_problem
from src.checker import check
from src import solver_baseline, solver_optimized, solver_portfolio, solver_race, solver_v5, solver_v6, solver_v7, solver_v29
from src.visualizer import write_svg

DECIMALS = 10   # đề khuyên >= 9 chữ số thập phân


def round_solution(sol):
    out = []
    for pl in sol["placements"]:
        d = {"set_id": int(pl["set_id"]), "piece_id": pl["piece_id"]}
        if "center" in pl:
            d["center"] = [round(float(v), DECIMALS) for v in pl["center"]]
        else:
            d["vertices"] = [[round(float(x), DECIMALS), round(float(y), DECIMALS)] for x, y in pl["vertices"]]
        out.append(d)
    return {"placements": out}


def write_and_verify(problem, sol, out_path):
    """Ghi file, ĐỌC LẠI đúng file đó rồi kiểm tra. Nếu có bộ lỗi: bỏ các bộ đó, đánh số lại, ghi lại."""
    for attempt in range(3):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(round_solution(sol), f, separators=(",", ":"))
        with open(out_path, encoding="utf-8") as f:
            reread = json.load(f)
        rep = check(problem, reread, mode="safe")
        if rep["valid"]:
            return reread, rep
        bad = set(rep["bad_sets"])
        keep = sorted({pl["set_id"] for pl in sol["placements"]} - bad)
        renum = {s: i + 1 for i, s in enumerate(keep)}
        sol = {"placements": [{**pl, "set_id": renum[pl["set_id"]]} for pl in sol["placements"] if pl["set_id"] in renum]}
    return reread, rep


def run_one(in_path, out_dir, svg=True, solver="baseline", workers=None, timeout=20.0, out_file=None, race_kw=None):
    t0 = time.perf_counter()
    problem = load_problem(in_path)
    if solver == "v5":
        sol, info = solver_v5.solve(problem, time_limit=timeout, workers=workers)
    elif solver == "v6":
        sol, info = solver_v6.solve(problem, time_limit=timeout, workers=workers)
    elif solver == "v7":
        sol, info = solver_v7.solve(problem, time_limit=timeout, workers=workers)
    elif solver == "optimized":
        sol, info = solver_optimized.solve(problem, time_limit=timeout, workers=workers)
    elif solver == "auto":
        sol, info = solver_portfolio.solve(problem, time_limit=timeout, workers=workers)
    elif solver == "race":
        sol, info = solver_race.solve(problem, time_limit=timeout, workers=workers, **(race_kw or {}))
    elif solver == "v29":
        sol, info = solver_v29.solve(problem, time_limit=timeout, workers=workers, **(race_kw or {}))
    else:
        sol, info = solver_baseline.solve(problem)
    name = os.path.splitext(os.path.basename(in_path))[0]
    out_path = out_file or os.path.join(out_dir, f"{name}.out.json")
    reread, rep = write_and_verify(problem, sol, out_path)
    elapsed = time.perf_counter() - t0          # thời gian giải + ghi + tự kiểm tra
    official = check(problem, reread, mode="official")
    if svg:
        write_svg(problem, reread, os.path.join(out_dir, f"{name}.svg"),
                  title=f"{name}  n={rep['n']}/{info['n_upper']}  dùng vải {100 * rep['utilization']:.2f}%")
    return {
        "file": os.path.basename(in_path),
        "types": len(problem["pieces"]),
        "pieces_per_set": sum(p["qty"] for p in problem["pieces"]),
        "n": rep["n"], "n_upper": info["n_upper"],
        "WA_mm2": round(rep["WA"], 2), "util_pct": round(100 * rep["utilization"], 2),
        "min_gap_mm": round(rep["min_gap"], 4) if rep["min_gap"] != float("inf") else "",
        "time_s": round(elapsed, 2),
        "valid_safe": rep["valid"], "valid_official": official["valid"],
        "method": info["method"], "errors": " | ".join(rep["errors"][:3]),
    }


def main():
    ap = argparse.ArgumentParser(description="Xếp rập lên vải: JSON đề -> JSON lời giải đã tự kiểm định")
    ap.add_argument("input_pos", nargs="?", help="(cách cũ) một file set_XXXXXX.json")
    ap.add_argument("--input", help="file đề .json hoặc thư mục chứa set_*.json")
    ap.add_argument("--batch", help="(cách cũ) thư mục chứa set_*.json")
    ap.add_argument("--output", "--out", dest="output", default="outputs",
                    help="thư mục kết quả (hoặc đường dẫn file .json khi chạy một file)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=999, help="chỉ số cuối (bao gồm)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=float, default=110.0, help="giây cho mỗi file (thi: 110, benchmark nhanh: 20)")
    ap.add_argument("--svg", action="store_true", help="xuất thêm ảnh SVG")
    ap.add_argument("--no-svg", action="store_true", help="(giữ cho tương thích; mặc định đã không xuất SVG)")
    ap.add_argument("--solver", choices=["v5", "v6", "v7", "v29", "optimized", "auto", "race", "baseline"], default="v5")
    ap.add_argument("--patience1", type=float, default=None, help="(race) số giây không cải thiện để dừng sớm Pha 1")
    ap.add_argument("--p2-budget", type=float, default=None, help="(race/v29) ngân sách giây cho mỗi lượt thử n+1 ở Pha 2")
    ap.add_argument("--p2-giveup", type=float, default=None, help="(race) ngưỡng emin (mm²) bỏ cuộc sớm ở 55%% p2_budget")
    ap.add_argument("--p1-frac", type=float, default=None, help="(race) tỉ lệ trần thời gian Pha 1")
    ap.add_argument("--angles", type=int, default=None, help="(v29) số góc xoay (mặc định 16)")
    ap.add_argument("--step", type=float, default=None, help="(v29) bước lưới raster mm (mặc định 3.0)")
    ap.add_argument("--phase2", action="store_true", help="(v29) bật Pha 2 core_solver chèn n+1 sau v29")
    ap.add_argument("--no-phase2", action="store_true", help="(v29/race) tắt Pha 2 core_solver")
    ap.add_argument("--no-phase3", action="store_true", help="(v29) tắt Pha 3 NFP bổ sung")
    ap.add_argument("--profile", choices=["default", "deep"], default=None, help="(v29) default=race7 | deep=race8")
    ap.add_argument("--warmup", action="store_true", help="biên dịch trước các hàm numba (chạy 1 lần sau khi cài)")
    a = ap.parse_args()
    svg = a.svg and not a.no_svg
    src = a.input or a.input_pos or a.batch
    race_kw = {}
    if a.patience1 is not None:
        race_kw["patience1"] = a.patience1
    if a.p2_budget is not None:
        race_kw["p2_budget"] = a.p2_budget
    if a.p2_giveup is not None:
        race_kw["p2_giveup"] = a.p2_giveup
    if a.p1_frac is not None:
        race_kw["p1_frac"] = a.p1_frac
    if a.angles is not None:
        race_kw["angles"] = a.angles
    if a.step is not None:
        race_kw["step"] = a.step
    if a.phase2:
        race_kw["phase2"] = True
    elif a.no_phase2:
        race_kw["phase2"] = False
    if a.no_phase3:
        race_kw["phase3"] = False
    if a.profile is not None:
        race_kw["profile"] = a.profile

    if a.warmup:
        here = os.path.dirname(os.path.abspath(__file__))
        t = time.perf_counter()
        solver_v5.solve(load_problem(os.path.join(here, "data", "set_000000.json")), time_limit=6, workers=1)
        print(f"Đã biên dịch numba vào cache trong {time.perf_counter() - t:.1f}s")
        return
    if not src:
        ap.error("cần --input <file .json | thư mục>")

    if os.path.isfile(src):
        out_file = a.output if a.output.endswith(".json") else None
        out_dir = os.path.dirname(out_file) if out_file else a.output
        os.makedirs(out_dir or ".", exist_ok=True)
        r = run_one(src, out_dir or ".", svg=svg, solver=a.solver, workers=a.workers, timeout=a.timeout,
                    out_file=out_file, race_kw=race_kw)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        sys.exit(0 if r["valid_safe"] else 1)

    os.makedirs(a.output, exist_ok=True)
    files = [os.path.join(src, f"set_{i:06d}.json") for i in range(a.start, a.end + 1)]
    files = [f for f in files if os.path.exists(f)]
    print(f"Chạy {len(files)} file, solver={a.solver}, {a.workers} tiến trình, {a.timeout}s/file...", flush=True)
    rows, t0 = [], time.perf_counter()

    def report(k, r):
        rows.append(r)
        print(f"[{k}/{len(files)}] {r['file']}: n={r['n']}/{r['n_upper']} "
              f"{r['util_pct']}% {r['time_s']}s {'OK' if r['valid_safe'] else 'LỖI'}", flush=True)

    if a.solver in ("optimized", "v5", "v6", "v7", "v29", "auto", "race"):
        # mỗi file dùng TẤT CẢ tiến trình bên trong solver -> chạy lần lượt từng file
        for k, f in enumerate(files, 1):
            report(k, run_one(f, a.output, svg, a.solver, a.workers, a.timeout, race_kw=race_kw))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(run_one, f, a.output, svg): f for f in files}
            for k, fu in enumerate(as_completed(futs), 1):
                report(k, fu.result())
    rows.sort(key=lambda r: r["file"])
    csv_path = os.path.join(a.output, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    ok = sum(r["valid_safe"] for r in rows)
    print(f"\nXong {len(rows)} file trong {time.perf_counter() - t0:.1f}s | hợp lệ {ok}/{len(rows)} | "
          f"tổng n = {sum(r['n'] for r in rows)} / {sum(r['n_upper'] for r in rows)} | "
          f"dùng vải TB {sum(r['util_pct'] for r in rows) / len(rows):.2f}% | "
          f"tổng WA = {sum(r['WA_mm2'] for r in rows):.1f} mm² | CSV: {csv_path}")


if __name__ == "__main__":
    main()
