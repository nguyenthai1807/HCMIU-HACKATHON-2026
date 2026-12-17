"""
solver_v29.py — LỚP 3: Gọi lõi C++ v29 (cột/cặp/dải + Sparrow overlap-separation đa luồng)
và (tùy chọn) Pha 2 bổ sung bằng core_solver Mức 2 để chèn bộ n+1 khi v29 dừng sớm.

- Không sửa solver.cpp gốc (cpp_core/third_party/v29/solver.cpp).
- Đọc stderr `New best` của v29 để ghi nhận time-to-best và phương pháp thắng.
- Tự kiểm định cả `check(mode="safe")` và `check(mode="official")`; nếu lỗi thì lọc bộ xấu
  hoặc fallback sang solver_v7 / solver_v5 trong thời gian còn lại.
- Bảo đảm tổng thời gian luôn < time_limit (trừ lề an toàn RESERVE_S).
"""
import json
import os
import re
import subprocess
import tempfile
import threading
import time

from .checker import check
from .problem import ProblemSpec
from . import solver_race, solver_v5, solver_v7

RESERVE_S = 5.0
# v29x (Claude): bản sao v29 có cờ --stall=P, dừng khi P giây không có New best. 0 = dùng v29 gốc.
STALL_S = float(os.environ.get("V29_STALL", "15.0"))
RE_NEW_BEST = re.compile(r"\[(\d+(?:\.\d+)?)s\]\s+New best:\s+N=(\d+)/(\d+)\s+\(([^)]+)\)\s+via\s+(\S+)")


def find_v29():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if STALL_S > 0:
        for rel in (("cpp_core", "build", "Release", "v29x.exe"), ("exe_ab", "v29x.exe")):
            p = os.path.join(root, *rel)
            if os.path.isfile(p):
                return p
    for rel in (
        ("cpp_core", "build", "Release", "v29.exe"),
        ("cpp_core", "build", "v29.exe"),
        ("cpp_core", "build", "v29"),
        ("exe_ab", "v29.exe"),
    ):
        p = os.path.join(root, *rel)
        if os.path.isfile(p):
            return p
    return None


def _constrained(raw):
    """v29 dùng SAFE_KERF=1.0015 cố định (gap=1, không vùng cấm, xoay tự do)."""
    if float(raw.get("gap", 1.0)) > 1.0 + 1e-9:
        return True
    if raw.get("forbidden_zones"):
        return True
    for p in raw.get("pieces", []):
        if p.get("rotation_allowed") is False:
            return True
        if p.get("allowed_angles") is not None:
            return True
    return False


def _valid_n(spec, sol):
    if not sol or not sol.get("placements"):
        return -1
    r1 = check(spec, sol, mode="safe")
    if not r1["valid"]:
        return -1
    r2 = check(spec, sol, mode="official")
    return r1["n"] if r2["valid"] else -1


def _strip_bad_sets(spec, sol):
    """Nếu lời giải có vài bộ lỗi, thử bỏ bad_sets và đánh số lại 1..k."""
    if not sol or not sol.get("placements"):
        return None, -1
    cur = sol
    for _ in range(2):
        r1 = check(spec, cur, mode="safe")
        if r1["valid"]:
            r2 = check(spec, cur, mode="official")
            if r2["valid"]:
                return cur, r1["n"]
            return None, -1
        bad = set(r1.get("bad_sets") or [])
        if not bad:
            return None, -1
        keep = sorted({int(pl["set_id"]) for pl in cur["placements"]} - bad)
        if not keep:
            return None, -1
        renum = {s: i + 1 for i, s in enumerate(keep)}
        cur = {
            "placements": [
                {**pl, "set_id": renum[int(pl["set_id"])]}
                for pl in cur["placements"]
                if int(pl["set_id"]) in renum
            ]
        }
    return None, -1


def _run_v29_exe(v29_exe, raw, time_budget, workers, angles=16, step=3.0, stall_s=None, seed=0):
    t0 = time.perf_counter()
    events = []
    sol = None

    def read_err(pipe):
        try:
            for line in pipe:
                m = RE_NEW_BEST.search(line)
                if m:
                    events.append({
                        "t": float(m.group(1)),
                        "n": int(m.group(2)),
                        "n_upper": int(m.group(3)),
                        "util": m.group(4),
                        "via": m.group(5),
                    })
        except Exception:
            pass

    eff_stall = STALL_S if stall_s is None else float(stall_s)
    is_v29x = os.path.basename(v29_exe).lower().startswith("v29x")

    with tempfile.TemporaryDirectory() as d:
        inp = os.path.join(d, "in.json")
        out = os.path.join(d, "out.json")
        with open(inp, "w", encoding="utf-8") as f:
            json.dump(raw, f)

        cmd = [
            v29_exe, inp, out,
            f"--time={max(1.0, float(time_budget)):.2f}",
            f"--angles={int(angles)}",
            f"--step={float(step):.2f}",
            f"--threads={int(workers)}",
        ]
        if is_v29x:
            if eff_stall > 0:
                cmd.append(f"--stall={eff_stall:.1f}")
            if int(seed) > 0:
                cmd.append(f"--seed={int(seed)}")
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            th = threading.Thread(target=read_err, args=(proc.stderr,), daemon=True)
            th.start()
            try:
                proc.wait(timeout=max(5.0, float(time_budget) + 5.0))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            th.join(timeout=0.5)
            if os.path.exists(out):
                with open(out, encoding="utf-8") as f:
                    sol = json.load(f)
        except Exception:
            sol = None

    wall_s = round(time.perf_counter() - t0, 3)
    t_best = None
    best_via = ""
    if events:
        max_ev_n = max(e["n"] for e in events)
        for e in events:
            if e["n"] == max_ev_n:
                t_best = round(e["t"], 3)
                best_via = e["via"]
                break
    return sol, {
        "v29_wall_s": wall_s,
        "t_best": t_best,
        "best_via": best_via,
        "events": events,
    }


def _fallback(spec, remaining, workers, reason):
    if solver_v7.find_nfp() is not None and remaining >= 3.0:
        sol, info = solver_v7.solve(spec, time_limit=remaining, workers=workers)
        if _valid_n(spec, sol) >= 0:
            out_info = dict(info)
            out_info["method"] = f"v29[fallback-v7:{reason}] | {info.get('method', 'v7')}"
            return sol, out_info
    sol, info = solver_v5.solve(spec, time_limit=max(2.0, remaining), workers=workers)
    out_info = dict(info)
    out_info["method"] = f"v29[fallback-v5:{reason}] | {info.get('method', 'v5')}"
    return sol, out_info


def _p3_geom_features(spec):
    """Đặc trưng hình học cho cổng Pha 3 NFP:
    - max_asp: tỉ lệ dài/rộng lớn nhất của các mảnh (nhỏ -> mảnh khối/cục, không phải dải dài)
    - w_bb: tỉ lệ diện tích / hộp bao trung bình theo diện tích (nhỏ -> đa giác lõm/khó xếp cột)
    """
    areas, bbs, aspects = [], [], []
    for p in spec["pieces"]:
        a = float(p["area"])
        q = int(p["qty"])
        verts = p.get("verts")
        if verts is None:
            verts = p.get("vertices")
        if p.get("circle") or p.get("shape") == "circle" or p.get("is_circle") or verts is None or len(verts) == 0:
            bb_f, asp = 0.7853981633974483, 1.0
        else:
            xs = [float(v[0]) for v in verts]
            ys = [float(v[1]) for v in verts]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            bb_f = a / max(1e-9, w * h)
            asp = max(w, h) / max(1e-9, min(w, h))
        for _ in range(q):
            areas.append(a)
            bbs.append(bb_f)
            aspects.append(asp)
    w_bb = sum(a * b for a, b in zip(areas, bbs)) / max(1e-9, sum(areas))
    max_asp = max(aspects) if aspects else 1.0
    return max_asp, w_bb


def _run_phase3_nfp(spec, raw, n_best, n_up, budget_s, workers, patience1=9.0):
    """Pha 3 (#11): chạy Phase 1 của race2 (v7.3 ∥ 2×v10) lấy n_best+1 làm đích;
    nếu v7.3 đạt đúng n_best (layout NFP tự do góc xoay, dễ nén hơn layout cột của v29) và còn >= 20s,
    chạy tiếp core_solver Mức 2 trên layout v7.3 để vắt +1!
    """
    t0 = time.perf_counter()
    nfp_exe = solver_v7.find_nfp()
    v10_exe = solver_race._v10_exe()
    if nfp_exe is None and v10_exe is None:
        return None, n_best, {"p3_wall_s": 0.0, "p3_stop": "no-exe", "p3_winner": ""}
    use_v10 = v10_exe is not None and not _constrained(raw) and workers >= 4
    k10 = min(2, workers // 4) if use_v10 else 0
    w7 = max(1, workers - k10)
    starts = [0] + [max(0, int((0.70 + 0.05 * k) * n_up) - 1) for k in range(max(0, k10 - 1))]

    nfp_budget = min(26.0, max(12.0, float(budget_s) * 0.45))
    sol7, sols10, p1_st = solver_race._run_phase1_coordinated(
        spec, raw, nfp_exe, v10_exe, w7, k10, starts, nfp_budget, n_up,
        patience1=patience1, stop_on_upper=True, v7_internal_early_stop=False,
        stop_target=n_best + 1,
    )
    best_sol, best_n, winner = None, n_best, ""
    cands = []
    n7_raw = -1
    if sol7 is not None:
        pls = sol7.get("placements") or []
        n7_raw = max((int(p.get("set_id", 0)) for p in pls), default=0)
        cands.append((n7_raw, "v7.3", sol7))
    for s in sols10:
        if s is not None:
            pls = s.get("placements") or []
            cands.append((max((int(p.get("set_id", 0)) for p in pls), default=0), "v10", s))
    cands.sort(key=lambda x: x[0], reverse=True)
    for n_raw, tag, s in cands:
        if n_raw <= best_n:
            break
        nv = _valid_n(spec, s)
        if nv > best_n:
            best_sol, best_n, winner = s, nv, tag

    # Nếu NFP chưa trực tiếp > n_best nhưng sol7 đạt đúng n_best -> chạy core_solver trên layout NFP tự do!
    if best_sol is None and sol7 is not None and n7_raw == n_best:
        rem_c = float(budget_s) - (time.perf_counter() - t0)
        if rem_c >= 18.0 and _valid_n(spec, sol7) == n_best:
            sol_c, nc, _ = solver_race._phase2_core(
                spec, sol7, n_best, rem_c, workers,
                p2_budget=min(36.0, rem_c), p2_giveup=0.0,
                p2_gates=(3800.0, 800.0, 0.0), p2_gate0=0.0, seed=1,
            )
            if sol_c is not None and nc > n_best:
                best_sol, best_n, winner = sol_c, nc, "v7.3+core"

    return best_sol, best_n, {
        "p3_wall_s": round(time.perf_counter() - t0, 3),
        "p3_stop": p1_st.get("stop_reason", ""),
        "p3_winner": winner,
    }


def solve(problem, time_limit=110.0, workers=None, angles=16, step=3.0, profile="default",
          stall1=15.0, v29_retry=False, v29_retry_max_t=22.0, stall2=10.0, v29_retry_max_util=0.830,
          phase2=True, p2_budget=36.0, p2_gates=(3800.0, 800.0, 0.0), p2_gate0=0.0,
          p2_min_rem=12.0, p2_min_util=0.760, p2_max_util=0.830, p2_max_next_util=0.880,
          p2_max_v29_s=35.0, p2_retry=True, p2_retry_max_emin=800.0, p2_retry_max_util=0.825,
          soft_max_s=64.0, phase3=True, p3_min_rem=40.0, p3_budget=70.0, p3_max_total_s=98.0,
          p3_patience=9.0, p3_min_gap_up=5, p3_min_util=0.760, p3_max_util=0.840,
          p3_max_asp=6.5, p3_max_w_bb=0.715, v29_time_cap=None, **kw):
    """Giải đề bằng v29x (mặc định cấu hình race7; profile='deep' = race8) + Pha 2 core_solver + Pha 3 NFP có gate hình học chặt."""
    if profile == "deep":
        v29_retry = True
        soft_max_s = max(float(soft_max_s), 95.0)
        p2_max_v29_s = max(float(p2_max_v29_s), 45.0)
    spec = problem if isinstance(problem, ProblemSpec) else ProblemSpec(problem["raw"])
    raw = spec.raw
    workers = workers or os.cpu_count() or 2
    t0 = time.perf_counter()
    n_up = int(spec.L * spec.W // spec.A_set)
    sheet_area = spec.L * spec.W

    v29_exe = find_v29()
    if v29_exe is None:
        return _fallback(spec, max(2.0, float(time_limit) - 2.0), workers, "no-exe")
    if _constrained(raw):
        return _fallback(spec, max(2.0, float(time_limit) - 2.0), workers, "constrained")

    # Chừa lề an toàn để không bao giờ vượt time_limit (kể cả khi cộng thời gian checker + ghi file)
    reserve = RESERVE_S if float(time_limit) >= 20.0 else min(2.0, float(time_limit) * 0.15)
    v29_budget = max(1.0, float(time_limit) - reserve - 2.0)
    if v29_time_cap is not None and v29_time_cap > 0:
        v29_budget = min(v29_budget, float(v29_time_cap))
    eff_stall1 = stall1 if STALL_S > 0 else 0.0

    sol, meta = _run_v29_exe(v29_exe, raw, v29_budget, workers, angles=angles, step=step, stall_s=eff_stall1, seed=0)
    n_best = _valid_n(spec, sol)
    repaired = False
    if n_best < 0 and sol is not None:
        sol_fix, n_fix = _strip_bad_sets(spec, sol)
        if n_fix > 0:
            sol, n_best, repaired = sol_fix, n_fix, True

    if n_best <= 0:
        rem = max(2.0, float(time_limit) - (time.perf_counter() - t0) - 1.5)
        return _fallback(spec, rem, workers, "invalid")

    # Lượt 2 v29x (seed=1, stall ngắn hơn) nếu lượt 1 dừng sớm và chưa sát trần -> giảm dao động đa luồng
    v29_runs = 1
    v29_gain2 = 0
    is_v29x = os.path.basename(v29_exe).lower().startswith("v29x")
    cur_util = (n_best * spec.A_set) / sheet_area
    if (v29_retry and is_v29x and float(time_limit) >= 30.0
            and meta["v29_wall_s"] < float(v29_retry_max_t)
            and n_best < n_up - 1
            and cur_util < float(v29_retry_max_util)):
        rem_r2 = min(float(soft_max_s), float(time_limit) - reserve) - (time.perf_counter() - t0) - 2.0
        if rem_r2 >= 8.0:
            v29_runs = 2
            sol_r2, meta_r2 = _run_v29_exe(
                v29_exe, raw, min(rem_r2, 26.0), workers,
                angles=angles, step=step, stall_s=float(stall2), seed=1,
            )
            meta["v29_wall_s"] = round(meta["v29_wall_s"] + meta_r2["v29_wall_s"], 3)
            # Chỉ gọi checker Python cho lượt 2 nếu raw_n > n_best (tiết kiệm 1-2s/file!)
            pls_r2 = (sol_r2.get("placements") or []) if sol_r2 else []
            n_raw2 = max((int(p.get("set_id", 0)) for p in pls_r2), default=0)
            if n_raw2 > n_best:
                n_r2 = _valid_n(spec, sol_r2)
                if n_r2 < 0:
                    sol_r2, n_r2 = _strip_bad_sets(spec, sol_r2)
                if n_r2 > n_best:
                    v29_gain2 = n_r2 - n_best
                    sol, n_best = sol_r2, n_r2
                    meta["best_via"] = (meta_r2["best_via"] or "v29x-s1") + "(s1)"

    # Pha 2 bổ sung: chỉ chạy khi v29 dừng sớm còn thời gian, chưa chạm trần n_upper,
    # và hiệu suất nằm trong dải thắng [p2_min_util, p2_max_util) & next_util <= p2_max_next_util
    p2_tag = "off"
    p2_meta = {"t_core_success": None, "core_wins": [], "core_slices": [], "p2_wall_s": 0.0}
    core_gain = 0
    core_runs = 0
    if phase2 and n_best < n_up:
        cur_util = (n_best * spec.A_set) / sheet_area
        next_util = ((n_best + 1) * spec.A_set) / sheet_area
        elapsed_now = time.perf_counter() - t0
        hard_rem = float(time_limit) - elapsed_now - reserve
        soft_rem = min(hard_rem, max(0.0, float(soft_max_s) - elapsed_now))
        if cur_util < float(p2_min_util) or cur_util >= float(p2_max_util) or next_util > float(p2_max_next_util):
            p2_tag = "skip-util"
        elif float(p2_max_v29_s) > 0 and meta["v29_wall_s"] > float(p2_max_v29_s):
            p2_tag = "skip-slow"
        elif soft_rem >= float(p2_min_rem):
            core_runs = 1
            sol2, n2, p2_meta = solver_race._phase2_core(
                spec, sol, n_best, soft_rem, workers,
                p2_budget=min(float(p2_budget), soft_rem), p2_giveup=0.0,
                p2_gates=(p2_gates if (p2_budget and p2_budget > 0) else None),
                p2_gate0=(p2_gate0 if (p2_budget and p2_budget > 0) else 0.0),
                seed=1,
            )
            if sol2 is not None and n2 > n_best:
                core_gain = n2 - n_best
                sol, n_best, p2_tag = sol2, n2, f"+{core_gain}"
            else:
                p2_tag = "0"
                # Nếu core=0 nhưng sát đích (emin_area <= p2_retry_max_emin), util trong [76%, 82.5%] và còn >= 25s -> thử lại seed=2!
                slices = p2_meta.get("core_slices") or []
                min_emin = min((s["emin_area"] for s in slices), default=1e18)
                elapsed_after1 = time.perf_counter() - t0
                rem2_hard = float(time_limit) - elapsed_after1 - reserve
                rem2_soft = min(rem2_hard, max(0.0, float(soft_max_s) - elapsed_after1))
                if (p2_retry and cur_util <= float(p2_retry_max_util)
                        and min_emin <= float(p2_retry_max_emin)
                        and rem2_soft >= 18.0 and rem2_hard >= 25.0):
                    core_runs = 2
                    sol2b, n2b, p2_meta2 = solver_race._phase2_core(
                        spec, sol, n_best, rem2_soft, workers,
                        p2_budget=min(float(p2_budget), rem2_soft), p2_giveup=0.0,
                        p2_gates=(p2_gates if (p2_budget and p2_budget > 0) else None),
                        p2_gate0=(p2_gate0 if (p2_budget and p2_budget > 0) else 0.0),
                        seed=2,
                    )
                    p2_meta["p2_wall_s"] = round(p2_meta["p2_wall_s"] + p2_meta2["p2_wall_s"], 3)
                    p2_meta["core_slices"] = slices + (p2_meta2.get("core_slices") or [])
                    if sol2b is not None and n2b > n_best:
                        core_gain = n2b - n_best
                        sol, n_best, p2_tag = sol2b, n2b, f"+{core_gain}(s2)"
                        p2_meta["t_core_success"] = p2_meta2["t_core_success"]
        else:
            p2_tag = "skip-time"

    # Pha 3 (#11): bổ sung bằng NFP (v7.3 ∥ 2×v10) với gate hình học chặt cho đề khó xếp cột
    p3_tag = "off"
    p3_gain = 0
    p3_meta = {"p3_wall_s": 0.0, "p3_stop": "", "p3_winner": ""}
    if phase3 and n_best < n_up and float(time_limit) >= 60.0:
        cur_util = (n_best * spec.A_set) / sheet_area
        gap_up = n_up - n_best
        max_asp, w_bb = _p3_geom_features(spec)
        elapsed_p3 = time.perf_counter() - t0
        p3_cap = min(float(time_limit) - reserve, float(p3_max_total_s))
        rem_p3 = p3_cap - elapsed_p3
        gate_ok = (
            gap_up >= int(p3_min_gap_up)
            and float(p3_min_util) <= cur_util <= float(p3_max_util)
            and max_asp <= float(p3_max_asp)
            and w_bb <= float(p3_max_w_bb)
        )
        if not gate_ok:
            p3_tag = "skip-gate"
        elif rem_p3 < float(p3_min_rem):
            p3_tag = "skip-time"
        else:
            sol3, n3, p3_meta = _run_phase3_nfp(
                spec, raw, n_best, n_up, min(float(p3_budget), rem_p3), workers, patience1=float(p3_patience)
            )
            if sol3 is not None and n3 > n_best:
                p3_gain = n3 - n_best
                sol, n_best = sol3, n3
                p3_tag = f"+{p3_gain}({p3_meta['p3_winner']})"
            else:
                p3_tag = "0"

    t_total = round(time.perf_counter() - t0, 2)
    via = meta["best_via"] or "v29"
    tag = "v29"
    if core_gain > 0:
        tag += "+core"
    if p3_gain > 0:
        tag += "+nfp"
    if repaired:
        tag += "(repaired)"
    info = {
        "method": f"{tag}[a{int(angles)},s{float(step):g}] (v29={n_best - core_gain - p3_gain}, r={v29_runs}, core={p2_tag}, cr={core_runs}, nfp={p3_tag}, via={via})",
        "n": n_best,
        "n_upper": n_up,
        "v29_n": n_best - core_gain - p3_gain,
        "v29_gain2": v29_gain2,
        "core_gain": core_gain,
        "p3_gain": p3_gain,
        "t_best": meta["t_best"],
        "v29_wall_s": meta["v29_wall_s"],
        "p2_wall_s": p2_meta["p2_wall_s"],
        "p3_wall_s": p3_meta["p3_wall_s"],
        "t_core_success": p2_meta["t_core_success"],
        "t_total": t_total,
        "events": meta["events"],
    }
    return sol, info
