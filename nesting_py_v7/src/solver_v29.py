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


def _run_v29_exe(v29_exe, raw, time_budget, workers, angles=16, step=3.0):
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
        if STALL_S > 0 and os.path.basename(v29_exe).lower().startswith("v29x"):
            cmd.append(f"--stall={STALL_S:.1f}")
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


def solve(problem, time_limit=110.0, workers=None, angles=16, step=3.0,
          phase2=True, p2_budget=35.0, p2_gates=(3800.0, 800.0, 0.0), p2_gate0=6000.0,
          p2_min_rem=12.0, p2_min_util=0.760, p2_max_util=0.835, p2_max_next_util=0.880,
          p2_max_v29_s=42.0, v29_time_cap=None, **kw):
    """Giải đề bằng v29 (cột/cặp/dải + Sparrow) và tùy chọn Pha 2 core_solver Mức 2."""
    spec = problem if isinstance(problem, ProblemSpec) else ProblemSpec(problem["raw"])
    raw = spec.raw
    workers = workers or os.cpu_count() or 2
    t0 = time.perf_counter()
    n_up = int(spec.L * spec.W // spec.A_set)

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

    sol, meta = _run_v29_exe(v29_exe, raw, v29_budget, workers, angles=angles, step=step)
    n_best = _valid_n(spec, sol)
    repaired = False
    if n_best < 0 and sol is not None:
        sol_fix, n_fix = _strip_bad_sets(spec, sol)
        if n_fix > 0:
            sol, n_best, repaired = sol_fix, n_fix, True

    if n_best <= 0:
        rem = max(2.0, float(time_limit) - (time.perf_counter() - t0) - 1.5)
        return _fallback(spec, rem, workers, "invalid")

    # Pha 2 bổ sung: chỉ chạy khi v29 dừng sớm còn thời gian, chưa chạm trần n_upper,
    # và hiệu suất còn dư địa (util < p2_max_util & next_util <= p2_max_next_util) để giữ TB <= 25s
    p2_tag = "off"
    p2_meta = {"t_core_success": None, "core_wins": [], "core_slices": [], "p2_wall_s": 0.0}
    core_gain = 0
    if phase2 and n_best < n_up:
        sheet_area = spec.L * spec.W
        cur_util = (n_best * spec.A_set) / sheet_area
        next_util = ((n_best + 1) * spec.A_set) / sheet_area
        remaining = float(time_limit) - (time.perf_counter() - t0) - reserve
        if cur_util < float(p2_min_util) or cur_util >= float(p2_max_util) or next_util > float(p2_max_next_util):
            p2_tag = "skip-util"
        elif float(p2_max_v29_s) > 0 and meta["v29_wall_s"] > float(p2_max_v29_s):
            p2_tag = "skip-slow"
        elif remaining >= float(p2_min_rem):
            sol2, n2, p2_meta = solver_race._phase2_core(
                spec, sol, n_best, remaining, workers,
                p2_budget=p2_budget, p2_giveup=0.0,
                p2_gates=(p2_gates if (p2_budget and p2_budget > 0) else None),
                p2_gate0=(p2_gate0 if (p2_budget and p2_budget > 0) else 0.0),
            )
            if sol2 is not None and n2 > n_best:
                core_gain = n2 - n_best
                sol, n_best, p2_tag = sol2, n2, f"+{core_gain}"
            else:
                p2_tag = "0"
        else:
            p2_tag = "skip-time"

    t_total = round(time.perf_counter() - t0, 2)
    via = meta["best_via"] or "v29"
    tag = "v29+core" if core_gain > 0 else "v29"
    if repaired:
        tag += "(repaired)"
    info = {
        "method": f"{tag}[a{int(angles)},s{float(step):g}] (v29={n_best - core_gain}, core={p2_tag}, via={via})",
        "n": n_best,
        "n_upper": n_up,
        "v29_n": n_best - core_gain,
        "core_gain": core_gain,
        "t_best": meta["t_best"],
        "v29_wall_s": meta["v29_wall_s"],
        "p2_wall_s": p2_meta["p2_wall_s"],
        "t_core_success": p2_meta["t_core_success"],
        "t_total": t_total,
        "events": meta["events"],
    }
    return sol, info
