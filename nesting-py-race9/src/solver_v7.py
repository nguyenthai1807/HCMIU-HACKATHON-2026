"""
solver_v7.py — LỚP 3: v7.2 = lõi C++ NFP chính xác (cpp_core/nfp_solver, Clipper2 MinkowskiSum) + tìm kiếm đa luồng,
rồi (v7.2) Pha 2 lai: giao lời giải NFP cho cpp_core/core_solver (GLS chèn thêm bộ) với thời gian còn lại.

  - Xuất task.json từ ProblemSpec (gap, zone_gap, forbidden_zones, allowed_angles), gọi `nfp_solver` qua subprocess.
  - Dựng lại đỉnh bằng float64 từ (theta, tx, ty), kiểm định bằng checker (mode="safe").
  - Thiếu file thực thi / lỗi / lời giải sai -> chạy solver_v5 với thời gian còn lại (không bao giờ trả lời giải hỏng).
"""
import json
import os
import subprocess
import sys
import tempfile
import time

from .problem import ProblemSpec
from . import solver_v5
from .checker import check
from .solver_v6 import HERE, _task, _from_core, find_core


def find_nfp():
    env = os.environ.get("NESTING_NFP")
    if env and os.path.exists(env):
        return env
    exe = "nfp_solver.exe" if sys.platform.startswith("win") else "nfp_solver"
    for p in (os.path.join(HERE, "cpp_core", "build", exe),
              os.path.join(HERE, "cpp_core", "build", "Release", exe),
              os.path.join(HERE, "cpp_core", exe)):
        if os.path.exists(p):
            return p
    return None


def _core_phase(spec, sol, rep, info, deadline, workers, early_stop):
    """(v7.2) Pha 2: core_solver (GLS) chèn bộ từ lời giải NFP. Chỉ nhận lời giải hợp lệ và tốt hơn (n, rồi WA)."""
    core = find_core()
    remaining = deadline - time.time()
    if rep["n"] >= spec.n_upper or core is None or remaining < 5.0:
        info["core"] = "skip" if core else "missing"
        return sol, rep
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as d:
            tin, tout = os.path.join(d, "task.json"), os.path.join(d, "out.json")
            with open(tin, "w") as f:
                json.dump(_task(spec, sol), f)
            cmd = ([sys.executable, core] if core.endswith(".py") else [core]) + [
                "--input", tin, "--output", tout, "--timeout", f"{remaining:.2f}", "--threads", str(workers)]
            if not early_stop:
                cmd.append("--no-early-stop")
            subprocess.run(cmd, check=True, timeout=remaining + 5, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(tout) as f:
                res2 = json.load(f)
        info["core_stats"] = res2.get("stats", {})
        info["t_core"] = round(time.time() - t0, 2)
        sol2 = _from_core(spec, res2)
        rep2 = check(spec, sol2, mode="safe")
    except Exception as e:
        info["core"] = f"error: {type(e).__name__}"
        return sol, rep
    if rep2["valid"] and (rep2["n"] > rep["n"] or (rep2["n"] == rep["n"] and rep2["WA"] < rep["WA"] - 1e-6)):
        k = rep2["n"] - rep["n"]
        info["core"] = "ok" if k > 0 else "ok-wa"
        if k > 0:
            info["method"] += f" +core(+{k})"
        return sol2, rep2
    info["core"] = "no-gain" if rep2["valid"] else "rejected"
    return sol, rep


def solve(spec, time_limit=110.0, workers=None, early_stop=True, phase1_frac=0.68, use_core=False, **kw):
    # (v7.3) use_core=False mặc định: Pha 2 core_solver 0/8 gain ở v7.2 -> nfp_solver nhận trọn ngân sách
    if not isinstance(spec, ProblemSpec):
        spec = ProblemSpec(spec["raw"])
    workers = workers or os.cpu_count()
    start = time.time()
    exe = find_nfp()
    budget = time_limit - max(2.0, 0.03 * time_limit)            # chừa ghi file + kiểm tra
    deadline = start + budget
    info = {"method": "v7.3 nfp", "n": 0, "n_upper": spec.n_upper, "v7": ""}
    if exe is not None:
        # (v7.2) Pha 1 dùng tối đa ~68% ngân sách (hoặc dừng sớm khi đạt n_upper / đứng yên); còn lại cho Pha 2
        t_nfp = budget - 1.0
        if use_core and find_core() is not None:
            t_nfp = min(t_nfp, phase1_frac * budget)
        with tempfile.TemporaryDirectory() as d:
            tin, tout = os.path.join(d, "task.json"), os.path.join(d, "out.json")
            task = _task(spec, {"placements": []})
            task.pop("init_placements", None)
            with open(tin, "w") as f:
                json.dump(task, f)
            cmd = ([sys.executable, exe] if exe.endswith(".py") else [exe]) + [
                "--input", tin, "--output", tout, "--timeout", f"{t_nfp:.2f}", "--threads", str(workers),
                "--early-stop", "1" if early_stop else "0"]
            try:
                subprocess.run(cmd, check=True, timeout=t_nfp + 6, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                with open(tout) as f:
                    res = json.load(f)
                sol = _from_core(spec, res)
                rep = check(spec, sol, mode="safe")
                info["v7_stats"] = res.get("stats", {})
                if rep["valid"] and rep["n"] > 0:
                    info.update(n=rep["n"], phase1_n=rep["n"], v7="ok", t_phase1=round(time.time() - start, 2))
                    if use_core:
                        sol, rep = _core_phase(spec, sol, rep, info, deadline, workers, early_stop)
                        info["n"] = rep["n"]
                    info["t_total"] = round(time.time() - start, 2)
                    return sol, info
                info["v7"] = "rejected"
            except Exception as e:
                info["v7"] = f"error: {type(e).__name__}"
    else:
        info["v7"] = "missing"
    # lưới an toàn: v5 với thời gian còn lại
    remaining = max(3.0, time_limit - (time.time() - start))
    sol, info5 = solver_v5.solve(spec, time_limit=remaining, workers=workers, **kw)
    return sol, dict(info5, v7=info["v7"], method=info5["method"] + " (fallback v7)")
