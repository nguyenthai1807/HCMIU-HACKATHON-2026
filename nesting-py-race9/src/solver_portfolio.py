"""
solver_portfolio.py — LỚP 3: Portfolio solver (`--solver auto`).

Chạy song song `solver_optimized` (v4) và `solver_v7` (v7.3 NFP C++) trên cùng đề,
chia đôi workers (mặc định 7 + 7 cho 14 workers), mỗi bên nhận `time_limit = timeout - 1.5s`.
Chọn lời giải hợp lệ (qua cả `check(..., mode="safe")` và `mode="official"`) có `n` lớn nhất
(hòa -> ưu tiên v4). Nếu cả hai đều lỗi/không hợp lệ -> fallback sang `solver_v5`.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

from .problem import ProblemSpec
from .checker import check
from . import solver_optimized, solver_v5, solver_v7


def _run_v4(spec, sub_limit, workers, kw):
    sol, info = solver_optimized.solve(spec, time_limit=sub_limit, workers=workers, **kw)
    rep_safe = check(spec, sol, mode="safe")
    rep_off = check(spec, sol, mode="official")
    valid = bool(rep_safe["valid"] and rep_off["valid"])
    return {"sol": sol, "info": info, "n": rep_safe["n"] if valid else -1,
            "valid": valid, "err": None}


def _run_v7(spec, sub_limit, workers, kw):
    sol, info = solver_v7.solve(spec, time_limit=sub_limit, workers=workers, **kw)
    rep_safe = check(spec, sol, mode="safe")
    rep_off = check(spec, sol, mode="official")
    valid = bool(rep_safe["valid"] and rep_off["valid"])
    return {"sol": sol, "info": info, "n": rep_safe["n"] if valid else -1,
            "valid": valid, "err": None}


def solve(problem, time_limit=110.0, workers=None, **kw):
    spec = problem if isinstance(problem, ProblemSpec) else ProblemSpec(problem["raw"])
    workers = workers or os.cpu_count() or 2
    w_v4 = max(1, workers // 2)
    w_v7 = max(1, workers - w_v4)
    sub_limit = max(2.0, float(time_limit) - 1.5)
    t0 = time.time()

    r4 = {"sol": None, "info": {}, "n": -1, "valid": False, "err": None}
    r7 = {"sol": None, "info": {}, "n": -1, "valid": False, "err": None}

    with ThreadPoolExecutor(max_workers=2) as ex:
        f4 = ex.submit(_run_v4, spec, sub_limit, w_v4, kw)
        f7 = ex.submit(_run_v7, spec, sub_limit, w_v7, kw)
        try:
            r4 = f4.result()
        except Exception as e:
            r4["err"] = f"{type(e).__name__}: {e}"
        try:
            r7 = f7.result()
        except Exception as e:
            r7["err"] = f"{type(e).__name__}: {e}"

    n4_str = str(r4["n"]) if r4["valid"] else "ERR"
    n7_str = str(r7["n"]) if r7["valid"] else "ERR"

    winner = None
    chosen = None
    if r4["valid"] and r7["valid"]:
        if r7["n"] > r4["n"]:
            winner, chosen = "v7", r7
        else:
            winner, chosen = "v4", r4
    elif r4["valid"]:
        winner, chosen = "v4", r4
    elif r7["valid"]:
        winner, chosen = "v7", r7

    if chosen is not None:
        base_method = chosen["info"].get("method", winner)
        info = {
            "method": f"auto[{winner}] (v4={n4_str}, v7={n7_str}) | {base_method}",
            "n": chosen["n"],
            "n_upper": spec.n_upper,
            "winner": winner,
            "v4_n": r4["n"],
            "v7_n": r7["n"],
            "v4_valid": r4["valid"],
            "v7_valid": r7["valid"],
            "workers": workers,
            "t_total": round(time.time() - t0, 2),
        }
        return chosen["sol"], info

    # Fallback sang solver_v5 nếu cả hai đều lỗi/không hợp lệ
    remaining = max(3.0, float(time_limit) - (time.time() - t0))
    sol5, info5 = solver_v5.solve(spec, time_limit=remaining, workers=workers)
    info = dict(info5)
    info.update({
        "method": f"auto[v5-fallback] (v4={n4_str}, v7={n7_str}) | {info5.get('method', 'v5')}",
        "winner": "v5",
        "v4_n": r4["n"],
        "v7_n": r7["n"],
        "v4_valid": r4["valid"],
        "v7_valid": r7["valid"],
        "v4_err": r4["err"],
        "v7_err": r7["err"],
        "workers": workers,
        "t_total": round(time.time() - t0, 2),
    })
    return sol5, info
