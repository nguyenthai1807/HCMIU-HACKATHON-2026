"""
solver_v6.py — LỚP 3: v6 Hybrid = Pha 1 solver_v5 (lời giải nền n0) + Pha 2 lõi C++ tách chồng lấn (cpp_core).

  Pha 1: solver_v5 với 40% thời gian (tối đa 40 s) khi time_limit >= 60 s, ngược lại 25% (tối đa 20 s). Đạt n_upper thì dừng.
  Pha 2: xuất task.json từ ProblemSpec + lời giải n0, gọi `core_solver` (subprocess) với phần thời gian còn lại;
         C++ chèn thêm bộ n0+1, n0+2... bằng Overlap Minimization + GLS đa luồng (OpenMP).
  Kiểm định: dựng lại đỉnh bằng float64 từ (theta, tx, ty), chạy checker (safe). Lỗi bất kỳ -> lùi về n0.
Không tìm thấy file thực thi C++ thì trả về kết quả Pha 1 (không bao giờ hỏng).
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from .problem import ProblemSpec
from . import solver_v5
from .checker import check, fit_rigid
from .geometry import rot_matrix

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_core():
    env = os.environ.get("NESTING_CORE")
    if env and os.path.exists(env):
        return env
    exe = "core_solver.exe" if sys.platform.startswith("win") else "core_solver"
    for p in (os.path.join(HERE, "cpp_core", "build", exe),
              os.path.join(HERE, "cpp_core", "build", "Release", exe),
              os.path.join(HERE, "cpp_core", exe)):
        if os.path.exists(p):
            return p
    return None


def _task(spec, sol):
    """ProblemSpec + lời giải -> dict task cho C++. Mỗi mảnh: (theta, cx, cy) với cx, cy = trung bình đỉnh."""
    pieces = []
    by_id = {}
    for p in spec.raw["pieces"]:
        q = {"id": p["id"], "quantity": int(p["quantity"])}
        if "radius" in p:
            q["radius"] = float(p["radius"])
        else:
            q["vertices"] = p["vertices"]
        if p.get("allowed_angles") is not None:
            q["allowed_angles"] = p["allowed_angles"]
        pieces.append(q)
    for p in spec.pieces:
        by_id[p["id"]] = p
    init = []
    for pl in sol["placements"]:
        sp = by_id[pl["piece_id"]]
        if "center" in pl:
            init.append({"set_id": pl["set_id"], "piece_id": pl["piece_id"], "theta": 0.0,
                         "cx": float(pl["center"][0]), "cy": float(pl["center"][1])})
            continue
        Q = np.asarray(pl["vertices"], np.float64)
        _, _, th = fit_rigid(sp["verts"], Q)
        c = Q.mean(axis=0)
        init.append({"set_id": pl["set_id"], "piece_id": pl["piece_id"], "theta": float(th),
                     "cx": float(c[0]), "cy": float(c[1])})
    return {"L": spec.L, "W": spec.W, "gap": spec.gap, "zone_gap": spec.zone_gap,
            "forbidden_zones": [z.tolist() for z in spec.forbidden_zones], "pieces": pieces,
            "init_placements": init}


def _from_core(spec, res):
    by_id = {p["id"]: p for p in spec.pieces}
    pls = []
    for q in res["placements"]:
        sp = by_id[q["piece_id"]]
        if "cx" in q and "theta" not in q:
            pls.append({"set_id": int(q["set_id"]), "piece_id": q["piece_id"], "center": [q["cx"], q["cy"]]})
        else:
            V = sp["verts"] @ rot_matrix(q["theta"]).T + np.array([q["tx"], q["ty"]])
            pls.append({"set_id": int(q["set_id"]), "piece_id": q["piece_id"], "vertices": V.tolist()})
    return {"placements": pls}


def _overlength(spec, sol, n0, deadline):
    """Khởi tạo over-length (md v6.1): n0 bộ hợp lệ + bộ n0+1 xếp BLF vector trên dải ảo dài L_ext
    (giữ W, gap, vùng cấm, góc cho phép). Trả lời giải n0+1 bộ chồng lấn 0, hoặc None."""
    import copy
    from .compaction import try_add_sets
    raw = copy.deepcopy(spec.raw)
    raw["L"] = float(max(spec.L + 1800, int(spec.L * (n0 + 1.35) / max(1, n0))))
    ext = ProblemSpec(raw)
    single = solver_v5.prepare_single(ext, 1.0, 8)
    sol2, added = try_add_sets(ext, sol, single, r=1.0, deadline=deadline)
    if added < 1:
        return None
    pls = [pl for pl in sol2["placements"] if pl["set_id"] <= n0 + 1]
    return {"placements": pls}


def solve(spec, time_limit=110.0, workers=None, phase1_frac=None, phase1_max=None, parallel_v5=False, overlength=False, core_min_nupper=16,
          early_stop=True, **kw):
    if not isinstance(spec, ProblemSpec):
        spec = ProblemSpec(spec["raw"])
    workers = workers or os.cpu_count()
    start = time.time()
    if early_stop:          # tie-breaker thời gian: v5 dừng khi đứng yên và không còn "suýt" thêm được bộ
        kw = dict(solver_v5.EARLY_STOP, **kw)
    # Ca ít bộ / mảnh lớn (n_upper < core_min_nupper, vd. 048/167/223): lõi C++ chưa từng thêm được bộ trong mọi
    # biến thể đã đo, còn cắt giờ của v5 thì có lúc thua (223: 8 thay vì 9) -> chạy v5 TRỌN thời gian (không thua v5).
    if spec.n_upper < core_min_nupper:
        sol, info = solver_v5.solve(spec, time_limit=time_limit, workers=workers, **kw)
        return sol, dict(info, phase1_n=info["n"], core="skip-few")
    # Pha 1 thích ứng (md v6.1): ít bộ / mảnh lớn (n_upper <= 15) -> 45% (tối đa 45 s); còn lại 25% (tối đa 25 s)
    few = spec.n_upper <= 15
    phase1_frac = phase1_frac if phase1_frac is not None else (0.45 if few else 0.25)
    phase1_max = phase1_max if phase1_max is not None else (45.0 if few else 25.0)
    t1 = min(phase1_max, phase1_frac * time_limit)
    sol, info = solver_v5.solve(spec, time_limit=t1, workers=workers, **kw)
    n0 = info["n"]
    info = dict(info, phase1_n=n0, core="", t_phase1=round(time.time() - start, 2))
    core = find_core()
    remaining = time_limit - (time.time() - start) - max(2.0, 0.03 * time_limit)   # chừa ghi file + kiểm tra
    if n0 >= spec.n_upper or core is None or remaining < 2.0:
        info["core"] = "skip" if core else "missing"
        return sol, info
    # Lưới an toàn (9/12): chia luồng — lõi C++ chèn bộ từ n0, đồng thời v5 tìm tiếp bằng số tiến trình còn lại.
    # Lấy kết quả hợp lệ có n lớn nhất -> v6 không thua v5 chỉ vì Pha 1 ngắn hơn.
    par = parallel_v5 and workers >= 2
    core_threads = max(1, workers // 2) if par else workers
    sol_best, info_best = sol, info
    with tempfile.TemporaryDirectory() as d:
        tin, tout = os.path.join(d, "task.json"), os.path.join(d, "out.json")
        task = _task(spec, sol)
        if overlength:
            try:
                ol = _overlength(spec, sol, n0, deadline=time.time() + min(8.0, 0.12 * remaining))
                if ol is not None:
                    task["overlength_placements"] = _task(spec, ol)["init_placements"]
                    info["overlength_maxx"] = round(max(max(v[0] for v in pl["vertices"]) if "vertices" in pl
                                                        else pl["center"][0] for pl in ol["placements"]), 1)
            except Exception:
                pass
            remaining = time_limit - (time.time() - start) - max(2.0, 0.03 * time_limit)
        with open(tin, "w") as f:
            json.dump(task, f)
        res, err = None, None
        t_core = time.time()
        try:
            cmd = [sys.executable, core] if core.endswith(".py") else [core]   # .py: lõi giả cho test (đa nền tảng)
            proc = subprocess.Popen(cmd + ["--input", tin, "--output", tout, "--timeout", f"{remaining:.2f}",
                                     "--threads", str(core_threads)] + ([] if early_stop else ["--no-early-stop"]),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            proc, err = None, e
        if par:
            try:
                sol2, info2 = solver_v5.solve(spec, time_limit=max(1.0, remaining - 1.0),
                                              workers=workers - core_threads, **kw)
                if info2["n"] > info_best["n"] and check(spec, sol2, mode="safe")["valid"]:
                    sol_best = sol2
                    info_best = dict(info, n=info2["n"], method=info2["method"] + " (v5 song song)")
            except Exception:
                pass
        if proc is not None:
            try:
                rc = proc.wait(timeout=max(1.0, t_core + remaining + 5 - time.time()))
                if rc != 0:
                    raise subprocess.CalledProcessError(rc, core)
                with open(tout) as f:
                    res = json.load(f)
            except Exception as e:                     # lõi C++ lỗi/hết giờ -> giữ kết quả Python
                err = e
                try:
                    proc.kill()
                except Exception:
                    pass
    info = info_best
    if res is None:
        info["core"] = f"error: {type(err).__name__}"
        return sol_best, info
    info["core_stats"] = res.get("stats", {})
    if res.get("n", 0) <= max(n0, info["n"]):
        info["core"] = "no-gain"
        return sol_best, info
    cand = _from_core(spec, res)
    rep = check(spec, cand, mode="safe")
    if rep["valid"] and rep["n"] > info["n"]:
        info.update(n=rep["n"], method=info["method"] + f" +core{rep['n'] - n0}", core="ok")
        return cand, info
    info["core"] = "rejected"                          # 0% rủi ro: lùi về kết quả Python
    return sol_best, info
