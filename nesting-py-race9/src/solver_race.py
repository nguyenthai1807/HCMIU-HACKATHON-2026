"""
solver_race.py — LỚP 3: `--solver race` = Pha 1 (v7.3 nfp_solver đa luồng ∥ k×v10 1 luồng) -> Pha 2 (core_solver Mức 2 chèn n+1).
Giữ lời giải hợp lệ (safe + official) có n lớn nhất (hòa -> v7.3).

Nâng cấp #6 (Time-to-Best & Dừng sớm tối ưu tie-breaker thời gian):
  - Theo dõi trực tiếp luồng stderr ([TTB_V7], [TTB_V10], [TTB_CORE]) của các tiến trình C++; in tóm tắt TTB ra stderr.
  - Dừng ngay lập tức khi đạt `n == n_upper` (qua cờ file `--stop-file` để C++ tự ghi JSON sạch trước khi thoát).
  - Pha 1 dừng sớm phối hợp khi cả v7.3 lẫn v10 đều đã khởi tạo xong và không bên nào tăng `n` trong `patience1` giây.
  - Pha 2 dùng ngân sách riêng `p2_budget` (`--step-budget`) cho mỗi lần thử `n+1` (thành công -> thử tiếp `n+2` nếu còn giờ;
    thất bại -> dừng ngay, không chờ hết 110 s), kèm ngưỡng dừng sớm `--fast-giveup` tùy chọn.
  - Khóa trần thời gian cứng `RESERVE_S = 5.0s` để đảm bảo tổng thời gian (kể cả ghi file + checker ở main.py) luôn < 110 s.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

from .problem import ProblemSpec
from .checker import check
from . import solver_v5, solver_v7
from .solver_v6 import _task, _from_core, find_core

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V10_CANDIDATES = [
    os.path.join(HERE, "cpp_core", "build", "Release", "v10.exe"),
    os.path.join(HERE, "cpp_core", "build", "v10"),
    os.path.join(HERE, "exe_ab", "v10.exe"),
]

# Dự phòng cứng cho dựng đỉnh float64 + checker (safe + official) + main.py write_and_verify -> không bao giờ vượt 110 s
RESERVE_S = 5.0

RE_V7_NFP = re.compile(r"\[TTB_V7\]\s+nfp_done\s+t=([0-9.]+)")
RE_V7_INIT = re.compile(r"\[TTB_V7\]\s+init_done\s+t=([0-9.]+)\s+best=(\d+)")
RE_V7_IMP = re.compile(r"\[TTB_V7\]\s+t=([0-9.]+)\s+n=(\d+)")

RE_V10_INIT = re.compile(r"\[TTB_V10\]\s+init_done\s+start_n=(\d+)\s+t=([0-9.]+)")
RE_V10_IMP = re.compile(r"\[TTB_V10\]\s+start_n=(\d+)\s+t=([0-9.]+)\s+n=(\d+)\s+tag=(\S+)")

RE_CORE_WIN = re.compile(r"\[TTB_CORE\]\s+t=([0-9.]+)\s+n=(\d+)\s+gain=\+(\d+)")
RE_CORE_SLICE = re.compile(r"\[TTB_CORE_SLICE\]\s+t=([0-9.]+)\s+target=(\d+)\s+ok=(\d+)\s+emin_area=([0-9.eE+-]+)")


def _v10_exe():
    for p in V10_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def _constrained(raw):
    return (
        bool(raw.get("forbidden_zones"))
        or float(raw.get("gap", 1.0)) != 1.0
        or any(p.get("allowed_angles") for p in raw["pieces"])
    )


def _valid_n(spec, sol):
    if not sol or "placements" not in sol:
        return -1
    a, b = check(spec, sol, mode="safe"), check(spec, sol, mode="official")
    return a["n"] if (a["valid"] and b["valid"]) else -1


def _touch_stop(stop_path):
    try:
        with open(stop_path, "w", encoding="utf-8") as f:
            f.write("1")
    except Exception:
        pass


def _run_phase1_coordinated(spec, raw, nfp_exe, v10_exe, w7, k10, starts, sub_limit, n_up,
                            patience1, stop_on_upper, v7_internal_early_stop, stop_target=None):
    """Chạy song song nfp_solver (w7 luồng) và k10 tiến trình v10, theo dõi stderr thời gian thực."""
    t_p1_0 = time.perf_counter()
    lock = threading.Lock()
    st = {
        "v7_nfp_s": None,
        "v7_init_done": (nfp_exe is None),
        "v10_inits": 0,
        "p1_ready_wall": None,
        "v7_best": 0,
        "v10_best": 0,
        "t_last_v7_wall": t_p1_0,
        "t_last_v10_wall": t_p1_0,
        "v7_events": [],     # [(t_solver, n)]
        "v10_events": [],    # [(t_solver, n, start_n, tag)]
        "stop_reason": "timeout",
    }

    def mark_ready_locked(now_w):
        if st["p1_ready_wall"] is None and st["v7_init_done"] and st["v10_inits"] >= k10:
            st["p1_ready_wall"] = now_w

    def read_v7_err(pipe):
        try:
            for line in pipe:
                now_w = time.perf_counter()
                s = line.strip()
                if not s:
                    continue
                m = RE_V7_IMP.search(s)
                if m:
                    ts, nv = float(m.group(1)), int(m.group(2))
                    with lock:
                        st["v7_events"].append((ts, nv))
                        if nv > st["v7_best"]:
                            st["v7_best"] = nv
                            st["t_last_v7_wall"] = now_w
                    continue
                m = RE_V7_INIT.search(s)
                if m:
                    with lock:
                        st["v7_init_done"] = True
                        mark_ready_locked(now_w)
                    continue
                m = RE_V7_NFP.search(s)
                if m:
                    with lock:
                        st["v7_nfp_s"] = float(m.group(1))
        except Exception:
            pass

    def read_v10_err(pipe):
        try:
            for line in pipe:
                now_w = time.perf_counter()
                s = line.strip()
                if not s:
                    continue
                m = RE_V10_IMP.search(s)
                if m:
                    sn, ts, nv, tag = int(m.group(1)), float(m.group(2)), int(m.group(3)), m.group(4)
                    with lock:
                        st["v10_events"].append((ts, nv, sn, tag))
                        if nv > st["v10_best"]:
                            st["v10_best"] = nv
                            st["t_last_v10_wall"] = now_w
                    continue
                m = RE_V10_INIT.search(s)
                if m:
                    with lock:
                        st["v10_inits"] += 1
                        mark_ready_locked(now_w)
        except Exception:
            pass

    sol7, v7_res_stats = None, {}
    sols10 = [None] * k10

    with tempfile.TemporaryDirectory() as d:
        stop_path = os.path.join(d, "stop.flag")
        procs = []
        readers = []

        # 1. Khởi chạy nfp_solver
        p_v7 = None
        tout_v7 = os.path.join(d, "v7_out.json")
        if nfp_exe is not None:
            tin_v7 = os.path.join(d, "v7_task.json")
            task_v7 = _task(spec, {"placements": []})
            task_v7.pop("init_placements", None)
            with open(tin_v7, "w", encoding="utf-8") as f:
                json.dump(task_v7, f)
            cmd_v7 = ([sys.executable, nfp_exe] if nfp_exe.endswith(".py") else [nfp_exe]) + [
                "--input", tin_v7, "--output", tout_v7,
                "--timeout", f"{max(1.5, sub_limit):.2f}",
                "--threads", str(w7),
                "--early-stop", "1" if v7_internal_early_stop else "0",
                "--stop-file", stop_path,
            ]
            try:
                p_v7 = subprocess.Popen(
                    cmd_v7, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace", bufsize=1
                )
                procs.append(p_v7)
                th = threading.Thread(target=read_v7_err, args=(p_v7.stderr,), daemon=True)
                th.start()
                readers.append(th)
            except Exception:
                with lock:
                    st["v7_init_done"] = True
                    mark_ready_locked(time.perf_counter())

        # 2. Khởi chạy k10 tiến trình v10
        p_v10s = []
        touts_v10 = []
        if k10 > 0 and v10_exe is not None:
            inp_v10 = os.path.join(d, "v10_in.json")
            with open(inp_v10, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            v10_budget = max(1.0, sub_limit - 0.3)
            for k in range(k10):
                out_k = os.path.join(d, f"v10_{k}.json")
                touts_v10.append(out_k)
                cmd_10 = [v10_exe, inp_v10, out_k, str(starts[k]), f"{v10_budget:.2f}", stop_path]
                try:
                    p10 = subprocess.Popen(
                        cmd_10, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        text=True, encoding="utf-8", errors="replace", bufsize=1
                    )
                    p_v10s.append(p10)
                    procs.append(p10)
                    th = threading.Thread(target=read_v10_err, args=(p10.stderr,), daemon=True)
                    th.start()
                    readers.append(th)
                except Exception:
                    p_v10s.append(None)
                    with lock:
                        st["v10_inits"] += 1
                        mark_ready_locked(time.perf_counter())

        # 3. Vòng lặp giám sát dừng sớm phối hợp
        p1_deadline = t_p1_0 + sub_limit + 0.2
        stop_signaled_at = None

        while True:
            alive = any((p is not None and p.poll() is None) for p in procs)
            if not alive:
                break
            now_w = time.perf_counter()

            # Nếu v7 hoặc v10 đã tự thoát trước khi in init_done, cập nhật cờ ready để không kẹt
            if p_v7 is not None and p_v7.poll() is not None:
                with lock:
                    st["v7_init_done"] = True
                    mark_ready_locked(now_w)
            done_10 = sum(1 for p in p_v10s if p is None or p.poll() is not None)
            if done_10 > 0:
                with lock:
                    if st["v10_inits"] < done_10:
                        st["v10_inits"] = max(st["v10_inits"], done_10)
                    mark_ready_locked(now_w)

            if stop_signaled_at is None:
                reason = None
                with lock:
                    best_live = max(st["v7_best"], st["v10_best"])
                    if stop_target is not None and stop_target > 0 and best_live >= stop_target:
                        reason = f"hit_target({stop_target})"
                    elif stop_on_upper and n_up > 0 and best_live >= n_up:
                        reason = "hit_n_upper"
                    elif patience1 is not None and patience1 > 0 and st["p1_ready_wall"] is not None and best_live > 0:
                        last_imp = max(st["p1_ready_wall"], st["t_last_v7_wall"], st["t_last_v10_wall"])
                        if now_w - last_imp >= patience1:
                            reason = f"patience1({patience1:g}s)"
                if reason is None and now_w >= p1_deadline:
                    reason = "p1_budget"

                if reason is not None:
                    with lock:
                        st["stop_reason"] = reason
                    _touch_stop(stop_path)
                    stop_signaled_at = now_w
            elif now_w - stop_signaled_at >= 8.0:
                # Lưới an toàn: quá 8.0s sau khi gửi tín hiệu dừng mà tiến trình con chưa thoát -> kill
                for p in procs:
                    if p is not None and p.poll() is None:
                        try:
                            p.kill()
                        except Exception:
                            pass
                break

            time.sleep(0.04)

        for th in readers:
            th.join(timeout=0.5)

        # 4. Đọc kết quả JSON của v7.3 và v10
        if os.path.exists(tout_v7):
            try:
                with open(tout_v7, encoding="utf-8") as f:
                    res7 = json.load(f)
                v7_res_stats = res7.get("stats", {})
                sol7 = _from_core(spec, res7)
            except Exception:
                sol7 = None

        for k, out_k in enumerate(touts_v10):
            if os.path.exists(out_k):
                try:
                    with open(out_k, encoding="utf-8") as f:
                        sols10[k] = json.load(f)
                except Exception:
                    sols10[k] = None

    st["p1_wall_s"] = round(time.perf_counter() - t_p1_0, 3)
    st["v7_stats"] = v7_res_stats
    return sol7, sols10, st


def _phase2_core(spec, sol, n0, remaining, threads, p2_budget=None, p2_giveup=0.0, p2_gates=None, p2_gate0=0.0, seed=1):
    """Pha 2 (#4/#6): core_solver Mức 2 chèn bộ n0+1 (và n0+2 nếu thành công) với ngân sách p2_budget & cổng lọc 3 tầng."""
    core = find_core()
    if core is None or remaining < 5.0:
        return None, None, {"t_core_success": None, "core_wins": [], "core_slices": [], "p2_wall_s": 0.0}

    t_p2_0 = time.perf_counter()
    core_wins = []
    core_slices = []

    def read_core_err(pipe):
        try:
            for line in pipe:
                s = line.strip()
                if not s:
                    continue
                m = RE_CORE_WIN.search(s)
                if m:
                    core_wins.append((float(m.group(1)), int(m.group(2)), int(m.group(3))))
                    continue
                m = RE_CORE_SLICE.search(s)
                if m:
                    core_slices.append({
                        "t": float(m.group(1)),
                        "target": int(m.group(2)),
                        "ok": int(m.group(3)),
                        "emin_area": float(m.group(4)),
                    })
        except Exception:
            pass

    res = None
    with tempfile.TemporaryDirectory() as d:
        tin, tout = os.path.join(d, "task.json"), os.path.join(d, "out.json")
        with open(tin, "w", encoding="utf-8") as f:
            json.dump(_task(spec, sol), f)

        cmd = [
            core, "--input", tin, "--output", tout,
            "--timeout", f"{remaining:.2f}",
            "--threads", str(threads),
            "--seed", str(int(seed)),
        ]
        if p2_budget is not None and p2_budget > 0:
            cmd += ["--step-budget", f"{min(float(p2_budget), remaining):.2f}"]
            if p2_giveup and p2_giveup > 0:
                cmd += ["--fast-giveup", f"{float(p2_giveup):.1f}"]
            if p2_gate0 and p2_gate0 > 0:
                cmd += ["--gate0-emin", f"{float(p2_gate0):.1f}"]
            if p2_gates:
                g1, g2, g3 = p2_gates
                if g1 > 0:
                    cmd += ["--gate1-emin", f"{float(g1):.1f}"]
                if g2 > 0:
                    cmd += ["--gate2-emin", f"{float(g2):.1f}"]
                if g3 > 0:
                    cmd += ["--gate3-emin", f"{float(g3):.1f}"]
        else:
            # Chế độ đo full TTB không cắt sớm
            cmd.append("--no-early-stop")

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1
            )
            th = threading.Thread(target=read_core_err, args=(proc.stderr,), daemon=True)
            th.start()
            try:
                proc.wait(timeout=remaining + 8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            th.join(timeout=0.5)
            if os.path.exists(tout):
                with open(tout, encoding="utf-8") as f:
                    res = json.load(f)
        except Exception:
            res = None

    p2_wall = round(time.perf_counter() - t_p2_0, 3)
    p2_meta = {
        "t_core_success": None,
        "core_wins": core_wins,
        "core_slices": core_slices,
        "p2_wall_s": p2_wall,
    }
    if res is None or int(res.get("n", 0)) <= n0:
        return None, None, p2_meta

    sol2 = _from_core(spec, res)
    n2 = _valid_n(spec, sol2)
    if n2 > n0:
        # Thời điểm đạt n2 lần đầu bên trong core_solver
        t_win = None
        for tw, nw, _ in core_wins:
            if nw == n2:
                t_win = round(tw, 3)
                break
        if t_win is None and core_wins:
            t_win = round(core_wins[-1][0], 3)
        if t_win is None:
            t_win = p2_wall
        p2_meta["t_core_success"] = t_win
        return sol2, n2, p2_meta

    return None, None, p2_meta


def solve(problem, time_limit=110.0, workers=None, n_v10=2, phase2=True, p1_frac=0.58,
          patience1=9.0, p2_budget=40.0, p2_giveup=0.0, p2_gates=(3800.0, 800.0, 0.0),
          adaptive_patience=True, stop_on_upper=True, log_ttb=True, **kw):
    """Giải đề bằng v7.3 ∥ v10 + Pha 2 core_solver có dừng sớm phối hợp.
    Đặt `patience1=0, p2_budget=0` để tắt dừng sớm (chạy full ngân sách như race2 để đo time-to-best chuẩn).
    """
    spec = problem if isinstance(problem, ProblemSpec) else ProblemSpec(problem["raw"])
    raw = spec.raw
    workers = workers or os.cpu_count() or 2
    t0 = time.perf_counter()

    nfp_exe = solver_v7.find_nfp()
    v10_exe = _v10_exe()
    use_v10 = v10_exe is not None and not _constrained(raw) and workers >= 4
    k10 = min(n_v10, workers // 4) if use_v10 else 0
    w7 = max(1, workers - k10)

    usable_total = max(2.0, float(time_limit) - RESERVE_S)
    use_p2 = phase2 and float(time_limit) >= 30.0
    # Khi bật dừng sớm (patience1 > 0 & p2_budget > 0), Pha 1 có thể dùng trần linh hoạt nhưng vẫn chừa chỗ cho Pha 2
    if use_p2:
        sub_limit = p1_frac * usable_total
    else:
        sub_limit = usable_total

    n_up = int(spec.L * spec.W // spec.A_set)
    starts = [0] + [max(0, int((0.70 + 0.05 * k) * n_up) - 1) for k in range(max(0, k10 - 1))]

    eff_patience1 = patience1
    if patience1 is not None and patience1 > 0 and adaptive_patience and n_up >= 26:
        eff_patience1 = round(float(patience1) * 1.35, 2)

    # Khi patience1 > 0, solver_race tự điều phối dừng sớm chung cho cả v7.3 lẫn v10 -> tắt early_stop nội bộ 15s của v7
    v7_internal_es = False if (eff_patience1 is not None and eff_patience1 > 0) else bool(kw.get("v7_early_stop", True))

    sol7, sols10, p1_st = _run_phase1_coordinated(
        spec, raw, nfp_exe, v10_exe, w7, k10, starts, sub_limit, n_up,
        patience1=eff_patience1, stop_on_upper=stop_on_upper, v7_internal_early_stop=v7_internal_es
    )

    n7 = _valid_n(spec, sol7) if sol7 is not None else -1
    n10, sol10 = -1, None
    # Chỉ kiểm định Python (safe+official) cho các lời giải v10 có n thô > best hiện tại (tiết kiệm 4-10s/file)
    v10_cands = []
    for s in sols10:
        if s is not None:
            pls = s.get("placements") or []
            n_raw = max((int(p.get("set_id", 0)) for p in pls), default=0)
            v10_cands.append((n_raw, s))
    v10_cands.sort(key=lambda x: x[0], reverse=True)
    n10_raw_max = v10_cands[0][0] if v10_cands else -1
    for n_raw, s in v10_cands:
        if n7 >= 0 and n_raw <= max(n7, n10):
            continue
        n = _valid_n(spec, s)
        if n > n10:
            n10, sol10 = n, s

    if n7 < 0 and n10 < 0:
        remaining = max(2.5, float(time_limit) - (time.perf_counter() - t0) - 1.5)
        sol5, info5 = solver_v5.solve(spec, time_limit=remaining, workers=workers)
        info = dict(info5)
        info["method"] = f"race[v5-fallback] | {info5.get('method', 'v5')}"
        return sol5, info

    # Trích mốc thời gian lần đầu đạt n cuối của v7.3 và v10
    t_best_v7 = None
    if n7 > 0:
        for ts, nv in p1_st["v7_events"]:
            if nv == n7:
                t_best_v7 = round(ts, 3)
                break
        if t_best_v7 is None and p1_st["v7_stats"].get("timeline"):
            for item in p1_st["v7_stats"]["timeline"]:
                if int(item[1]) == n7:
                    t_best_v7 = round(float(item[0]), 3)
                    break
        if t_best_v7 is None:
            t_best_v7 = round(p1_st["p1_wall_s"], 3)

    t_best_v10 = None
    if n10 > 0:
        cand_ts = [ts for ts, nv, _, _ in p1_st["v10_events"] if nv == n10]
        if cand_ts:
            t_best_v10 = round(min(cand_ts), 3)
        elif k10 > 0 and any(n10 <= sn for sn in starts):
            # Trường hợp không tiến trình nào vượt start_n sẽ không ghi file; nếu có file tức đã improved
            t_best_v10 = round(p1_st["p1_wall_s"], 3)

    if n10 > n7:
        winner, sol = "v10", sol10
    else:
        winner, sol = "v7.3", sol7
    n_best = max(n7, n10)

    p2 = "off"
    p2_meta = {"t_core_success": None, "core_wins": [], "core_slices": [], "p2_wall_s": 0.0}
    if use_p2 and n_best < n_up:
        remaining = float(time_limit) - (time.perf_counter() - t0) - RESERVE_S
        if remaining >= 5.0:
            sol2, n2, p2_meta = _phase2_core(
                spec, sol, n_best, remaining, workers,
                p2_budget=p2_budget, p2_giveup=p2_giveup,
                p2_gates=(p2_gates if (p2_budget and p2_budget > 0) else None)
            )
            if sol2 is not None:
                sol, p2, n_best = sol2, f"+{n2 - n_best}", n2
                winner += "+core"
            else:
                p2 = "0"
        else:
            p2 = "skip-time"

    t_total = round(time.perf_counter() - t0, 2)
    ttb = {
        "n_final": n_best,
        "n_upper": n_up,
        "v7_n": n7,
        "v10_n": n10,
        "t_first_best_v7": t_best_v7,
        "t_first_best_v10": t_best_v10,
        "t_core_success": p2_meta["t_core_success"],
        "v7_nfp_s": p1_st["v7_nfp_s"],
        "p1_wall_s": p1_st["p1_wall_s"],
        "p1_stop_reason": p1_st["stop_reason"],
        "p2_wall_s": p2_meta["p2_wall_s"],
        "v7_events": p1_st["v7_events"],
        "v10_events": p1_st["v10_events"],
        "core_wins": p2_meta["core_wins"],
        "core_slices": p2_meta["core_slices"],
    }

    if log_ttb:
        print(
            f"[RACE_TTB] n={n_best}/{n_up} | t_v7={t_best_v7} (n7={n7}) | "
            f"t_v10={t_best_v10} (n10={n10}) | t_core={p2_meta['t_core_success']} (core={p2}) | "
            f"p1={p1_st['p1_wall_s']}s[{p1_st['stop_reason']}] p2={p2_meta['p2_wall_s']}s total={t_total}s",
            file=sys.stderr, flush=True
        )

    v10_disp = "off" if not k10 else (str(n10) if n10 >= 0 else f"raw{n10_raw_max}")
    info = {
        "method": f"race[{winner}] (v7.3={n7}, v10={v10_disp}, core={p2}, v10x{k10}, v7w{w7})",
        "n": n_best,
        "n_upper": n_up,
        "winner": winner,
        "v7_n": n7,
        "v10_n": n10,
        "phase2": p2,
        "t_total": t_total,
        "ttb": ttb,
    }
    return sol, info
