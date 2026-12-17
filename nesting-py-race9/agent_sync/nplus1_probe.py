"""Harness đo khả năng tăng n0 -> n0+1 trên dải cố định (L x W) của core_solver.

Cách dùng:
  python agent_sync/nplus1_probe.py --exe exe_ab/core_v6_old.exe --label old_v6 [cờ thêm sau -- ...]
  python agent_sync/nplus1_probe.py --exe cpp_core/build/Release/core_solver.exe --label lvl1

Mặc định chạy trên 8 file mục tiêu từ đề data_251/ + lời giải nền outputs/race_v10_25/set_*.out.json,
timeout=60s, threads=14, kiểm định bằng checker (safe + official), ghi log JSONL vào outputs/ab_nplus1.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import ProblemSpec
from src.checker import check
from src.solver_v6 import _task, _from_core

DEFAULT_FILES = "000000,000010,000020,000060,000070,000110,000170,000200"


def extract_emin(stats, n0, n_out):
    """Trích e0 lúc đầu (ngay khi chèn bộ n0+1) và emin lúc cuối từ stats của core_solver."""
    if "e0_start" in stats and "emin_end" in stats:
        return round(float(stats["e0_start"]), 2), round(float(stats["emin_end"]), 4)
    attempts = stats.get("attempts", [])
    ins = [a for a in attempts if str(a.get("kind", "")).startswith("insert")]
    if not ins:
        return None, (0.0 if n_out > n0 else None)
    e0_vals = [float(x) for x in ins[0].get("e0", []) if x is not None]
    e0_start = min(e0_vals) if e0_vals else None
    if n_out > n0 or any(a.get("ok") for a in ins):
        emin_end = 0.0
    else:
        em_all = [float(x) for a in ins for x in a.get("emin", []) if x is not None and float(x) < 1e200]
        emin_end = min(em_all) if em_all else None
    return (round(e0_start, 2) if e0_start is not None else None,
            round(emin_end, 4) if emin_end is not None else None)


def run_one(exe, fid, prob_dir, base_dir, timeout, threads, seed, extra_flags, save_dir=None):
    prob_path = os.path.join(ROOT, prob_dir, f"set_{fid}.json")
    base_path = os.path.join(ROOT, base_dir, f"set_{fid}.out.json")
    spec = ProblemSpec(json.load(open(prob_path, encoding="utf-8")))
    base_sol = json.load(open(base_path, encoding="utf-8"))

    base_safe = check(spec, base_sol, mode="safe")
    base_off = check(spec, base_sol, mode="official")
    if not (base_safe["valid"] and base_off["valid"]):
        raise RuntimeError(f"Base solution invalid for set_{fid}: safe={base_safe['valid']} off={base_off['valid']}")
    n0 = int(base_safe["n"])

    with tempfile.TemporaryDirectory() as d:
        tin, tout = os.path.join(d, "task.json"), os.path.join(d, "out.json")
        task = _task(spec, base_sol)
        with open(tin, "w", encoding="utf-8") as f:
            json.dump(task, f)
        cmd = [
            exe, "--input", tin, "--output", tout,
            "--timeout", str(timeout), "--threads", str(threads), "--seed", str(seed),
        ] + list(extra_flags)
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        wall = time.perf_counter() - t0
        res = json.load(open(tout, encoding="utf-8"))

    cand_sol = _from_core(spec, res)
    rep_safe = check(spec, cand_sol, mode="safe")
    rep_off = check(spec, cand_sol, mode="official")
    valid = bool(rep_safe["valid"] and rep_off["valid"])
    n_out = int(rep_safe["n"]) if valid else -1
    success = bool(valid and n_out > n0)

    if success and save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_file = os.path.join(save_dir, f"set_{fid}.out.json")
        with open(out_file, "w", encoding="utf-8") as fo:
            json.dump(cand_sol, fo)

    st = res.get("stats", {})
    steps = int(st.get("steps", 0))
    core_time = float(st.get("time", wall)) or wall
    steps_per_s = round(steps / max(1e-6, core_time), 1)
    e0_start, emin_end = extract_emin(st, n0, int(res.get("n", n0)))

    return {
        "file": f"set_{fid}.json",
        "n0": n0,
        "n_upper": spec.n_upper,
        "n_core_raw": int(res.get("n", n0)),
        "n_out": n_out,
        "gain": (n_out - n0) if valid else 0,
        "success": success,
        "valid_safe": bool(rep_safe["valid"]),
        "valid_official": bool(rep_off["valid"]),
        "util_before": round(100.0 * n0 * spec.A_set / (spec.L * spec.W), 2),
        "util_after": round(100.0 * rep_safe["utilization"], 2) if valid else 0.0,
        "steps": steps,
        "time_s": round(core_time, 2),
        "wall_s": round(wall, 2),
        "steps_per_s": steps_per_s,
        "e0_start": e0_start,
        "emin_end": emin_end,
        "stopped_early": bool(st.get("stopped_early", False)),
    }


def main():
    argv = sys.argv[1:]
    extra_flags = []
    if "--" in argv:
        idx = argv.index("--")
        extra_flags = argv[idx + 1:]
        argv = argv[:idx]

    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "cpp_core", "build", "Release", "core_solver.exe"))
    ap.add_argument("--label", required=True)
    ap.add_argument("--files", default=DEFAULT_FILES)
    ap.add_argument("--prob-dir", default="data_251")
    ap.add_argument("--base-dir", default=os.path.join("outputs", "race_v10_25"))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--log", default=os.path.join(ROOT, "outputs", "ab_nplus1.jsonl"))
    args = ap.parse_args(argv)

    exe_path = args.exe if os.path.isabs(args.exe) else os.path.join(ROOT, args.exe)
    fids = [x.strip() for x in args.files.split(",") if x.strip()]
    os.makedirs(os.path.dirname(args.log), exist_ok=True)

    rows = []
    for fid in fids:
        r = run_one(exe_path, fid, args.prob_dir, args.base_dir,
                    args.timeout, args.threads, args.seed, extra_flags, args.save_dir)
        r.update(label=args.label, seed=args.seed, flags=" ".join(extra_flags))
        rows.append(r)
        print(
            f"[{args.label}] {r['file']}: {r['n0']}->{r['n_out']}/{r['n_upper']} "
            f"| ok={r['success']} valid={r['valid_safe']&r['valid_official']} "
            f"| steps/s={r['steps_per_s']:.1f} | e0={r['e0_start']} -> emin={r['emin_end']} "
            f"| {r['time_s']}s (early={r['stopped_early']})",
            flush=True,
        )
        with open(args.log, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")

    wins = sum(1 for r in rows if r["success"])
    avg_sps = sum(r["steps_per_s"] for r in rows) / max(1, len(rows))
    print(f"=== [{args.label}] Tổng kết: thắng {wins}/{len(rows)} file | steps/s TB = {avg_sps:.1f} ===", flush=True)


if __name__ == "__main__":
    main()
