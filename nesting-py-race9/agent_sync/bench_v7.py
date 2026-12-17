"""Chạy main.py --solver v7 như bình thường, đồng thời lưu info/stats của từng file vào <output>/v7_stats.json.
Dùng: python agent_sync/bench_v7.py --input data --output outputs/local14_v72 --timeout 110 --workers 14"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import main as M                     # noqa: E402
from src import solver_v7            # noqa: E402

STATS = {}
CUR = {"f": "?"}
_orig = solver_v7.solve
_orig_run = M.run_one


def _run(in_path, *a, **kw):
    CUR["f"] = os.path.basename(in_path)
    return _orig_run(in_path, *a, **kw)


def _wrapped(spec, *a, **kw):
    sol, info = _orig(spec, *a, **kw)
    st = info.get("v7_stats", {}) or {}
    cs = info.get("core_stats", {}) or {}
    STATS[CUR["f"]] = {
        "method": info.get("method"), "n": info.get("n"), "n_upper": info.get("n_upper"),
        "v7": info.get("v7"), "phase1_n": info.get("phase1_n"), "core": info.get("core"),
        "n_clusters": st.get("n_clusters"), "nfp_build_s": st.get("nfp_build_s"), "trials": st.get("trials"),
        "jostle_calls": st.get("jostle_calls"), "jostle_wins": st.get("jostle_wins"),
        "n_orients": st.get("n_orients"), "lns_calls": st.get("lns_calls"), "lns_improve": st.get("lns_improve"),
        "lns_wins": st.get("lns_wins"), "adaptive_extra": st.get("adaptive_extra"),
        "nfp_time": st.get("time"), "core_time": cs.get("time"), "timeline": st.get("timeline"),
    }
    return sol, info


if __name__ == "__main__":
    solver_v7.solve = _wrapped
    M.solver_v7.solve = _wrapped
    M.run_one = _run
    if "--solver" not in sys.argv:
        sys.argv += ["--solver", "v7"]
    out = sys.argv[sys.argv.index("--output") + 1]
    try:
        M.main()
    finally:
        res = STATS
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "v7_stats.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
