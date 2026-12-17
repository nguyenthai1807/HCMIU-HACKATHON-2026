"""Chạy trực tiếp một nfp_solver.exe trên các file với tham số tùy chọn, kiểm định checker (safe). Dùng cho A/B.
python agent_sync/nfp_probe.py <exe> <timeout> <threads> <label> <seeds,phẩy> <file1,file2,...> [cờ thêm cho exe...]
Mỗi lượt in 1 dòng và nối 1 dòng JSON vào outputs/ab_v73.jsonl."""
import json, os, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.problem import ProblemSpec
from src.checker import check
from src.solver_v6 import _task, _from_core


def run(exe, f, T, th, extra):
    spec = ProblemSpec(json.load(open(f, encoding="utf-8")))
    with tempfile.TemporaryDirectory() as d:
        tin, tout = os.path.join(d, "t.json"), os.path.join(d, "o.json")
        task = _task(spec, {"placements": []}); task.pop("init_placements", None)
        json.dump(task, open(tin, "w"))
        t0 = time.time()
        subprocess.run([exe, "--input", tin, "--output", tout, "--timeout", T, "--threads", th] + extra, check=True)
        wall = time.time() - t0
        res = json.load(open(tout))
    rep = check(spec, _from_core(spec, res), mode="safe")
    st = res["stats"]
    return {"n": rep["n"], "valid": rep["valid"], "util": round(100 * rep["utilization"], 2), "time_s": round(wall, 1),
            "n_orients": st.get("n_orients"), "n_clusters": st.get("n_clusters", len(st.get("clusters", []))),
            "nfp_build_s": round(st.get("nfp_build_s", 0), 2), "trials": st.get("trials"),
            "lns_calls": st.get("lns_calls"), "lns_improve": st.get("lns_improve"), "lns_wins": st.get("lns_wins"),
            "t_last": round(st["timeline"][-1][0], 1) if st.get("timeline") else None}


if __name__ == "__main__":
    exe, T, th, label, seeds, files = sys.argv[1:7]
    extra = sys.argv[7:]
    out = os.path.join(ROOT, "outputs", "ab_v73.jsonl")
    for f in files.split(","):
        for sd in seeds.split(","):
            r = run(exe, os.path.join(ROOT, "data", f"set_{f}.json"), T, th, extra + ["--seed", sd])
            r.update(label=label, file=f, seed=int(sd), flags=" ".join(extra))
            print(json.dumps(r, ensure_ascii=False), flush=True)
            with open(out, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
