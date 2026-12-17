"""Kiến trúc 4 lớp: ProblemSpec + ràng buộc mới (vùng cấm, góc cho phép, khe khác 1 mm) + solver v5."""
import copy, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.problem import ProblemSpec
from src.checker import check
from src import solver_v5

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")
RAW = json.load(open(DATA))


def _one_piece_solution(raw, theta=0.0, dx=10.0, dy=10.0):
    """Một bộ duy nhất xếp hàng ngang, mỗi mảnh xoay theta."""
    pls, x = [], dx
    for p in raw["pieces"]:
        V = np.asarray(p["vertices"], float)
        R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        for _ in range(p["quantity"]):
            Q = V @ R.T
            Q = Q - Q.min(0) + [x, dy]
            pls.append({"set_id": 1, "piece_id": p["id"], "vertices": Q.tolist()})
            x = Q[:, 0].max() + 5
    return {"placements": pls}


def test_spec_defaults():
    spec = ProblemSpec(RAW)
    assert spec.gap == 1.0 and spec.forbidden_zones == [] and spec.allowed_angles(RAW["pieces"][0]["id"]) is None
    assert spec.n_upper == int(spec.L * spec.W // spec.A_set)


def test_checker_forbidden_zone():
    sol = _one_piece_solution(RAW)
    assert check(ProblemSpec(RAW), sol)["valid"]
    raw = copy.deepcopy(RAW)
    raw["forbidden_zones"] = [[[0, 0], [60, 0], [60, 60], [0, 60]]]     # đè lên mảnh đầu tiên
    assert not check(ProblemSpec(raw), sol)["valid"]


def test_checker_allowed_angles():
    raw = copy.deepcopy(RAW)
    for p in raw["pieces"]:
        p["allowed_angles"] = [0, 180]
    assert check(ProblemSpec(raw), _one_piece_solution(raw, 0.0))["valid"]
    assert not check(ProblemSpec(raw), _one_piece_solution(raw, math.pi / 2))["valid"]


def test_solver_v5_respects_new_constraints():
    raw = copy.deepcopy(RAW)
    raw["forbidden_zones"] = [[[1000, 300], [1400, 300], [1400, 900], [1000, 900]]]
    for p in raw["pieces"]:
        p["allowed_angles"] = [0, 180]
    spec = ProblemSpec(raw)
    sol, info = solver_v5.solve(spec, time_limit=10, workers=2, tiling=False)
    rep = check(spec, sol)
    assert rep["valid"] and rep["n"] > 0, rep["errors"][:3]


def test_solver_v5_other_gap():
    raw = copy.deepcopy(RAW)
    raw["gap"] = 2.5
    spec = ProblemSpec(raw)
    sol, info = solver_v5.solve(spec, time_limit=10, workers=2)
    rep = check(spec, sol)
    assert rep["valid"] and rep["n"] > 0 and rep["min_gap"] >= 2.5, rep["errors"][:3]


def test_cluster_job_configures_gap():
    """Tiến trình con kiểu spawn (Windows) phải tự cấu hình khe theo đề, không dùng mặc định 1 mm."""
    from src import geometry_kernel as gk
    from src.kernel_config import CFG
    gk.configure(ProblemSpec(RAW))
    raw = copy.deepcopy(RAW)
    raw["gap"] = 2.5
    p = ProblemSpec(raw).pieces[0]
    solver_v5._cluster_job((p["verts"], 1500.0, raw))
    assert abs(CFG.gap - 2.5) < 1e-12 and CFG.pair_gap > 2.5
    gk.configure(ProblemSpec(RAW))
