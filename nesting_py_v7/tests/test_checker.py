"""Kiểm thử checker: các ca biên + so sánh chéo với Shapely trên mảnh thật. Chạy: python -m pytest -q"""
import tempfile
import math, os, sys, json
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.geometry import load_problem, transform
from src.checker import check, dist_poly_poly, dist_circle_poly

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")


def make_problem(pieces):
    raw = {"L": 6000, "W": 1500, "pieces": pieces}
    fd, path = tempfile.mkstemp(suffix=".json")      # đa nền tảng (Windows không có /tmp)
    with os.fdopen(fd, "w") as f:
        json.dump(raw, f)
    try:
        return load_problem(path)
    finally:
        os.remove(path)


def rot(P, th, t):
    return transform(np.asarray(P, float), th, *t).tolist()


SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]


@pytest.mark.parametrize("gap,ok_safe,ok_official", [
    (1.001, True, True), (1.0002, True, True), (1.00005, False, True), (1.0, False, True), (0.999, False, False)])
def test_gap_rotated_37deg(gap, ok_safe, ok_official):
    pr = make_problem([{"id": "X", "quantity": 1, "vertices": SQ}])
    th = math.radians(37); nx, ny = -math.sin(th), math.cos(th)
    a = rot(SQ, th, (500, 500))
    b = rot(SQ, th, (500 + (10 + gap) * nx + 3 * math.cos(th), 500 + (10 + gap) * ny + 3 * math.sin(th)))
    sol = {"placements": [{"set_id": 1, "piece_id": "X", "vertices": a}, {"set_id": 2, "piece_id": "X", "vertices": b}]}
    assert check(pr, sol, "safe")["valid"] == ok_safe
    assert check(pr, sol, "official")["valid"] == ok_official


def test_cross_shape_detected():
    R = [[0, 0], [200, 0], [200, 4], [0, 4]]
    pr = make_problem([{"id": "X", "quantity": 1, "vertices": R}])
    sol = {"placements": [{"set_id": 1, "piece_id": "X", "vertices": rot(R, 0, (500, 500))},
                          {"set_id": 2, "piece_id": "X", "vertices": rot(R, math.pi / 2, (602, 400))}]}
    assert not check(pr, sol)["valid"]


def test_collinear_edges_far_apart_is_ok():
    # hai hình vuông cùng nằm trên đường y = 500, cách nhau 5 mm: cạnh thẳng hàng nhưng KHÔNG chạm
    pr = make_problem([{"id": "X", "quantity": 1, "vertices": SQ}])
    sol = {"placements": [{"set_id": 1, "piece_id": "X", "vertices": rot(SQ, 0, (500, 500))},
                          {"set_id": 2, "piece_id": "X", "vertices": rot(SQ, 0, (515, 500))}]}
    r = check(pr, sol)
    assert r["valid"] and abs(r["min_gap"] - 5) < 1e-9


def test_nested_piece_detected():
    pr = make_problem([{"id": "B", "quantity": 1, "vertices": [[0, 0], [100, 0], [100, 100], [0, 100]]},
                       {"id": "s", "quantity": 1, "vertices": SQ}])
    sol = {"placements": [{"set_id": 1, "piece_id": "B", "vertices": rot([[0, 0], [100, 0], [100, 100], [0, 100]], 0, (500, 500))},
                          {"set_id": 1, "piece_id": "s", "vertices": rot(SQ, 0, (540, 540))}]}
    assert not check(pr, sol)["valid"]


@pytest.mark.parametrize("gap,ok", [(2.5, True), (0.5, False)])
def test_piece_inside_concave_U(gap, ok):
    U = [[0, 0], [60, 0], [60, 60], [45, 60], [45, 15], [15, 15], [15, 60], [0, 60]]
    w = 30 - 2 * gap; Qd = [[0, 0], [w, 0], [w, w], [0, w]]
    pr = make_problem([{"id": "U", "quantity": 1, "vertices": U}, {"id": "Q", "quantity": 1, "vertices": Qd}])
    sol = {"placements": [{"set_id": 1, "piece_id": "U", "vertices": rot(U, 0, (100, 100))},
                          {"set_id": 1, "piece_id": "Q", "vertices": rot(Qd, 0, (115 + gap, 115 + gap))}]}
    assert check(pr, sol)["valid"] == ok


def test_mirror_and_deform_and_outside_and_missing():
    pr = make_problem([{"id": "X", "quantity": 2, "vertices": [[0, 0], [30, 0], [10, 20], [0, 10]]}])
    P = np.array(pr["pieces"][0]["verts"])
    good = [{"set_id": 1, "piece_id": "X", "vertices": rot(P, 0.3, (100, 100))},
            {"set_id": 1, "piece_id": "X", "vertices": rot(P, 1.3, (300, 100))}]
    assert check(pr, {"placements": good})["valid"]
    m = [dict(d) for d in good]; v = np.array(m[0]["vertices"]); v[:, 0] = -v[:, 0] + 400; m[0]["vertices"] = v.tolist()
    assert not check(pr, {"placements": m})["valid"]                       # lật gương
    m = [dict(d) for d in good]; v = np.array(m[0]["vertices"]); v[0, 0] += 2e-6; m[0]["vertices"] = v.tolist()
    assert not check(pr, {"placements": m}, "official")["valid"]           # biến dạng 2e-6 > 1e-6
    m = [dict(d) for d in good]; m[0]["vertices"] = rot(P, 0, (-1e-7, 100))
    assert not check(pr, {"placements": m})["valid"]                       # lòi ra mép
    assert not check(pr, {"placements": good[:1]})["valid"]                # thiếu mảnh


def test_circles_exact():
    pr = make_problem([{"id": "C", "quantity": 1, "radius": 500}, {"id": "S", "quantity": 1, "vertices": SQ}])
    # hình vuông đặt sát hình tròn bán kính 500 với khe đúng 1.0005 theo phương 45 độ
    d = 500 + 1.0005; cx = cy = 750
    corner = (cx + d / math.sqrt(2), cy + d / math.sqrt(2))
    sol = {"placements": [{"set_id": 1, "piece_id": "C", "center": [cx, cy]},
                          {"set_id": 1, "piece_id": "S", "vertices": rot(SQ, 0, corner)}]}
    r = check(pr, sol)
    assert r["valid"] and abs(r["min_gap"] - 1.0005) < 1e-9
    # đa giác 64 cạnh của Shapely sẽ báo sai khe này vì hụt vào trong ~0.6 mm


def test_random_pairs_match_shapely():
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import Polygon
    pr = load_problem(DATA)
    polys = [p["verts"] for p in pr["pieces"]]
    rng = np.random.default_rng(1)
    for _ in range(300):
        A = transform(polys[rng.integers(len(polys))], rng.uniform(0, 6.3), 0, 0)
        B = transform(polys[rng.integers(len(polys))], rng.uniform(0, 6.3), *rng.uniform(-150, 150, 2))
        ref = Polygon(A).distance(Polygon(B))
        assert abs(dist_poly_poly(A, B) - ref) < 1e-9
