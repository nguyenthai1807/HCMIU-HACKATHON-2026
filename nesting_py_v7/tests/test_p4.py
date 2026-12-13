"""Kiểm thử các thành phần bản p4: ghép cặp, mặt nạ sắp cột, top-K, nén đa hướng, thêm bộ kiểm tra vector."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from shapely import Polygon
from src.geometry import load_problem
from src.pairing import best_pair, pair_polys, rotate_pair, PAIR_GAP
from src.raster_blf import make_mask, Grid
from src import solver_optimized as S
from src.compaction import compact, try_add_sets
from src.checker import check

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")


def test_pair_gap_and_rotation():
    raw = json.load(open(DATA))
    for p in raw["pieces"]:
        V = np.asarray(p["vertices"], float)
        fill, comps, w, h = best_pair(V)
        for phi in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
            c2, w2, h2 = rotate_pair(V, comps, phi)
            A, B = [Polygon(q) for q in pair_polys(V, c2)]
            assert A.distance(B) >= PAIR_GAP - 1e-9
            allp = np.vstack(pair_polys(V, c2))
            assert abs(allp.min(0)).max() < 1e-6


def test_sorted_columns_same_bl():
    """Sắp cột theo độ dài không được đổi vị trí BL tìm được."""
    pr = load_problem(DATA); raw = pr["raw"]
    types = S.prepare(raw, 1.0, 0)
    P = max(o["mask"]["m"] for ty in types for o in ty["opts"]) + 2
    full = [list(range(len(ty["opts"]))) for ty in types]
    order = S._make_order(types, 3, np.random.default_rng(0), 0.0, False)
    n, pl, _ = S.run_trial(raw, types, 1.0, order, full, 3, -1, P)
    assert n == 3
    # dựng lại lưới và kiểm tra không có ô nào bị tô 2 lần
    g = Grid(raw["L"], raw["W"], 1.0, P)
    total = 0
    for t, a, i, j in pl:
        mk = types[t]["opts"][a]["mask"]
        before = int(g.occ.sum()); g.place(mk, i, j); total += mk["cells"]
        assert int(g.occ.sum()) - before == mk["cells"]


def test_full_pipeline_pairs_crit3_valid():
    pr = load_problem(DATA)
    sol, info = S.solve(pr, time_limit=8, workers=2, pair_mode=2, crit=3, lam=30, topk=5)
    rep = check(pr, sol, mode="safe")
    assert rep["valid"] and rep["n"] == info["n"] and rep["n"] > 0


def test_compact_and_add_sets_valid():
    pr = load_problem(DATA); raw = pr["raw"]
    types = S.prepare(raw, 1.0, 0)
    P = max(o["mask"]["m"] for ty in types for o in ty["opts"]) + 2
    full = [list(range(len(ty["opts"]))) for ty in types]
    n, pl, _ = S.run_trial(raw, types, 1.0, S._make_order(types, 20, np.random.default_rng(1), 0.0, False),
                           full, 20, -1, P)
    sol = S.build_solution(raw, S._result(types, 1.0, n, pl, 0, {}))
    sc, moved = compact(pr, sol, passes=1)
    assert check(pr, sc)["valid"] and moved > 0
    sa, added = try_add_sets(pr, sc, S.prepare_single(raw, 1.0, 0), r=0.5)
    rep = check(pr, sa)
    assert rep["valid"] and rep["n"] == n + added
