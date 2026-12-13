"""
compaction.py — Hậu xử lý CHÍNH XÁC (không dùng lưới):
  1. Nén cục bộ: lần lượt trượt từng mảnh sang trái rồi xuống dưới, tìm nhị phân bước trượt lớn nhất mà
     khoảng cách thật (shapely, float64) tới mọi mảnh lân cận vẫn >= COMPACT_GAP và mảnh vẫn trong vải.
  2. Thử thêm bộ: tô lại lưới bảo thủ từ vị trí CHÍNH XÁC sau khi nén, rồi BLF thêm từng bộ trọn vẹn.
Mọi bước chỉ di chuyển bằng phép dời, nên đa giác vẫn là bản xoay + dời chính xác của đa giác gốc.
"""
import math
import numpy as np
import shapely
from shapely import Polygon, Point, STRtree

from .raster_blf import Grid, HALF_GAP, EXTRA, EDGE

COMPACT_GAP = 1.0005      # khe tối thiểu khi nén (checker "safe" yêu cầu 1.0001)


def _geom(pl, radius):
    if "center" in pl:
        return Point(pl["center"]).buffer(radius[pl["piece_id"]] / math.cos(math.pi / 256), quad_segs=64)
    return Polygon(pl["vertices"])


def _shift(pl, dx, dy):
    if "center" in pl:
        pl["center"] = [pl["center"][0] + dx, pl["center"][1] + dy]
    else:
        V = np.asarray(pl["vertices"]) + [dx, dy]
        pl["vertices"] = V.tolist()


def compact(problem, sol, passes=2, iters=14, deadline=None):
    import time
    L, W = problem["L"], problem["W"]
    radius = {p["id"]: p.get("radius") for p in problem["pieces"]}
    pls = [dict(p) for p in sol["placements"]]
    geoms = [_geom(p, radius) for p in pls]
    moved_total = 0.0
    for _ in range(passes):
        for axis in (0, 1):                           # 0: sang trái, 1: xuống dưới
            order = sorted(range(len(pls)), key=lambda k: geoms[k].bounds[axis])
            for k in order:
                if deadline is not None and time.time() > deadline:
                    return {"placements": pls}, moved_total
                g = geoms[k]
                b = g.bounds
                room = b[axis] - EDGE                  # tối đa tới mép vải
                if room <= 1e-4:
                    continue
                # hàng xóm: mọi mảnh có hộp bao chạm dải quét
                sweep = shapely.box(b[0] - (room if axis == 0 else 0) - 2, b[1] - (room if axis == 1 else 0) - 2,
                                    b[2] + 2, b[3] + 2)
                others = [geoms[j] for j in range(len(geoms)) if j != k and geoms[j].intersects(sweep)]
                arr = np.array(others, dtype=object)

                def ok(d):
                    gg = shapely.affinity.translate(g, -d if axis == 0 else 0, -d if axis == 1 else 0)
                    return len(arr) == 0 or float(np.min(shapely.distance(gg, arr))) >= COMPACT_GAP

                lo, hi = 0.0, room
                if ok(hi):
                    lo = hi
                else:
                    for _ in range(iters):
                        mid = 0.5 * (lo + hi)
                        if ok(mid):
                            lo = mid
                        else:
                            hi = mid
                if lo > 1e-3:
                    dx, dy = (-lo, 0.0) if axis == 0 else (0.0, -lo)
                    _shift(pls[k], dx, dy)
                    geoms[k] = shapely.affinity.translate(g, dx, dy)
                    moved_total += lo
    return {"placements": pls}, moved_total


def rasterize_existing(grid, problem, sol):
    """Tô lưới bảo thủ từ các mảnh đã đặt ở tọa độ chính xác bất kỳ."""
    r, P = grid.r, grid.P
    radius = {p["id"]: p.get("radius") for p in problem["pieces"]}
    grow = HALF_GAP + r * math.sqrt(0.5) + EXTRA
    for pl in sol["placements"]:
        g = _geom(pl, radius).buffer(grow, quad_segs=16)
        x0, y0, x1, y1 = g.bounds
        ix0, iy0 = int(math.floor(x0 / r)) - 1, int(math.floor(y0 / r)) - 1
        ix1, iy1 = int(math.ceil(x1 / r)) + 1, int(math.ceil(y1 / r)) + 1
        xs = (np.arange(ix0, ix1) + 0.5) * r
        ys = (np.arange(iy0, iy1) + 0.5) * r
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        inside = shapely.contains_xy(g, X.ravel(), Y.ravel()).reshape(X.shape)
        gx = np.arange(ix0, ix1) + P
        gy = np.arange(iy0, iy1) + P
        mx = (gx >= 0) & (gx < grid.occ.shape[0]); my = (gy >= 0) & (gy < grid.occ.shape[1])
        sub = inside[np.ix_(mx, my)]
        grid.occ[np.ix_(gx[mx], gy[my])] |= sub
    from .raster_blf import _recompute_cols
    _recompute_cols(grid.occ, grid.D, grid.B, 0, grid.occ.shape[0])


def try_add_sets(problem, sol, types, r, deadline, crit=1):
    """Thử đặt thêm từng bộ trọn vẹn vào chỗ trống còn lại (sau khi nén). Trả về (solution, số bộ thêm được)."""
    import time
    from ..geometry import rot_matrix
    raw = problem["raw"]
    P = max(mk["m"] for ty in types for mk in ty["masks"]) + 2
    g = Grid(raw["L"], raw["W"], r, P)
    rasterize_existing(g, problem, sol)
    n0 = len({pl["set_id"] for pl in sol["placements"]})
    pls = list(sol["placements"])
    added = 0
    one_set = sorted([t for t in range(len(types)) for _ in range(types[t]["qty"])], key=lambda t: -types[t]["area"])
    while time.time() < deadline:
        trial = []
        snapshot = (g.occ.copy(), g.D.copy(), g.B.copy())
        for t in one_set:
            best = None
            for a in range(len(types[t]["masks"])):
                mk = types[t]["masks"][a]
                pos = g.find((t, a), mk)
                if pos is None:
                    continue
                if best is None or pos < best[1]:
                    best = (a, pos)
            if best is None:
                trial = None
                break
            a, (i, j) = best
            g.place(types[t]["masks"][a], i, j)
            trial.append((t, a, i, j))
        if trial is None:
            g.occ, g.D, g.B = snapshot
            break
        added += 1
        sid = n0 + added
        for t, a, i, j in trial:
            ty = types[t]; ox, oy = i * r + EDGE, j * r + EDGE
            if ty["circle"] is not None:
                pls.append({"set_id": sid, "piece_id": ty["id"], "center": [ox + ty["circle"], oy + ty["circle"]]})
            else:
                Q = ty["verts"] @ rot_matrix(ty["angles"][a]).T + ty["shift"][a] + np.array([ox, oy])
                pls.append({"set_id": sid, "piece_id": ty["id"], "vertices": Q.tolist()})
        g.cache.clear()
    return {"placements": pls}, added
