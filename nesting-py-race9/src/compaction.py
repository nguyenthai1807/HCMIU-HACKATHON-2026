"""
compaction.py — Hậu xử lý CHÍNH XÁC (bản p4; bản trước ở src/legacy_p23/compaction.py).

  1. compact(): nén đa hướng. Mỗi mảnh lần lượt trượt theo 4 hướng (-x), (-y), (-0.707, -0.707), (-0.707, +0.707);
     bước trượt lớn nhất tìm bằng nhị phân, khoảng cách thật (shapely, float64) tới mọi mảnh lân cận phải
     >= COMPACT_GAP và mảnh phải nằm trong vải. Mảnh bị kẹt thử xoay vi mô +-1.5 độ quanh trọng tâm rồi trượt
     trái; chỉ giữ phép xoay nếu mảnh lùi trái được thêm > 0.5 mm.
     Mọi phép biến đổi là xoay + dời CỨNG nên đa giác vẫn khớp đa giác gốc (checker khớp lại được).
  2. try_add_sets(): thêm bộ trọn vẹn bằng "lưới đề xuất + kiểm tra vector":
     lưới chỉ nới ~0.51 mm (KHÔNG cộng phần bảo thủ r*sqrt(2)/2) nên không lấp mất khe vừa nén;
     mỗi vị trí đề xuất (top-K) được kiểm tra chính xác bằng shapely trước khi nhận.
"""
import math
import time
import numpy as np
import shapely
from shapely import Polygon, Point
from shapely.affinity import rotate as _srotate, translate as _stranslate

from .raster_blf import Grid, HALF_GAP, EXTRA, EDGE, make_mask, _recompute_cols
from .geometry import rot_matrix

from .kernel_config import CFG
COMPACT_GAP = 1.0005      # chỉ để tương thích; giá trị thật: CFG.compact_gap
DIRS = [(-1.0, 0.0), (0.0, -1.0), (-math.sqrt(0.5), -math.sqrt(0.5)), (-math.sqrt(0.5), math.sqrt(0.5))]
MICRO_ROT = 1.5           # độ


def _geom(pl, radius):
    if "center" in pl:
        return Point(pl["center"]).buffer(radius[pl["piece_id"]] / math.cos(math.pi / 256), quad_segs=64)
    return Polygon(pl["vertices"])


def _zones(problem):
    return [Polygon(z) for z in problem.get("forbidden_zones", []) or []]


def _shift(pl, dx, dy):
    if "center" in pl:
        pl["center"] = [pl["center"][0] + dx, pl["center"][1] + dy]
    else:
        V = np.asarray(pl["vertices"]) + [dx, dy]
        pl["vertices"] = V.tolist()


def _rotate_pl(pl, deg, cx, cy):
    """Xoay cứng các đỉnh quanh (cx, cy) bằng float64."""
    V = np.asarray(pl["vertices"]) - [cx, cy]
    pl["vertices"] = (V @ rot_matrix(math.radians(deg)).T + [cx, cy]).tolist()


def _room(b, ux, uy, L, W):
    """Quãng đường tối đa theo hướng (ux, uy) trước khi chạm mép vải."""
    room = float("inf")
    if ux < 0:
        room = min(room, (b[0] - EDGE) / -ux)
    if ux > 0:
        room = min(room, (L - EDGE - b[2]) / ux)
    if uy < 0:
        room = min(room, (b[1] - EDGE) / -uy)
    if uy > 0:
        room = min(room, (W - EDGE - b[3]) / uy)
    return max(0.0, room)


def _inside(g, L, W):
    b = g.bounds
    return b[0] >= 0.5 * EDGE and b[1] >= 0.5 * EDGE and b[2] <= L - 0.5 * EDGE and b[3] <= W - 0.5 * EDGE


def _slide(g, others_fn, ux, uy, L, W, iters):
    """Quãng trượt hợp lệ lớn nhất theo (ux, uy); 0 nếu không trượt được."""
    b = g.bounds
    room = _room(b, ux, uy, L, W)
    if room <= 1e-4:
        return 0.0
    sweep = shapely.box(min(b[0], b[0] + ux * room) - 2, min(b[1], b[1] + uy * room) - 2,
                        max(b[2], b[2] + ux * room) + 2, max(b[3], b[3] + uy * room) + 2)
    arr = others_fn(sweep)

    def ok(d):
        gg = _stranslate(g, ux * d, uy * d)
        return len(arr) == 0 or float(np.min(shapely.distance(gg, arr))) >= CFG.compact_gap

    if ok(room):
        return room
    lo, hi = 0.0, room
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo if lo > 1e-3 else 0.0


def compact(problem, sol, passes=2, iters=14, deadline=None, dirs=DIRS, micro_rot=True, x_from=None):
    """x_from: chỉ di chuyển mảnh có mép phải >= x_from (các mảnh khác đứng yên làm vật cản)."""
    L, W = problem["L"], problem["W"]
    radius = {p["id"]: p.get("radius") for p in problem["pieces"]}
    pls = [dict(p) for p in sol["placements"]]
    geoms = [_geom(p, radius) for p in pls]
    static = _zones(problem)                     # vùng cấm cố định trên vải (ProblemSpec.forbidden_zones)
    moved_total = 0.0

    def others_of(k):
        def fn(box):
            return np.array([geoms[j] for j in range(len(geoms)) if j != k and geoms[j].intersects(box)]
                            + [z for z in static if z.intersects(box)], dtype=object)
        return fn

    def clear(k, gg):
        arr = others_of(k)(shapely.box(*gg.bounds).buffer(2.0))
        return len(arr) == 0 or float(np.min(shapely.distance(gg, arr))) >= CFG.compact_gap

    for _ in range(passes):
        for (ux, uy) in dirs:
            # mảnh đi đầu theo hướng trượt (vd. trượt trái: mảnh trái nhất) được xử lý trước
            order = sorted(range(len(pls)), key=lambda k: -(ux * geoms[k].bounds[0] + uy * geoms[k].bounds[1]))
            for k in order:
                if deadline is not None and time.time() > deadline:
                    return {"placements": pls}, moved_total
                if x_from is not None and geoms[k].bounds[2] < x_from:
                    continue
                d = _slide(geoms[k], others_of(k), ux, uy, L, W, iters)
                if d > 0:
                    _shift(pls[k], ux * d, uy * d)
                    geoms[k] = _stranslate(geoms[k], ux * d, uy * d)
                    moved_total += d
        if not micro_rot:
            continue
        for k in sorted(range(len(pls)), key=lambda k: geoms[k].bounds[0]):
            if deadline is not None and time.time() > deadline:
                return {"placements": pls}, moved_total
            if "center" in pls[k]:
                continue
            g = geoms[k]
            c = g.centroid
            best = None
            for deg in (MICRO_ROT, -MICRO_ROT):
                gr = _srotate(g, deg, origin=c)
                if not _inside(gr, L, W) or not clear(k, gr):
                    continue
                d = _slide(gr, others_of(k), -1.0, 0.0, L, W, iters)
                if d > 0.5 and (best is None or d > best[0]):
                    best = (d, deg)
            if best is None:
                continue
            d, deg = best
            old = pls[k]["vertices"]
            _rotate_pl(pls[k], deg, c.x, c.y)
            _shift(pls[k], -d, 0.0)
            gn = Polygon(pls[k]["vertices"])
            # kiểm tra lại bằng đa giác thật (xoay bằng numpy) trước khi nhận
            if _inside(gn, L, W) and clear(k, gn):
                geoms[k] = gn
                moved_total += d
            else:
                pls[k]["vertices"] = old
    return {"placements": pls}, moved_total


def rasterize_existing(grid, problem, sol, grow=None, deadline=None):
    """Tô lưới từ các mảnh đã đặt ở tọa độ chính xác bất kỳ.
    grow=None: nới bảo thủ (an toàn tuyệt đối); grow=g: chỉ nới g mm (dùng để đề xuất, phải kiểm tra lại)."""
    r, P = grid.r, grid.P
    radius = {p["id"]: p.get("radius") for p in problem["pieces"]}
    if grow is None:
        grow = CFG.half_gap + r * math.sqrt(0.5) + EXTRA
    items = [_geom(pl, radius) for pl in sol["placements"]] + _zones(problem)
    for geom in items:
        if deadline is not None and time.time() > deadline:
            return False
        g = geom.buffer(grow, quad_segs=16)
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
        grid.occ[np.ix_(gx[mx], gy[my])] |= inside[np.ix_(mx, my)]
    _recompute_cols(grid.occ, grid.D, grid.B, 0, grid.occ.shape[0])
    return True


def build_ptypes(raw_types, r, grow=None, extra_angles=0):
    """Mặt nạ ĐỀ XUẤT (nới `grow`, không bảo thủ) cho mỗi loại mảnh x mỗi góc.
    extra_angles > 0: thêm các góc đều nhau (dùng khi xếp lại trong Ruin & Recreate)."""
    if grow is None:
        grow = CFG.half_gap + 0.01
    types = []
    for ty in raw_types:
        if ty["circle"] is not None:
            types.append({**ty, "pm": [make_mask(None, r, radius=ty["circle"], grow=grow)],
                          "pang": [0.0], "pshift": [np.zeros(2)]})
            continue
        angs = list(ty["angles"])
        if extra_angles and ty.get("free_rotation", True):
            for k in range(extra_angles):
                t = 2 * math.pi * k / extra_angles
                if all(abs(((t - u + math.pi) % (2 * math.pi)) - math.pi) > 1e-6 for u in angs):
                    angs.append(t)
        masks, shifts = [], []
        for th in angs:
            Q = ty["verts"] @ rot_matrix(th).T
            sh = -Q.min(axis=0)
            masks.append(make_mask(Q + sh, r, grow=grow)); shifts.append(sh)
        types.append({**ty, "pm": masks, "pang": angs, "pshift": shifts})
    return types


class VectorBLF:
    """BLF "lưới đề xuất + kiểm tra vector": lưới chỉ nới ~half_gap (không bảo thủ) để đề xuất top-K vị trí,
    mỗi vị trí phải qua kiểm tra chính xác bằng shapely (khoảng cách >= compact_gap, nằm trong vải)."""

    def __init__(self, problem, placements, ptypes, r=1.0, grow=None, deadline=None, x_from=None, K=8, win_mm=30.0):
        self.problem, self.types, self.r, self.K = problem, ptypes, r, K
        self.L, self.W = problem["L"], problem["W"]
        self.radius = {p["id"]: p.get("radius") for p in problem["pieces"]}
        grow = CFG.half_gap + 0.01 if grow is None else grow
        P = max(mk["m"] for ty in ptypes for mk in ty["pm"]) + 2
        self.g = Grid(self.L, self.W, r, P)
        self.pls = list(placements)
        self.geoms = [_geom(p, self.radius) for p in self.pls] + _zones(problem)
        sub = self.pls if x_from is None else [pl for pl, gg in zip(self.pls, self.geoms) if gg.bounds[2] >= x_from - 5]
        self.ok = rasterize_existing(self.g, problem, {"placements": sub}, grow=grow, deadline=deadline)
        self.win = max(1, int(round(win_mm / r)))
        self.i_lo = 0 if x_from is None else max(0, int((x_from - 60) / r))

    def _make_pl(self, t, a, i, j, sid):
        ty = self.types[t]; r = self.r
        ox, oy = i * r + EDGE, j * r + EDGE
        if ty["circle"] is not None:
            return {"set_id": sid, "piece_id": ty["id"], "center": [ox + ty["circle"], oy + ty["circle"]]}
        Q = ty["verts"] @ rot_matrix(ty["pang"][a]).T + ty["pshift"][a] + np.array([ox, oy])
        return {"set_id": sid, "piece_id": ty["id"], "vertices": Q.tolist()}

    def _exact_ok(self, gg):
        if not _inside(gg, self.L, self.W):
            return False
        bb = gg.bounds
        near = [h for h in self.geoms if h.bounds[0] < bb[2] + 2 and h.bounds[2] > bb[0] - 2
                and h.bounds[1] < bb[3] + 2 and h.bounds[3] > bb[1] - 2]
        return not near or float(np.min(shapely.distance(gg, np.array(near, dtype=object)))) >= CFG.compact_gap

    def place(self, t, sid):
        """Đặt 1 mảnh loại t (vị trí BL hợp lệ đầu tiên trên mọi góc). Trả về placement hoặc None."""
        best = None
        for a, mk in enumerate(self.types[t]["pm"]):
            key = (t, a)
            if self.i_lo and key not in self.g.cache:
                self.g.cache[key] = (self.i_lo, 0)
            for (i, j, _c) in self.g.find_cands(key, mk, self.K, self.win):
                if best is not None and (i, j) >= best[0]:
                    break
                pl = self._make_pl(t, a, i, j, sid)
                gg = _geom(pl, self.radius)
                if self._exact_ok(gg):
                    best = ((i, j), a, pl, gg)
                    break
        if best is None:
            return None
        (i, j), a, pl, gg = best
        self.g.place(self.types[t]["pm"][a], i, j)
        self.pls.append(pl); self.geoms.append(gg)
        return pl

    def snapshot(self):
        return (self.g.occ.copy(), self.g.D.copy(), self.g.B.copy(), len(self.pls), len(self.geoms))

    def restore(self, snap):
        self.g.occ, self.g.D, self.g.B, npl, ng = snap
        del self.pls[npl:]; del self.geoms[ng:]
        self.g.cache.clear()


def try_add_sets(problem, sol, raw_types, r=1.0, deadline=None, grow=None, K=8, win_mm=30.0, ptypes=None):
    """Thêm bộ trọn vẹn bằng VectorBLF. raw_types: từ solver prepare_single (cần verts/angles/circle/qty/area)."""
    if deadline is not None and time.time() > deadline:
        return sol, 0
    ptypes = ptypes or build_ptypes(raw_types, r, grow)
    vb = VectorBLF(problem, sol["placements"], ptypes, r, grow, deadline, K=K, win_mm=win_mm)
    if not vb.ok:
        return sol, 0
    n0 = len({pl["set_id"] for pl in sol["placements"]})
    added = 0
    one_set = sorted([t for t in range(len(ptypes)) for _ in range(ptypes[t]["qty"])], key=lambda t: -ptypes[t]["area"])
    while deadline is None or time.time() < deadline:
        snap = vb.snapshot()
        ok_set = True
        for t in one_set:
            if (deadline is not None and time.time() > deadline) or vb.place(t, n0 + added + 1) is None:
                ok_set = False; break
        if not ok_set:
            vb.restore(snap)
            break
        added += 1
        vb.g.cache.clear()
    return {"placements": vb.pls}, added
