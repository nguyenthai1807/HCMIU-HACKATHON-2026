"""
geometry_kernel.py — LỚP 2: Lõi hình học & va chạm (thay thế được).

Lớp 3 (solver_v5) CHỈ gọi hình học qua module này. Muốn thay bằng lõi C++ (Clipper2 + OpenMP qua pybind11)
thì chỉ viết lại các hàm/lớp dưới đây với cùng chữ ký; problem.py, solver_v5.py, main.py không phải sửa.

Giao diện:
  configure(spec)                      ghi khe dẫn xuất từ ProblemSpec vào lõi (gọi trong MỌI tiến trình)
  RasterGrid(spec, r, P)               lưới BLF numba (RLE theo cột), tô sẵn vùng cấm; find / find_cands / place
  make_piece_mask(Q, r) / make_circle_mask(R, r) / make_group_mask(polys, r)   mặt nạ bảo thủ
  VectorEngine(spec)                   hình học chính xác (shapely STRtree / distance):
      .geom(pl)  .min_dist(g, others)  .slide(g, others, ux, uy)  .compact(sol)  .add_sets(sol, types)
      .place_items(sol, items)  (Vector BLF: lưới đề xuất + kiểm tra chính xác)
  pairing: best_cluster / rotate_group / group_polys   (ghép siêu mảnh)
"""
import math

import numpy as np
import shapely
from shapely import Polygon, MultiPolygon

from .kernel_config import CFG
from . import raster_blf as _rb
from . import compaction as _cp
from . import pairing as _pr
from .raster_blf import EDGE, EXTRA, _recompute_cols


def configure(spec):
    CFG.gap = spec.gap
    CFG.half_gap = spec.half_gap
    CFG.compact_gap = spec.compact_gap
    CFG.pair_gap = spec.gap + 0.002


# ------------------------------ Raster ------------------------------
def make_piece_mask(Q, r, grow=None):
    return _rb.make_mask(Q, r, grow=grow)


def make_circle_mask(R, r, grow=None):
    return _rb.make_mask(None, r, radius=R, grow=grow)


def make_group_mask(polys, w, h, r):
    return _rb.make_mask_geom(MultiPolygon([Polygon(q) for q in polys]), w, h, r)


class RasterGrid(_rb.Grid):
    """Lưới tấm vải theo ProblemSpec; vùng cấm được tô sẵn (bảo thủ) nên BLF không bao giờ đặt chồng lên."""

    def __init__(self, spec, r, P):
        super().__init__(spec.L, spec.W, r, P)
        if spec.forbidden_zones:
            grow = max(0.0, spec.zone_gap - CFG.half_gap) + r * math.sqrt(0.5) + EXTRA
            for Z in spec.forbidden_zones:
                g = Polygon(Z).buffer(grow, quad_segs=16)
                x0, y0, x1, y1 = g.bounds
                ix0, iy0 = int(math.floor(x0 / r)) - 1, int(math.floor(y0 / r)) - 1
                ix1, iy1 = int(math.ceil(x1 / r)) + 1, int(math.ceil(y1 / r)) + 1
                xs = (np.arange(ix0, ix1) + 0.5) * r
                ys = (np.arange(iy0, iy1) + 0.5) * r
                X, Y = np.meshgrid(xs, ys, indexing="ij")
                inside = shapely.contains_xy(g, X.ravel(), Y.ravel()).reshape(X.shape)
                gx = np.arange(ix0, ix1) + P; gy = np.arange(iy0, iy1) + P
                mx = (gx >= 0) & (gx < self.occ.shape[0]); my = (gy >= 0) & (gy < self.occ.shape[1])
                self.occ[np.ix_(gx[mx], gy[my])] |= inside[np.ix_(mx, my)]
            _recompute_cols(self.occ, self.D, self.B, 0, self.occ.shape[0])


# ------------------------------ Vector ------------------------------
class VectorEngine:
    def __init__(self, spec):
        self.spec = spec
        self.radius = {p["id"]: p.get("radius") for p in spec.pieces}
        self.zones = [Polygon(z) for z in spec.forbidden_zones]

    def geom(self, pl):
        return _cp._geom(pl, self.radius)

    def min_dist(self, g, others):
        others = [o for o in others] + [z for z in self.zones if z.distance(g) < 5]
        if not others:
            return math.inf
        return float(np.min(shapely.distance(g, np.array(others, dtype=object))))

    def inside(self, g):
        return _cp._inside(g, self.spec.L, self.spec.W)

    def slide(self, g, others, ux, uy, iters=16):
        """Quãng trượt lớn nhất theo (ux, uy) mà khoảng cách tới others vẫn >= compact_gap."""
        arr = np.array(list(others) + self.zones, dtype=object)
        return _cp._slide(g, lambda box: arr, ux, uy, self.spec.L, self.spec.W, iters)

    def compact(self, sol, deadline=None, passes=2, dirs=None, micro_rot=True):
        return _cp.compact(self.spec, sol, passes=passes, deadline=deadline,
                           dirs=dirs or _cp.DIRS, micro_rot=micro_rot)

    def add_sets(self, sol, raw_types, deadline=None, r=1.0):
        return _cp.try_add_sets(self.spec, sol, raw_types, r=r, deadline=deadline)

    @property
    def gap(self):
        return CFG.compact_gap


# ------------------------------ Ghép siêu mảnh ------------------------------
best_pair = _pr.best_pair
rotate_pair = _pr.rotate_pair
pair_polys = _pr.pair_polys
best_cluster = _pr.best_cluster
rotate_group = _pr.rotate_group
