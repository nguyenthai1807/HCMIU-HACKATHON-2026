"""
raster_blf.py — Lõi Bottom-Left-Fill trên lưới, viết bằng numba.

Ý tưởng chính:
  * Lưới ô vuông cạnh r (mặc định 1 mm). Mỗi mảnh được "nới" 0.5005 mm (nửa khe dao) rồi tô lưới
    BẢO THỦ: một ô bị đánh dấu nếu tâm ô cách đa giác nới <= r*sqrt(2)/2, tức là mọi ô mà đa giác nới
    chạm vào đều bị đánh dấu. Hai mảnh có ô không trùng nhau => đa giác nới không giao nhau
    => hai mảnh thật cách nhau >= 1.001 mm. An toàn tuyệt đối, không phụ thuộc vào làm tròn.
  * Lưới lưu D[x, y] = số ô TRỐNG liên tiếp tính từ ô (x, y) đi lên. Mặt nạ mảnh lưu dạng
    "các đoạn theo cột" [lo, hi). Kiểm tra một vị trí chỉ cần so D với độ dài đoạn: O(số cột).
  * Khi một đoạn không vừa vì gặp ô bận cách d ô, có thể nhảy thẳng j += d + 1 (chứng minh trong tài liệu).
  * Lưới chỉ bị lấp thêm, không bao giờ trống lại, nên vị trí BL đầu tiên của cùng một mặt nạ
    không bao giờ lùi: lưu lại vị trí lần trước và tìm tiếp từ đó.
"""
import math
import numpy as np
from numba import njit
from shapely import Polygon, contains_xy
from shapely.geometry import Point

from .kernel_config import CFG
HALF_GAP = 0.5005          # chỉ để tương thích; giá trị thật đọc từ CFG.half_gap lúc chạy
EXTRA = 0.01               # bù sai số đa giác hóa cung tròn của buffer (cung nội tiếp hụt vào ~0.006 mm)
EDGE = 1e-5                # cách mép vải


def make_mask(Q, r, radius=None, grow=None):
    """Q: đa giác đã xoay, hộp bao bắt đầu ở (0, 0). Trả về dict mặt nạ dạng đoạn theo cột.
    grow=None: nới bảo thủ (an toàn tuyệt đối). grow khác: nới tùy ý (dùng để ĐỀ XUẤT vị trí, phải kiểm tra lại)."""
    if grow is None:
        grow = CFG.half_gap + r * math.sqrt(0.5) + EXTRA
    if radius is not None:
        # đa giác 128 cạnh BAO NGOÀI: bán kính chia cos(pi/128), không bị hụt vào như buffer thường
        shape = Point(radius, radius).buffer((radius + grow) / math.cos(math.pi / 128), quad_segs=32)
        w = h = 2.0 * radius
    else:
        shape = Polygon(Q).buffer(grow, quad_segs=16)
        w, h = float(Q[:, 0].max()), float(Q[:, 1].max())
    m = int(math.ceil(grow / r)) + 1
    na, nb = int(math.ceil(w / r)) + 2 * m + 1, int(math.ceil(h / r)) + 2 * m + 1
    xs = (np.arange(na) - m + 0.5) * r
    ys = (np.arange(nb) - m + 0.5) * r
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = contains_xy(shape, X.ravel(), Y.ravel()).reshape(na, nb)
    return _pack_mask(occ, w, h, m)


def make_mask_geom(geom, w, h, r):
    """Mặt nạ từ hình shapely bất kỳ (vd. siêu mảnh ghép cặp = MultiPolygon), hộp bao bắt đầu ở (0, 0)."""
    grow = CFG.half_gap + r * math.sqrt(0.5) + EXTRA
    shape = geom.buffer(grow, quad_segs=16)
    m = int(math.ceil(grow / r)) + 1
    na, nb = int(math.ceil(w / r)) + 2 * m + 1, int(math.ceil(h / r)) + 2 * m + 1
    xs = (np.arange(na) - m + 0.5) * r
    ys = (np.arange(nb) - m + 0.5) * r
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = contains_xy(shape, X.ravel(), Y.ravel()).reshape(na, nb)
    return _pack_mask(occ, w, h, m)


def _pack_mask(occ, w, h, m):
    """Ma trận ô -> đoạn theo cột. Các cột được SẮP THEO TỔNG ĐỘ DÀI ĐOẠN GIẢM DẦN: cột dày nhất được kiểm
    trước nên va chạm bị phát hiện sớm và bước nhảy j += d + B[...] xảy ra sớm (thứ tự cột không đổi kết quả).
    Kèm danh sách ô viền ngoài (kề 4 hướng, không thuộc mặt nạ) để chấm điểm tiếp xúc."""
    na, nb = occ.shape
    cols = []
    for a in range(na):
        col = occ[a]
        if not col.any():
            continue
        d = np.diff(np.concatenate([[0], col.view(np.int8), [0]]))
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        cols.append((int((e - s).sum()), a - m, s - m, e - m))
    cols.sort(key=lambda c: -c[0])
    col_off, lo, hi, start = [], [], [], [0]
    for _, off, s, e in cols:
        col_off.append(off); lo.extend(s); hi.extend(e); start.append(start[-1] + len(s))
    pad = np.zeros((na + 2, nb + 2), np.bool_)
    pad[1:-1, 1:-1] = occ
    dil = pad.copy()
    dil[1:, :] |= pad[:-1, :]; dil[:-1, :] |= pad[1:, :]
    dil[:, 1:] |= pad[:, :-1]; dil[:, :-1] |= pad[:, 1:]
    ex, ey = np.nonzero(dil & ~pad)
    return {
        "w": w, "h": h, "m": m,
        "col_off": np.asarray(col_off, np.int32),        # vị trí cột tương đối (có thể âm), đã sắp xếp
        "run_start": np.asarray(start, np.int32),        # chỉ số đoạn bắt đầu của mỗi cột
        "run_lo": np.asarray(lo, np.int32), "run_hi": np.asarray(hi, np.int32),
        "col_min": int(min(col_off)), "col_max": int(max(col_off)),
        "cells": int(occ.sum()),
        "ext_x": (ex - 1 - m).astype(np.int32), "ext_y": (ey - 1 - m).astype(np.int32),
    }


@njit(cache=True)
def _recompute_cols(occ, D, B, x0, x1):
    """D: số ô trống liên tiếp đi lên; B: số ô bận liên tiếp đi lên (để nhảy qua khối bận)."""
    GY = occ.shape[1]
    for x in range(max(x0, 0), min(x1, occ.shape[0])):
        run = 0
        busy = 0
        for y in range(GY - 1, -1, -1):
            if occ[x, y]:
                run = 0
                busy += 1
            else:
                run += 1
                busy = 0
            D[x, y] = run
            B[x, y] = busy


@njit(cache=True)
def _find_bl(D, B, col_off, run_start, run_lo, run_hi, P, i_start, j_start, i_max, j_max):
    """Tìm vị trí (i, j) đầu tiên theo thứ tự (i tăng, rồi j tăng) mà mặt nạ vừa. i, j: ô của gốc mảnh."""
    ncol = col_off.shape[0]
    for i in range(i_start, i_max + 1):
        j = j_start if i == i_start else 0
        while j <= j_max:
            ok = True
            for c in range(ncol):
                gx = i + P + col_off[c]
                for k in range(run_start[c], run_start[c + 1]):
                    gy = j + P + run_lo[k]
                    need = run_hi[k] - run_lo[k]
                    d = D[gx, gy]
                    if d < need:
                        # nhảy tới sau khối ô bận đầu tiên gặp phải trong cột này
                        j += d + B[gx, gy + d]
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return i, j
    return -1, -1


@njit(cache=True)
def _fits(D, col_off, run_start, run_lo, run_hi, P, i, j):
    """Trả về -1 nếu vừa; ngược lại trả về (gx, gy, d) mã hóa: d = số ô trống trước khi va chạm."""
    for c in range(col_off.shape[0]):
        gx = i + P + col_off[c]
        for k in range(run_start[c], run_start[c + 1]):
            gy = j + P + run_lo[k]
            if D[gx, gy] < run_hi[k] - run_lo[k]:
                return gx, gy, D[gx, gy]
    return -1, -1, -1


@njit(cache=True)
def _slack(D, col_off, run_start, run_lo, run_hi, P, i, j):
    """Ở vị trí vừa (i, j): còn trượt lên được bao nhiêu ô mà vẫn vừa (min dư của mọi đoạn)."""
    s = 1 << 30
    for c in range(col_off.shape[0]):
        gx = i + P + col_off[c]
        for k in range(run_start[c], run_start[c + 1]):
            v = D[gx, j + P + run_lo[k]] - (run_hi[k] - run_lo[k])
            if v < s:
                s = v
    return s


@njit(cache=True)
def _contact(occ, ext_x, ext_y, P, i, j, x_lo, x_hi, y_lo, y_hi):
    """Số ô viền ngoài của mặt nạ đang bị chiếm hoặc nằm ngoài tấm vải (điểm tiếp xúc)."""
    cnt = 0
    for k in range(ext_x.shape[0]):
        gx = i + P + ext_x[k]
        gy = j + P + ext_y[k]
        if gx < x_lo or gx >= x_hi or gy < y_lo or gy >= y_hi:
            cnt += 1
        elif occ[gx, gy]:
            cnt += 1
    return cnt


@njit(cache=True)
def _find_cands(D, B, occ, col_off, run_start, run_lo, run_hi, ext_x, ext_y, P,
                i_start, j_start, i_max, j_max, K, win, x_lo, x_hi, y_lo, y_hi):
    """Top-K ứng viên: điểm ĐÁY của các khoảng j vừa, quét các cột i từ vị trí BL đầu tiên tới i_BL + win.
    Trả về mảng (K, 3): i, j, số ô tiếp xúc; số dòng hợp lệ = cnt."""
    out = np.full((K, 3), -1, np.int64)
    cnt = 0
    i_first = -1
    for i in range(i_start, i_max + 1):
        if i_first >= 0 and i > i_first + win:
            break
        j = j_start if i == i_start else 0
        while j <= j_max:
            gx, gy, d = _fits(D, col_off, run_start, run_lo, run_hi, P, i, j)
            if gx >= 0:
                j += d + B[gx, gy + d]
                continue
            out[cnt, 0] = i; out[cnt, 1] = j
            out[cnt, 2] = _contact(occ, ext_x, ext_y, P, i, j, x_lo, x_hi, y_lo, y_hi)
            cnt += 1
            if i_first < 0:
                i_first = i
            if cnt == K:
                return out, cnt
            j += _slack(D, col_off, run_start, run_lo, run_hi, P, i, j) + 1   # bỏ qua khoảng đang vừa
    return out, cnt


@njit(cache=True)
def _paint(occ, col_off, run_start, run_lo, run_hi, P, i, j):
    for c in range(col_off.shape[0]):
        gx = i + P + col_off[c]
        for k in range(run_start[c], run_start[c + 1]):
            for y in range(j + P + run_lo[k], j + P + run_hi[k]):
                occ[gx, y] = True


class Grid:
    """Lưới tấm vải (có viền đệm P ô mỗi bên để phần nới của mảnh sát mép có chỗ nằm)."""

    def __init__(self, L, W, r, P):
        self.L, self.W, self.r, self.P = L, W, r, P
        self.NX, self.NY = int(math.floor(L / r)), int(math.floor(W / r))
        self.occ = np.zeros((self.NX + 2 * P + 2, self.NY + 2 * P + 2), dtype=np.bool_)
        self.D = np.zeros(self.occ.shape, dtype=np.int32)
        self.B = np.zeros(self.occ.shape, dtype=np.int32)
        _recompute_cols(self.occ, self.D, self.B, 0, self.occ.shape[0])
        self.cache = {}                       # (key) -> (i, j) vị trí BL lần trước

    def limits(self, mk):
        # gốc mảnh ở (i*r + EDGE, j*r + EDGE); mảnh thật phải nằm trong [0, L] x [0, W]
        i_max = int(math.floor((self.L - 2 * EDGE - mk["w"]) / self.r))
        j_max = int(math.floor((self.W - 2 * EDGE - mk["h"]) / self.r))
        return i_max, j_max

    def find(self, key, mk, i_lo=0):
        i_max, j_max = self.limits(mk)
        if i_max < 0 or j_max < 0:
            return None
        i0, j0 = self.cache.get(key, (0, 0))
        if i0 < i_lo:
            i0, j0 = i_lo, 0
        i, j = _find_bl(self.D, self.B, mk["col_off"], mk["run_start"], mk["run_lo"], mk["run_hi"],
                        self.P, i0, j0, i_max, j_max)
        if i < 0:
            self.cache[key] = (i_max + 1, 0)
            return None
        self.cache[key] = (i, j)
        return i, j

    def wall(self, mk):
        g = mk["m"] - 1
        return (self.P - g, self.P + self.NX + g, self.P - g, self.P + self.NY + g)

    def find_cands(self, key, mk, K=5, win=20):
        """Như find() (dùng cùng bộ nhớ đệm BL) nhưng trả về tối đa K ứng viên [(i, j, tiếp xúc)]."""
        first = self.find(key, mk)
        if first is None:
            return []
        i_max, j_max = self.limits(mk)
        arr, cnt = _find_cands(self.D, self.B, self.occ, mk["col_off"], mk["run_start"], mk["run_lo"],
                               mk["run_hi"], mk["ext_x"], mk["ext_y"], self.P, first[0], first[1],
                               i_max, j_max, K, win, *self.wall(mk))
        return [(int(arr[k, 0]), int(arr[k, 1]), int(arr[k, 2])) for k in range(cnt)]

    def place(self, mk, i, j):
        _paint(self.occ, mk["col_off"], mk["run_start"], mk["run_lo"], mk["run_hi"], self.P, i, j)
        x0 = i + self.P + mk["col_min"]; x1 = i + self.P + mk["col_max"] + 1
        _recompute_cols(self.occ, self.D, self.B, x0, x1)

    def origin(self, i, j):
        return i * self.r + EDGE, j * self.r + EDGE
