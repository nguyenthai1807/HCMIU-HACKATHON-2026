"""
pairing.py — Tiền xử lý ghép cặp siêu mảnh (Pairwise Super-piece).

Với mỗi loại mảnh có quantity >= 2: mảnh A xoay theta, mảnh B xoay theta + pi (đối đầu) hoặc theta (cùng chiều).
B được trượt sát vào A (từ phải sang hoặc từ trên xuống) ở nhiều độ lệch, khoảng cách thật đo bằng shapely
phải >= PAIR_GAP. Cặp tốt nhất = tỉ lệ lấp hộp bao cao nhất = 2*A / diện tích hộp bao của cặp.
Kết quả: danh sách thành phần [(góc, dời_x, dời_y)] cho từng mảnh trong cặp, với hộp bao cặp bắt đầu ở (0, 0).
"""
import math
import numpy as np
import shapely
from shapely import Polygon

from .geometry import rot_matrix, min_area_rect_angle, polygon_area

from .kernel_config import CFG
PAIR_GAP = 1.002          # chỉ để tương thích; giá trị thật: CFG.pair_gap


def _rot(V, t):
    Q = V @ rot_matrix(t).T
    return Q - Q.min(axis=0)


def _slide(PA, QB, axis, offs, iters=18):
    """Trượt B (đã dời sao cho hộp bao ở (0,0)) theo trục axis về phía A.
    offs: các độ lệch theo trục còn lại. Trả về list (dx, dy) hợp lệ gần nhất cho mỗi độ lệch."""
    A = Polygon(PA)
    ax0, ay0, ax1, ay1 = A.bounds
    bw, bh = QB[:, 0].max(), QB[:, 1].max()
    out = []
    for o in offs:
        if axis == 0:   # B nằm bên phải A, độ lệch theo y
            far = ax1 + CFG.pair_gap + 1.0
            pos = lambda d: (far - d, o)
            dmax = far + bw   # trượt tối đa
        else:           # B nằm phía trên A, độ lệch theo x
            far = ay1 + CFG.pair_gap + 1.0
            pos = lambda d: (o, far - d)
            dmax = far + bh
        def ok(d):
            x, y = pos(d)
            return shapely.distance(A, Polygon(QB + [x, y])) >= CFG.pair_gap
        # bước thô rồi tìm nhị phân (khoảng cách không đơn điệu với hình lõm: bước thô 2 mm tránh "xuyên qua")
        lo, d, step = 0.0, 0.0, 2.0
        while d + step <= dmax and ok(d + step):
            d += step
        lo, hi = d, d + step
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if ok(mid):
                lo = mid
            else:
                hi = mid
        out.append(pos(lo))
    return out


def best_pair(V, n_off=15, extra_angles=()):
    """Trả về (fill, comps, w, h): comps = [(theta, sx, sy), (theta, sx, sy)] sao cho
    mảnh k = V @ R(theta_k).T + (sx_k, sy_k) và hộp bao của cặp bắt đầu ở (0, 0)."""
    area = polygon_area(V)
    a0 = min_area_rect_angle(V)
    thetas = sorted({round(t % (2 * math.pi), 12) for t in
                     [0, math.pi / 2, a0, a0 + math.pi / 2] + list(extra_angles)})
    best = None
    for th in thetas:
        PA = _rot(V, th)
        for flip in (math.pi, 0.0):              # đối đầu (xoay 180) hoặc cùng chiều
            QB = _rot(V, th + flip)
            aw, ah = PA[:, 0].max(), PA[:, 1].max()
            bw, bh = QB[:, 0].max(), QB[:, 1].max()
            cand = []
            cand += _slide(PA, QB, 0, np.linspace(-bh * 0.6, ah - bh * 0.4, n_off))
            cand += _slide(PA, QB, 1, np.linspace(-bw * 0.6, aw - bw * 0.4, n_off))
            for (x, y) in cand:
                QQ = QB + [x, y]
                xs0 = min(0.0, QQ[:, 0].min()); ys0 = min(0.0, QQ[:, 1].min())
                xs1 = max(aw, QQ[:, 0].max()); ys1 = max(ah, QQ[:, 1].max())
                fill = 2 * area / ((xs1 - xs0) * (ys1 - ys0))
                if best is None or fill > best[0]:
                    # đưa về dạng (theta, dời) tính từ V gốc
                    RA = V @ rot_matrix(th).T
                    RB = V @ rot_matrix(th + flip).T
                    sA = -RA.min(axis=0) - [xs0, ys0]
                    sB = -RB.min(axis=0) + [x, y] - [xs0, ys0]
                    best = (fill, [(th, sA[0], sA[1]), ((th + flip) % (2 * math.pi), sB[0], sB[1])],
                            xs1 - xs0, ys1 - ys0)
    return best


def rotate_pair(V, comps, phi):
    """Xoay cả cặp thêm góc phi; trả về comps mới với hộp bao lại bắt đầu ở (0, 0)."""
    R = rot_matrix(phi)
    pts = []
    raw = []
    for th, sx, sy in comps:
        Q = (V @ rot_matrix(th).T + [sx, sy]) @ R.T
        raw.append((th + phi, Q)); pts.append(Q)
    allp = np.vstack(pts)
    mn = allp.min(axis=0)
    out = []
    for (th, Q) in raw:
        base = V @ rot_matrix(th).T
        s = Q[0] - base[0] - mn
        out.append((th % (2 * math.pi), s[0], s[1]))
    w, h = (allp - mn).max(axis=0)
    return out, w, h


def pair_polys(V, comps):
    return [V @ rot_matrix(th).T + [sx, sy] for th, sx, sy in comps]


# ======================= v5: cụm tổng quát (cặp 2 phía, spoon-stacking 4 mảnh) =======================
def _group_bounds(polys):
    P = np.vstack(polys)
    return P.min(axis=0), P.max(axis=0)


def _slide_group(GA, GB, axis, sign, offs, iters=18):
    """GA, GB: list đa giác (đã đặt). Đưa GB ra xa về phía sign*axis của GA rồi trượt sát lại.
    Trả về list (dx, dy) cho mỗi độ lệch o theo trục còn lại."""
    A = shapely.MultiPolygon([Polygon(q) for q in GA])
    amin, amax = _group_bounds(GA)
    bmin, bmax = _group_bounds(GB)
    bw, bh = bmax - bmin
    out = []
    for o in offs:
        if axis == 0:
            start = (amax[0] + CFG.pair_gap + 1.0 - bmin[0]) if sign > 0 else (amin[0] - CFG.pair_gap - 1.0 - bmax[0])
            base = np.array([start, o - bmin[1]])
            dirv = np.array([-sign, 0.0]); dmax = (amax[0] - amin[0]) + bw + 4
        else:
            start = (amax[1] + CFG.pair_gap + 1.0 - bmin[1]) if sign > 0 else (amin[1] - CFG.pair_gap - 1.0 - bmax[1])
            base = np.array([o - bmin[0], start])
            dirv = np.array([0.0, -sign]); dmax = (amax[1] - amin[1]) + bh + 4
        Bpolys = [Polygon(q) for q in GB]

        def ok(d):
            sh = base + dirv * d
            g = shapely.MultiPolygon([shapely.affinity.translate(p, sh[0], sh[1]) for p in Bpolys])
            return shapely.distance(A, g) >= CFG.pair_gap
        d, step = 0.0, 2.0
        while d + step <= dmax and ok(d + step):
            d += step
        lo, hi = d, d + step
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if ok(mid):
                lo = mid
            else:
                hi = mid
        out.append(tuple(base + dirv * lo))
    return out


def _fill(polys, area_each):
    mn, mx = _group_bounds(polys)
    return len(polys) * area_each / float(np.prod(mx - mn)), mx - mn


def _to_comps(V, thetas, polys):
    """Đưa cụm về gốc (0,0): comps = [(theta, sx, sy)] sao cho mảnh = V @ R(theta).T + (sx, sy)."""
    mn, _ = _group_bounds(polys)
    out = []
    for th, Q in zip(thetas, polys):
        base = V @ rot_matrix(th).T
        s = Q[0] - base[0] - mn
        out.append((th % (2 * math.pi), float(s[0]), float(s[1])))
    return out


def _best_join(V, area, GA, thA, GB, thB, n_off, sides=(1,)):
    """Thử ghép GB vào GA từ các phía (sides=(1,): phải + trên; (1, -1): cả 4 phía) với n_off độ lệch.
    Với 2 cụm GIỐNG HỆT nhau (mọi trường hợp ở đây), ghép từ trái/dưới chính là ghép từ phải/trên rồi xoay
    cả cụm 180° và đổi tên 2 mảnh, nên mặc định chỉ thử phải + trên (nhanh gấp đôi, không mất nghiệm)."""
    amin, amax = _group_bounds(GA)
    bmin, bmax = _group_bounds(GB)
    aw, ah = amax - amin
    bw, bh = bmax - bmin
    best = None
    for axis in (0, 1):
        span_b = bh if axis == 0 else bw
        span_a = ah if axis == 0 else aw
        lo_a = amin[1] if axis == 0 else amin[0]
        offs = np.linspace(lo_a - span_b * 0.6, lo_a + span_a - span_b * 0.4, n_off)
        for sign in sides:
            for (dx, dy) in _slide_group(GA, GB, axis, sign, offs):
                polys = GA + [q + [dx, dy] for q in GB]
                f, wh = _fill(polys, area)
                if best is None or f > best[0]:
                    best = (f, thA + thB, polys, wh)
    return best


def best_cluster(V, W, min_gain=0.08, max_side_frac=0.6, n_off=11, solidity_spoon=0.65, n_theta=8):
    """Tìm cụm tốt nhất cho một loại mảnh. Trả về None nếu không cụm nào đạt điều kiện kích hoạt:
    fill(cụm) >= (1 + min_gain) * fill(mảnh đơn) và cạnh dài cụm <= max_side_frac * W.
    Ứng viên: cặp đối đầu (xoay 180°) và cặp cùng chiều (spoon) ở n_theta góc + góc OBB, ghép từ 4 phía;
    với mảnh độ đặc thấp (area / bao lồi < solidity_spoon): thêm cụm 4 mảnh = cặp spoon tốt nhất xếp chồng 2 lần.
    Kết quả: (fill, comps, w, h, cnt)."""
    area = polygon_area(V)
    a0 = min_area_rect_angle(V)
    Q = V @ rot_matrix(a0).T
    single = area / float(np.prod(Q.max(0) - Q.min(0)))
    solidity = area / Polygon(V).convex_hull.area
    # góc theta và theta + pi cho cùng một cụm (xoay cả cụm 180°) -> chỉ cần theta trong [0, pi)
    thetas = sorted({round(t % math.pi, 9) for t in
                     [a0, a0 + math.pi / 2] + [math.pi * k / (n_theta // 2) for k in range(n_theta // 2)]})
    cands = []
    best_spoon = None
    for th in thetas:
        PA = _rot(V, th)
        for flip in (math.pi, 0.0):
            PB = _rot(V, th + flip)
            res = _best_join(V, area, [PA], [th], [PB], [th + flip], n_off)
            if res is None:
                continue
            cands.append(res)
            if flip == 0.0 and (best_spoon is None or res[0] > best_spoon[0]):
                best_spoon = res
    if best_spoon is not None and solidity < solidity_spoon:
        f, ths, polys, wh = best_spoon
        G = [q - _group_bounds(polys)[0] for q in polys]
        res = _best_join(V, area, G, list(ths), [q.copy() for q in G], list(ths), n_off)
        if res is not None:
            cands.append(res)
    best = None
    for f, ths, polys, wh in cands:
        if max(wh) > max_side_frac * W or f < (1.0 + min_gain) * single:
            continue
        # cụm 4 phải tốt hơn cụm 2 thì mới chọn
        if best is None or f > best[0] + (0.01 if len(polys) > len(best[1]) else 0.0):
            best = (f, _to_comps(V, ths, polys), float(wh[0]), float(wh[1]), len(polys))
    return best


def rotate_group(V, comps, phi):
    """Xoay cả cụm thêm góc phi; trả về (comps mới với hộp bao bắt đầu ở (0,0), w, h)."""
    R = rot_matrix(phi)
    raw, pts = [], []
    for th, sx, sy in comps:
        Qp = (V @ rot_matrix(th).T + [sx, sy]) @ R.T
        raw.append((th + phi, Qp)); pts.append(Qp)
    allp = np.vstack(pts)
    mn = allp.min(axis=0)
    out = []
    for th, Qp in raw:
        base = V @ rot_matrix(th).T
        s = Qp[0] - base[0] - mn
        out.append((th % (2 * math.pi), float(s[0]), float(s[1])))
    w, h = (allp - mn).max(axis=0)
    return out, float(w), float(h)
