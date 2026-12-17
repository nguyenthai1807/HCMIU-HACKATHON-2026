"""
solver_baseline.py — Bộ giải cơ sở: xếp HỘP BAO theo kệ (shelf, thuật toán FFDH).

1. Mỗi loại mảnh được xoay về góc cho hộp bao nhỏ nhất, rồi nằm ngang (cạnh ngắn làm chiều cao).
2. Với n bộ: lấy n x (mọi mảnh của 1 bộ), xếp hộp theo chiều cao giảm dần vào các kệ dài L, kệ chồng lên nhau theo trục y.
   Giữa hai hộp luôn có khe SAFE_GAP = 1.001 mm, nên hai mảnh bên trong chắc chắn cách nhau >= 1.001 mm.
3. Tìm n lớn nhất còn xếp vừa (thử từ cận trên diện tích đi xuống).
Mục đích: chạy thông pipeline và có điểm số tham chiếu, chưa phải để tối ưu.
"""
import math
import numpy as np
from .geometry import SAFE_GAP, EDGE_MARGIN, min_area_rect_angle, rot_matrix


def _orient_pieces(problem, lying=True):
    """Trả về cho mỗi loại mảnh: (góc, đa giác đã xoay và dời về gốc, w, h)."""
    out = {}
    for p in problem["pieces"]:
        if p["kind"] == "circle":
            d = 2 * p["radius"]
            out[p["id"]] = (0.0, None, d, d)
            continue
        a = min_area_rect_angle(p["verts"])
        Q = p["verts"] @ rot_matrix(a).T
        w, h = np.ptp(Q[:, 0]), np.ptp(Q[:, 1])
        if (h > w) == lying:                     # xoay thêm 90 độ để nằm ngang (hoặc đứng)
            a += math.pi / 2
            Q = p["verts"] @ rot_matrix(a).T
            w, h = h, w
        out[p["id"]] = (a, Q - Q.min(axis=0), float(w), float(h))
    return out


def _ffdh(items, L, W):
    """items: list (h, w, key). Trả về list (key, x, y) hoặc None nếu không vừa."""
    items = sorted(items, key=lambda t: -t[0])
    shelves = []                                  # [y, height, x_cursor]
    y_top = EDGE_MARGIN
    placed = []
    for h, w, key in items:
        if w > L - 2 * EDGE_MARGIN or h > W - 2 * EDGE_MARGIN:
            return None
        for s in shelves:
            if h <= s[1] and s[2] + w <= L - EDGE_MARGIN:
                placed.append((key, s[2], s[0])); s[2] += w + SAFE_GAP
                break
        else:
            if y_top + h > W - EDGE_MARGIN:
                return None
            shelves.append([y_top, h, EDGE_MARGIN + w + SAFE_GAP])
            placed.append((key, EDGE_MARGIN, y_top))
            y_top += h + SAFE_GAP
    return placed


def solve(problem, deadline_s=None):
    """Trả về (solution dict, info dict)."""
    L, W = problem["L"], problem["W"]
    n_upper = math.floor(L * W / problem["A_set"])
    best = (0, None, None)
    for lying in (True, False):
        ori = _orient_pieces(problem, lying)
        for n in range(n_upper, best[0], -1):     # chỉ thử n lớn hơn kỷ lục hiện tại
            items = [(ori[p["id"]][3], ori[p["id"]][2], (s, p["id"], q))
                     for s in range(1, n + 1) for p in problem["pieces"] for q in range(p["qty"])]
            placed = _ffdh(items, L, W)
            if placed is not None:
                best = (n, placed, ori)
                break
    n, placed, ori = best
    spec = {p["id"]: p for p in problem["pieces"]}
    placements = []
    for (s, pid, _q), x, y in sorted(placed or [], key=lambda t: t[0]):
        a, Q, w, h = ori[pid]
        if spec[pid]["kind"] == "circle":
            r = spec[pid]["radius"]
            placements.append({"set_id": s, "piece_id": pid, "center": [x + r, y + r]})
        else:
            placements.append({"set_id": s, "piece_id": pid, "vertices": (Q + [x, y]).tolist()})
    return {"placements": placements}, {"method": "bbox-shelf-ffdh", "n": n, "n_upper": n_upper}
