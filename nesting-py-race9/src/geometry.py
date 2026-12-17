"""Hình học cơ bản dùng chung: đọc đề, diện tích, xoay, hộp bao, hình tròn xấp xỉ TỪ NGOÀI."""
import json
import math
import numpy as np

GAP = 1.0            # khe dao cắt của đề
SAFE_GAP = 1.001     # khe solver dùng = 2 x 0.5005 mm (dư 0.001 mm)
EDGE_MARGIN = 1e-5   # cách mép vải 1e-5 mm: đặt đúng 0 có thể ra -1e-12 sau khi checker khớp lại


def load_problem(path):
    """Đọc file đề -> dict {L, W, pieces:[{id, qty, kind, verts|radius, area}], A_set}."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    pieces = []
    for p in raw["pieces"]:
        item = {"id": p["id"], "qty": int(p["quantity"])}
        if "radius" in p:
            r = float(p["radius"])
            item.update(kind="circle", radius=r, area=math.pi * r * r)
        else:
            V = np.asarray(p["vertices"], dtype=np.float64)
            item.update(kind="poly", verts=V, area=polygon_area(V))
        pieces.append(item)
    A_set = sum(p["qty"] * p["area"] for p in pieces)
    return {"L": raw["L"], "W": raw["W"], "pieces": pieces, "A_set": A_set, "raw": raw}


def polygon_area(V):
    """Diện tích có dấu (công thức dây giày). CCW -> dương."""
    x, y = V[:, 0], V[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def rot_matrix(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def transform(V, theta, tx, ty):
    """Q = T + Rot(theta) * P  (đúng công thức của đề)."""
    return V @ rot_matrix(theta).T + np.array([tx, ty])


def bbox(V):
    return V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()


def convex_hull(V):
    """Andrew monotone chain, trả về đỉnh bao lồi CCW."""
    pts = sorted(map(tuple, V))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def min_area_rect_angle(V):
    """Góc xoay làm hộp bao nhỏ nhất (thử hướng của từng cạnh bao lồi)."""
    H = convex_hull(V)
    E = np.roll(H, -1, axis=0) - H
    angles = np.unique(np.round(np.mod(-np.arctan2(E[:, 1], E[:, 0]), math.pi / 2), 12))
    best, best_area = 0.0, math.inf
    for a in angles:
        Q = H @ rot_matrix(a).T
        w, h = np.ptp(Q[:, 0]), np.ptp(Q[:, 1])
        if w * h < best_area:
            best, best_area = float(a), w * h
    return best


def circle_polygon_outer(cx, cy, r, n=64):
    """Đa giác n cạnh BAO NGOÀI hình tròn (bán kính đỉnh = r / cos(pi/n)).
    Shapely buffer(r) cho đa giác NỘI tiếp -> hụt vào trong r*(1-cos(pi/n)), với r = 500 và 64 cạnh là ~0.6 mm,
    nên cộng cố định 0.05 mm KHÔNG đủ cho hình tròn lớn. Dùng hàm này khi cần đa giác thay hình tròn trong solver."""
    R = r / math.cos(math.pi / n)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([cx + R * np.cos(t), cy + R * np.sin(t)])
