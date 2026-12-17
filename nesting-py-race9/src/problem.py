"""
problem.py — LỚP 1: Đặc tả bài toán & ràng buộc nghiệp vụ (ProblemSpec).

Mọi con số của đề (L, W, khe dao, tập góc cho phép, vùng cấm trên vải) CHỈ nằm ở đây.
Các lớp thuật toán (geometry_kernel, solver_v5) và checker đều đọc từ ProblemSpec.

Khi Vòng Chung kết thêm ràng buộc mới, chỉ cần sửa lớp này:
  * Canh sợi / giới hạn góc xoay -> sửa allowed_angles() (hoặc thêm khóa "allowed_angles" vào JSON đề).
  * Vùng lỗi vải cố định        -> thêm khóa "forbidden_zones" vào JSON đề (danh sách đa giác).
  * Khe dao khác 1 mm           -> khóa "gap" trong JSON đề.

ProblemSpec kế thừa dict để các module cũ (checker, compaction, visualizer) vẫn đọc được problem["L"]...
"""
import json
import math

import numpy as np

DEFAULT_GAP = 1.0          # khe dao của đề (mm) khi JSON không ghi
EDGE_MARGIN = 1e-5         # cách mép vải: đặt đúng 0 có thể ra -1e-12 sau khi checker khớp lại


def polygon_area(V):
    x, y = V[:, 0], V[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


class PieceSpec(dict):
    """Một loại mảnh: id, qty, kind ('poly' | 'circle'), verts | radius, area, allowed (góc rad hoặc None)."""

    @property
    def id(self):
        return self["id"]

    @property
    def qty(self):
        return self["qty"]

    @property
    def area(self):
        return self["area"]


class ProblemSpec(dict):
    def __init__(self, raw):
        super().__init__()
        self.raw = raw
        self.L = float(raw["L"])
        self.W = float(raw["W"])
        self.gap = float(raw.get("gap", DEFAULT_GAP))
        self.zone_gap = float(raw.get("zone_gap", 0.0))      # khe tối thiểu tới vùng cấm (mặc định chỉ cần không chạm)
        pieces = []
        for p in raw["pieces"]:
            item = PieceSpec(id=p["id"], qty=int(p["quantity"]))
            if "radius" in p:
                r = float(p["radius"])
                item.update(kind="circle", radius=r, area=math.pi * r * r)
            else:
                V = np.asarray(p["vertices"], dtype=np.float64)
                item.update(kind="poly", verts=V, area=polygon_area(V))
            angs = p.get("allowed_angles")                     # độ, tùy chọn (canh sợi)
            item["allowed"] = None if angs is None else [math.radians(float(a)) for a in angs]
            pieces.append(item)
        self.pieces = pieces
        self.A_set = sum(p["qty"] * p["area"] for p in pieces)
        self.forbidden_zones = [np.asarray(z, dtype=np.float64) for z in raw.get("forbidden_zones", [])]
        # khóa kiểu dict cho code cũ
        self.update(L=self.L, W=self.W, pieces=pieces, A_set=self.A_set, raw=raw, gap=self.gap,
                    forbidden_zones=self.forbidden_zones)

    # ---------------- ràng buộc ----------------
    def allowed_angles(self, piece_id):
        """None = xoay tự do (solver tự chọn tập góc ứng viên). List = chỉ các góc này (rad)."""
        for p in self.pieces:
            if p["id"] == piece_id:
                return p["allowed"]
        raise KeyError(piece_id)

    def angle_ok(self, piece_id, theta, tol=1e-6):
        allowed = self.allowed_angles(piece_id)
        if allowed is None:
            return True
        return any(abs(((theta - a + math.pi) % (2 * math.pi)) - math.pi) <= tol for a in allowed)

    @property
    def n_upper(self):
        return int(self.L * self.W // self.A_set)

    @property
    def half_gap(self):
        """Nửa khe solver dùng để nới mảnh: 2 mảnh nới half_gap không giao nhau => cách nhau >= gap + 0.001."""
        return 0.5 * self.gap + 0.0005

    @property
    def compact_gap(self):
        """Khe tối thiểu khi nén/kiểm tra vector (checker 'safe' cần gap + 1e-4)."""
        return self.gap + 0.0005


def load_spec(path):
    with open(path, encoding="utf-8") as f:
        return ProblemSpec(json.load(f))
