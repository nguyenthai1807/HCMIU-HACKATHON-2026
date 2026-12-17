"""
checker.py — Bộ kiểm định nội bộ, tính hoàn toàn bằng float64 (IEEE 754 double) với NumPy thuần.

Làm lại đúng các bước checker của BTC mô tả trong đề:
  1. Mỗi mảnh nộp: tìm phép xoay + dời khớp nhất (trừ trung bình đỉnh, góc tìm bằng số phức),
     mọi đỉnh nộp phải lệch bản khớp <= eps_fit. Mảnh bị LẬT gương hay đổi tỉ lệ sẽ lệch lớn -> bị loại.
  2. Mọi kiểm tra sau làm trên BẢN KHỚP (bản xoay chính xác của đa giác gốc).
  3. Nằm trong [0, L] x [0, W] (dung sai edge_tol).
  4. Khoảng cách Euclid giữa MỌI cặp mảnh >= need_gap (đa giác lõm, lồng nhau, hình tròn đều xử lý chính xác).
  5. Mỗi set_id đủ mọi loại mảnh, đúng quantity.

Hai chế độ:
  mode="official": đúng ngưỡng của BTC  (khe >= 1 - 1e-6, lệch đỉnh <= 1e-6, mép +-1e-6)
  mode="safe"    : chặt hơn để chắc chắn (khe >= 1 + 1e-4, lệch đỉnh <= 1e-7, mép +-1e-9)  <- solver dùng chế độ này
Không dùng Shapely ở đây: hình tròn được tính bằng công thức đúng (khoảng cách tâm–đoạn thẳng), không xấp xỉ.
"""
import math
import numpy as np

# need_gap tính TƯƠNG ĐỐI theo khe của đề (ProblemSpec.gap, mặc định 1 mm)
MODES = {
    "official": dict(gap_tol=-1e-6, eps_fit=1e-6, edge_tol=1e-6),
    "safe": dict(gap_tol=1e-4, eps_fit=1e-7, edge_tol=1e-9),
}


# ---------------- 1. Khớp phép xoay + dời (giống checker BTC) ----------------
def fit_rigid(P, Q):
    """P: đỉnh gốc (m,2), Q: đỉnh nộp (m,2) -> (bản khớp F, độ lệch lớn nhất)."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    p = (P[:, 0] - pc[0]) + 1j * (P[:, 1] - pc[1])
    q = (Q[:, 0] - qc[0]) + 1j * (Q[:, 1] - qc[1])
    s = np.sum(q * np.conj(p))
    rot = s / abs(s) if abs(s) > 0 else 1.0          # chỉ lấy góc, không cho đổi tỉ lệ
    f = rot * p
    F = np.column_stack([f.real + qc[0], f.imag + qc[1]])
    return F, float(np.max(np.hypot(F[:, 0] - Q[:, 0], F[:, 1] - Q[:, 1]))), float(np.angle(rot))


# ---------------- 2. Hình học khoảng cách (NumPy thuần, vector hóa) ----------------
def point_seg_min_dist(pts, A, B):
    """Khoảng cách nhỏ nhất từ tập điểm pts (n,2) tới tập đoạn thẳng A[k]->B[k]."""
    AB = B - A
    AP = pts[:, None, :] - A[None, :, :]
    den = np.einsum("kd,kd->k", AB, AB)
    t = np.clip(np.einsum("nkd,kd->nk", AP, AB) / den, 0.0, 1.0)
    D = AP - t[..., None] * AB[None]
    return float(np.sqrt(np.min(np.einsum("nkd,nkd->nk", D, D))))


def _orient(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def _on_seg(a, b, p):
    """p nằm trong hộp bao của đoạn a-b (dùng khi a, b, p thẳng hàng)."""
    return ((np.minimum(a[..., 0], b[..., 0]) <= p[..., 0]) & (p[..., 0] <= np.maximum(a[..., 0], b[..., 0])) &
            (np.minimum(a[..., 1], b[..., 1]) <= p[..., 1]) & (p[..., 1] <= np.maximum(a[..., 1], b[..., 1])))


def edges_touch_or_cross(V1, V2):
    """Có cạnh nào của V1 cắt hoặc chạm cạnh nào của V2 không.
    Xử lý riêng trường hợp thẳng hàng: hai đoạn nằm trên cùng một đường thẳng nhưng rời nhau KHÔNG tính là chạm."""
    A1, B1 = V1[:, None], np.roll(V1, -1, 0)[:, None]
    A2, B2 = V2[None], np.roll(V2, -1, 0)[None]
    A1, B1, A2, B2 = np.broadcast_arrays(A1, B1, A2, B2)
    d1, d2 = _orient(A1, B1, A2), _orient(A1, B1, B2)
    d3, d4 = _orient(A2, B2, A1), _orient(A2, B2, B1)
    proper = (((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) & (((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0)))
    touch = (((d1 == 0) & _on_seg(A1, B1, A2)) | ((d2 == 0) & _on_seg(A1, B1, B2)) |
             ((d3 == 0) & _on_seg(A2, B2, A1)) | ((d4 == 0) & _on_seg(A2, B2, B1)))
    return bool(np.any(proper | touch))


def point_in_polygon(pt, V):
    x, y = pt
    xs, ys = V[:, 0], V[:, 1]
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = ((ys > y) != (yn > y)) & (x < (xn - xs) * (y - ys) / (yn - ys) + xs)
    return bool(np.count_nonzero(hit) % 2)


def dist_poly_poly(V1, V2):
    if edges_touch_or_cross(V1, V2):
        return 0.0
    if point_in_polygon(V1[0], V2) or point_in_polygon(V2[0], V1):   # nằm trọn trong nhau
        return 0.0
    # hai đa giác rời nhau: khoảng cách nhỏ nhất luôn đạt tại một ĐỈNH của một trong hai
    return min(point_seg_min_dist(V1, V2, np.roll(V2, -1, 0)),
               point_seg_min_dist(V2, V1, np.roll(V1, -1, 0)))


def dist_circle_poly(c, r, V):
    if point_in_polygon(c, V):
        return 0.0
    d = point_seg_min_dist(np.asarray([c]), V, np.roll(V, -1, 0)) - r
    return d if d > 0 else 0.0          # d <= 0: chồng lấn hoặc đa giác nằm trong hình tròn


def dist_circle_circle(c1, r1, c2, r2):
    d = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) - r1 - r2
    return d if d > 0 else 0.0


# ---------------- 3. Kiểm tra toàn bộ lời giải ----------------
def check(problem, solution, mode="safe", max_errors=50):
    """problem: ProblemSpec (problem.load_spec) hoặc dict cũ của geometry.load_problem.
    Mọi ràng buộc (L, W, khe, góc cho phép, vùng cấm) đọc từ problem.
    solution: dict {"placements": [...]} (nên là bản ĐÃ ĐỌC LẠI từ file in ra)."""
    cfg = dict(MODES[mode])
    gap = float(problem.get("gap", 1.0))
    cfg["need_gap"] = gap + cfg["gap_tol"]
    L, W = problem["L"], problem["W"]
    zones = [np.asarray(z, dtype=np.float64) for z in (problem.get("forbidden_zones") or [])]
    zone_gap = float(getattr(problem, "zone_gap", 0.0))
    spec = {p["id"]: p for p in problem["pieces"]}
    errors, bad_sets, shapes = [], set(), []

    for k, pl in enumerate(solution.get("placements", [])):
        sid, pid = pl.get("set_id"), pl.get("piece_id")
        if not isinstance(sid, int) or pid not in spec:
            errors.append(f"#{k}: set_id không phải số nguyên hoặc piece_id lạ ({sid}, {pid})")
            bad_sets.add(sid)
            continue
        sp = spec[pid]
        if sp["kind"] == "circle":
            if "center" not in pl:
                errors.append(f"#{k} set {sid} {pid}: thiếu center"); bad_sets.add(sid); continue
            c = np.asarray(pl["center"], dtype=np.float64); r = sp["radius"]
            shapes.append((sid, pid, "C", (c, r), (c[0] - r, c[1] - r, c[0] + r, c[1] + r)))
        else:
            Q = np.asarray(pl.get("vertices", []), dtype=np.float64)
            if Q.shape != sp["verts"].shape:
                errors.append(f"#{k} set {sid} {pid}: sai số đỉnh ({len(Q)} thay vì {len(sp['verts'])})")
                bad_sets.add(sid); continue
            F, dev, theta = fit_rigid(sp["verts"], Q)
            if dev > cfg["eps_fit"]:
                errors.append(f"#{k} set {sid} {pid}: lệch bản khớp {dev:.3e} mm > {cfg['eps_fit']:g} (biến dạng/lật)")
                bad_sets.add(sid)
            allowed = sp.get("allowed")
            if allowed is not None and not any(abs(((theta - a + math.pi) % (2 * math.pi)) - math.pi) <= 1e-6
                                               for a in allowed):
                errors.append(f"#{k} set {sid} {pid}: góc xoay {math.degrees(theta):.6f}° không nằm trong tập cho phép")
                bad_sets.add(sid)
            shapes.append((sid, pid, "P", F, (F[:, 0].min(), F[:, 1].min(), F[:, 0].max(), F[:, 1].max())))
        x0, y0, x1, y1 = shapes[-1][4]
        t = cfg["edge_tol"]
        if x0 < -t or y0 < -t or x1 > L + t or y1 > W + t:
            errors.append(f"#{k} set {sid} {pid}: ra ngoài vải, bbox=({x0:.9f}, {y0:.9f}, {x1:.9f}, {y1:.9f})")
            bad_sets.add(sid)

    # Khe cắt: quét theo trục x, chỉ tính chính xác cho cặp có hộp bao (nới need) chạm nhau
    need = cfg["need_gap"]
    reach = max(need, 5.0)      # quét rộng 5 mm để còn báo được khe nhỏ nhất thực tế
    min_gap, pairs = math.inf, 0
    order = sorted(range(len(shapes)), key=lambda i: shapes[i][4][0])
    for a, i in enumerate(order):
        si = shapes[i]
        for j in order[a + 1:]:
            sj = shapes[j]
            if sj[4][0] > si[4][2] + reach:
                break
            if sj[4][1] > si[4][3] + reach or si[4][1] > sj[4][3] + reach:
                continue
            pairs += 1
            if si[2] == "P" and sj[2] == "P":
                d = dist_poly_poly(si[3], sj[3])
            elif si[2] == "C" and sj[2] == "C":
                d = dist_circle_circle(si[3][0], si[3][1], sj[3][0], sj[3][1])
            else:
                (c, r), V = (si[3], sj[3]) if si[2] == "C" else (sj[3], si[3])
                d = dist_circle_poly(c, r, V)
            min_gap = min(min_gap, d)
            if d < need:
                errors.append(f"Khe {d:.9f} mm < {need} giữa set {si[0]}/{si[1]} và set {sj[0]}/{sj[1]}")
                bad_sets.update([si[0], sj[0]])

    # Vùng cấm cố định (lỗi vải): mảnh không được chạm/chồng lên, khe >= zone_gap
    for si in shapes:
        for Z in zones:
            zb = (Z[:, 0].min(), Z[:, 1].min(), Z[:, 0].max(), Z[:, 1].max())
            if si[4][0] > zb[2] + 5 or si[4][2] < zb[0] - 5 or si[4][1] > zb[3] + 5 or si[4][3] < zb[1] - 5:
                continue
            d = dist_poly_poly(si[3], Z) if si[2] == "P" else dist_circle_poly(si[3][0], si[3][1], Z)
            if d <= 0.0 or d < zone_gap - 1e-9:
                errors.append(f"Set {si[0]}/{si[1]} chạm vùng cấm (khoảng cách {d:.6f} mm)")
                bad_sets.add(si[0])

    # Bộ đầy đủ
    need_cnt = {p["id"]: p["qty"] for p in problem["pieces"]}
    by_set = {}
    for sid, pid, *_ in shapes:
        by_set.setdefault(sid, {}).setdefault(pid, 0)
        by_set[sid][pid] += 1
    for sid, cnt in by_set.items():
        if cnt != need_cnt:
            errors.append(f"Set {sid}: không đủ hoặc thừa mảnh"); bad_sets.add(sid)

    good = [s for s in by_set if s not in bad_sets]
    n = len(good) if not errors else 0          # giả định xấu nhất: có lỗi là n = 0 (đề tự mâu thuẫn về điểm này)
    LW = L * W
    return {
        "mode": mode, "valid": not errors, "n": n, "n_sets_submitted": len(by_set),
        "n_if_drop_bad": len(good), "bad_sets": sorted(s for s in bad_sets if s is not None),
        "WA": LW - n * problem["A_set"], "utilization": n * problem["A_set"] / LW,
        "min_gap": min_gap, "pairs_checked": pairs, "errors": errors[:max_errors],
    }
