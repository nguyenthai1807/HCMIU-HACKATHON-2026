"""
solver_optimized.py — Engine tối ưu: BLF đa góc trên lưới bảo thủ + tìm kiếm ngẫu nhiên đa tiến trình.

Luồng chạy của solve():
  1. Tiền xử lý (mỗi tiến trình tự làm, ~0.5 s): mỗi loại mảnh x mỗi góc ứng viên -> mặt nạ lưới (raster_blf.make_mask).
     Góc ứng viên: 0/90/180/270 độ + 4 góc của hộp bao nhỏ nhất + (tùy chọn) các góc đều nhau.
  2. Mỗi tiến trình chạy liên tục các "lượt thử" cho tới hết giờ:
       - mục tiêu T = kỷ lục hiện tại + 1 bộ;
       - xếp T bộ theo thứ tự diện tích giảm dần (có nhiễu ngẫu nhiên), mỗi mảnh thử các góc cho phép
         và chọn vị trí BL làm mép phải nhỏ nhất;
       - n đạt được = min theo loại (số mảnh đặt được // quantity); bỏ lượt sớm khi chắc chắn không vượt kỷ lục.
     Thứ tự tốt nhất được giữ lại và đột biến (đổi chỗ vài mảnh, đổi tập góc) như một dạng Simulated Annealing
     chỉ nhận lời giải không tệ hơn (late acceptance).
  3. Gom kết quả các tiến trình, chọn n lớn nhất; tính tọa độ cuối từ ĐA GIÁC GỐC bằng phép xoay + dời float64.
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..geometry import min_area_rect_angle, rot_matrix, polygon_area
from .raster_blf import make_mask, Grid


# ------------------------- tiền xử lý -------------------------
def _candidate_angles(V, n_uniform):
    a = min_area_rect_angle(V)
    angs = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2] + [(a + k * math.pi / 2) % (2 * math.pi) for k in range(4)]
    if n_uniform:
        angs += [2 * math.pi * k / n_uniform for k in range(n_uniform)]
    out = []
    for t in angs:
        if all(abs(((t - u + math.pi) % (2 * math.pi)) - math.pi) > 1e-9 for u in out):
            out.append(t)
    return out


def prepare(raw, r, n_uniform):
    types = []
    for p in raw["pieces"]:
        q = int(p["quantity"])
        if "radius" in p:
            R = float(p["radius"])
            mk = make_mask(None, r, radius=R)
            types.append({"id": p["id"], "qty": q, "area": math.pi * R * R, "circle": R,
                          "angles": [0.0], "shift": [np.zeros(2)], "masks": [mk]})
            continue
        V = np.asarray(p["vertices"], np.float64)
        angs = _candidate_angles(V, n_uniform)
        masks, shifts = [], []
        for t in angs:
            Q = V @ rot_matrix(t).T
            sh = -Q.min(axis=0)
            masks.append(make_mask(Q + sh, r)); shifts.append(sh)
        types.append({"id": p["id"], "qty": q, "area": polygon_area(V), "circle": None,
                      "angles": angs, "shift": shifts, "masks": masks, "verts": V})
    return types


# ------------------------- một lượt xếp -------------------------
def run_trial(raw, types, r, order, allowed, target, best_n, P, crit=1):
    """order: danh sách chỉ số loại mảnh theo thứ tự đặt. allowed[t]: các chỉ số góc được dùng.
    Trả về (n, placements[(t, a, i, j)])."""
    g = Grid(raw["L"], raw["W"], r, P)
    placed_cnt = [0] * len(types)
    remaining = [types[t]["qty"] * target for t in range(len(types))]
    dead = [False] * len(types)
    out = []
    for t in order:
        remaining[t] -= 1
        if dead[t]:
            continue
        best = None
        for a in allowed[t]:
            mk = types[t]["masks"][a]
            pos = g.find((t, a), mk)
            if pos is None:
                continue
            if crit == 0:      # mép phải nhỏ nhất
                sc = (pos[0] * r + mk["w"], pos[1])
            elif crit == 1:    # điểm BL thuần
                sc = (pos[0], pos[1])
            else:              # tâm hộp bao gần trái nhất, phạt nhẹ chiều cao
                sc = (pos[0] * r + 0.5 * mk["w"] + 0.05 * (pos[1] * r + mk["h"]), pos[1])
            if best is None or sc < best[0]:
                best = (sc, a, pos)
        if best is None:
            dead[t] = True
            # n tối đa còn có thể đạt được
            n_possible = min(placed_cnt[k] // types[k]["qty"] if dead[k]
                             else (placed_cnt[k] + remaining[k] + 1) // types[k]["qty"] for k in range(len(types)))
            if n_possible <= best_n:
                return n_possible, None
            continue
        _, a, (i, j) = best
        g.place(types[t]["masks"][a], i, j)
        placed_cnt[t] += 1
        out.append((t, a, i, j))
    n = min(placed_cnt[k] // types[k]["qty"] for k in range(len(types)))
    return n, out


def run_tile_trial(raw, types, r, order_one, allowed, k, target, best_n, P, crit=1):
    """Khối lặp: xếp k bộ vào đầu dải, nhân bản khối dọc theo chiều dài, rồi BLF lấp các bộ còn lại."""
    g = Grid(raw["L"], raw["W"], r, P)
    tile = []
    for t in order_one:                       # order_one: thứ tự cho k bộ
        best = None
        for a in allowed[t]:
            mk = types[t]["masks"][a]
            pos = g.find((t, a), mk)
            if pos is None:
                continue
            sc = (pos[0], pos[1]) if crit == 1 else (pos[0] * r + mk["w"], pos[1])
            if best is None or sc < best[0]:
                best = (sc, a, pos)
        if best is None:
            return 0, None
        _, a, (i, j) = best
        g.place(types[t]["masks"][a], i, j); tile.append((t, a, i, j))
    cols = np.where(g.occ.any(axis=1))[0]
    span = int(cols.max() - cols.min() + 1)
    out = list(tile)
    c = 1
    while True:                                # nhân bản khối khi còn vừa tấm vải
        cand = [(t, a, i + c * span, j) for (t, a, i, j) in tile]
        if any(g.limits(types[t]["masks"][a])[0] < i for (t, a, i, j) in cand):
            break
        for (t, a, i, j) in cand:
            g.place(types[t]["masks"][a], i, j)
        out += cand; c += 1
    g.cache.clear()
    placed_cnt = [0] * len(types)
    for (t, a, i, j) in out:
        placed_cnt[t] += 1
    extra = max(0, target - c * k)
    if extra:
        for t in _base_order(types, extra):
            best = None
            for a in allowed[t]:
                mk = types[t]["masks"][a]
                pos = g.find((t, a), mk)
                if pos is None:
                    continue
                sc = (pos[0], pos[1]) if crit == 1 else (pos[0] * r + mk["w"], pos[1])
                if best is None or sc < best[0]:
                    best = (sc, a, pos)
            if best is None:
                continue
            _, a, (i, j) = best
            g.place(types[t]["masks"][a], i, j); out.append((t, a, i, j)); placed_cnt[t] += 1
    n = min(placed_cnt[q] // types[q]["qty"] for q in range(len(types)))
    return n, out


def _base_order(types, target):
    items = [t for t in range(len(types)) for _ in range(types[t]["qty"] * target)]
    return sorted(items, key=lambda t: -types[t]["area"])


# ------------------------- tiến trình con -------------------------
def _make_order(types, target, rng, noise, by_set):
    if by_set:          # xếp từng bộ một (trong bộ: lớn trước)
        one = sorted([t for t in range(len(types)) for _ in range(types[t]["qty"])],
                     key=lambda t: -types[t]["area"] * (1 + noise * rng.standard_normal()))
        return one * target
    key = {t: types[t]["area"] * (1 + noise * rng.standard_normal()) for t in range(len(types))}
    return sorted(_base_order(types, target), key=lambda t: -key[t])


def worker(raw, seed, time_limit, r, n_uniform, start_time, crit=1):
    rng = np.random.default_rng(seed)
    t_end = start_time + time_limit
    types = prepare(raw, r, n_uniform)
    P = max(mk["m"] for ty in types for mk in ty["masks"]) + 2
    A_set = sum(ty["area"] * ty["qty"] for ty in types)
    n_upper = int(raw["L"] * raw["W"] // A_set)
    full = [list(range(len(ty["angles"]))) for ty in types]
    best_n, best_pl, best_allowed = 0, [], full
    trials = 0
    # Pha 1: tìm nhị phân số bộ mục tiêu với thứ tự diện tích giảm dần (tất định).
    # Lượt thất bại vẫn cho một lời giải hợp lệ với n < T (cận dưới), và thường bị dừng sớm nên rẻ.
    last = 0.0
    lo, hi = 0, n_upper + 1                      # lo: đạt được chắc chắn, hi: đã thất bại
    T = max(1, int(0.72 * n_upper))
    while time.time() + 1.2 * last < t_end and hi - lo > 1:
        trials += 1
        t0 = time.time()
        n, pl = run_trial(raw, types, r, _make_order(types, T, rng, 0.0, False), full, T, lo, P, crit)
        last = max(last, time.time() - t0)       # lượt bị dừng sớm thì ngắn, lượt đầy đủ thì dài: lấy lớn nhất
        if pl is not None and n > best_n:
            best_n, best_pl = n, pl
        lo = max(lo, best_n)
        if n >= T:
            lo = max(lo, T)
        else:
            hi = min(hi, T)
        T = (lo + hi) // 2 if hi - lo > 1 else lo
    # Pha 2: thử T = kỷ lục + 1 với thứ tự/góc bị xáo trộn
    while time.time() + 1.2 * last < t_end and best_n < n_upper:
        trials += 1
        t0 = time.time()
        T = best_n + 1
        allowed = full
        if rng.random() < 0.5:
            allowed = [list(x) for x in full]
            for t in range(len(types)):
                if len(full[t]) > 1 and rng.random() < 0.3:
                    k = int(rng.integers(1, len(full[t]) + 1))
                    allowed[t] = sorted(rng.choice(full[t], size=k, replace=False).tolist())
        order = _make_order(types, T, rng, float(rng.uniform(0.0, 0.25)), rng.random() < 0.15)
        n, pl = run_trial(raw, types, r, order, allowed, T, best_n, P, crit)
        last = max(last * 0.5, time.time() - t0)
        if pl is not None and n > best_n:
            best_n, best_pl, best_allowed = n, pl, allowed
    return {"n": best_n, "placements": best_pl, "trials": trials, "seed": seed, "r": r,
            "n_uniform": n_uniform, "crit": crit}


# ------------------------- dựng output -------------------------
def build_solution(raw, res):
    types = prepare(raw, res["r"], res["n_uniform"])
    n = res["n"]
    per_type = {}
    for t, a, i, j in res["placements"]:
        per_type.setdefault(t, []).append((a, i, j))
    placements = []
    r = res["r"]
    from .raster_blf import EDGE
    for t, ty in enumerate(types):
        lst = per_type.get(t, [])[: n * ty["qty"]]
        for k, (a, i, j) in enumerate(lst):
            sid = k // ty["qty"] + 1
            ox, oy = i * r + EDGE, j * r + EDGE
            if ty["circle"] is not None:
                R = ty["circle"]
                placements.append({"set_id": sid, "piece_id": ty["id"], "center": [ox + R, oy + R]})
            else:
                th = ty["angles"][a]
                Q = ty["verts"] @ rot_matrix(th).T + ty["shift"][a] + np.array([ox, oy])
                placements.append({"set_id": sid, "piece_id": ty["id"], "vertices": Q.tolist()})
    return {"placements": placements}


def solve(problem, time_limit=20.0, workers=None, r=1.0, n_uniform=8):
    """Giao diện giống solver_baseline.solve: trả về (solution, info)."""
    raw = problem["raw"]
    workers = workers or os.cpu_count()
    start = time.time()
    reserve = max(3.0, 0.15 * time_limit)        # dành cho nén + thêm bộ + ghi file + tự kiểm tra
    budget = max(1.0, time_limit - reserve)
    configs = []
    for w in range(workers):
        # trộn cấu hình giữa các tiến trình: có/không 8 góc đều; phần lớn dùng BL thuần, 1/4 dùng tiêu chí trọng tâm
        nu = n_uniform if w % 2 == 0 else 0
        crit = 2 if w % 4 == 3 else 1
        configs.append((raw, 1000 + w, budget, r, nu, start, crit))
    if workers == 1:
        results = [worker(*configs[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(worker, *zip(*configs)))
    best = max(results, key=lambda x: x["n"])
    sol = build_solution(raw, best)
    # Hậu xử lý chính xác: nén cục bộ rồi thử nhét thêm bộ trọn vẹn. Mỗi bước phải qua checker mới được giữ.
    from .compaction import compact, try_add_sets
    from ..checker import check
    hard_end = start + time_limit - max(2.5, 0.04 * time_limit)   # phần cuối cho ghi file và tự kiểm tra
    added = 0
    if time.time() < hard_end - 1.0:
        sol_c, _ = compact(problem, sol, deadline=hard_end - 0.4 * (hard_end - time.time()))
        if check(problem, sol_c)["valid"]:
            sol = sol_c
    if time.time() < hard_end - 0.5:
        types = prepare(raw, best["r"], best["n_uniform"])
        sol_a, added = try_add_sets(problem, sol, types, best["r"], hard_end)
        if added and check(problem, sol_a)["valid"]:
            sol = sol_a
        else:
            added = 0
    A_set = problem["A_set"]
    info = {"method": f"blf r={best['r']} ang+{best['n_uniform']} c{best['crit']}" + ("+compact" ) + (f"+add{added}" if added else ""),
            "n": best["n"] + added,
            "n_upper": int(raw["L"] * raw["W"] // A_set),
            "trials": sum(x["trials"] for x in results), "workers": workers,
            "per_worker_n": [x["n"] for x in results]}
    return sol, info
