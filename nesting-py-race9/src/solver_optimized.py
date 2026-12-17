"""
solver_optimized.py — Engine tối ưu (bản p4). Bản trước được lưu ở src/legacy_p23/.

Các thành phần (bật/tắt qua tham số solve() để đo riêng từng cái):
  * Lưới bảo thủ r (raster_blf.py), BLF đa góc, numba.
  * crit 3 + top-K: mỗi lựa chọn góc cho tối đa K ứng viên (điểm đáy các khoảng trống trong cửa sổ `win` cột
    tính từ điểm BL); điểm = x - lam * (tỉ lệ ô viền tiếp xúc với mảnh khác / mép vải) -> lấp hốc lõm.
  * Siêu mảnh ghép cặp (pairing.py): mỗi loại mảnh có thêm 4 lựa chọn "cặp" (cặp tốt nhất xoay 0/90/180/270).
  * Tile Mode: khối k = 1, 2, 3 bộ, chọn k có mật độ k*A_set/(span*W) cao nhất, nhân bản dọc chiều dài, BLF lấp dư.
  * Pha 2 hill-climbing: giữ (order, allowed) tốt nhất cho mục tiêu T = kỷ lục + 1, chấm bằng
    (n, diện tích đã đặt, -max_x); mỗi bước chỉ đột biến nhỏ.
  * Hậu xử lý chính xác (compaction.py): nén đa hướng + xoay vi mô, rồi thêm bộ bằng kiểm tra vector.
Interface: solve(problem, time_limit, workers, ...) -> (solution, info).
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely import Polygon, MultiPolygon

from .geometry import rot_matrix, polygon_area
from .geometry import min_area_rect_angle
from .raster_blf import Grid, EDGE, make_mask, make_mask_geom
from .pairing import best_pair, rotate_pair, pair_polys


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


def prepare_single(raw, r, n_uniform):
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


def compute_pairs(raw, min_gain=0.02):
    """Chạy 1 lần ở tiến trình chính. {chỉ số loại: (comps, fill)} cho loại mà cặp lấp hộp bao tốt hơn mảnh đơn."""
    from .geometry import min_area_rect_angle
    out = {}
    for t, p in enumerate(raw["pieces"]):
        if "radius" in p:
            continue
        V = np.asarray(p["vertices"], np.float64)
        a = min_area_rect_angle(V)
        Q = V @ rot_matrix(a).T
        single = polygon_area(V) / float(np.prod(Q.max(0) - Q.min(0)))
        b = best_pair(V)
        if b is not None and b[0] > single + min_gain:
            out[t] = (b[1], b[0])
    return out


def prepare(raw, r, n_uniform, pairs=None):
    base = prepare_single(raw, r, n_uniform)
    types = []
    for t, ty in enumerate(base):
        opts = []
        if ty["circle"] is not None:
            opts.append({"mask": ty["masks"][0], "cnt": 1, "comps": None})
        else:
            for a, th in enumerate(ty["angles"]):
                sh = ty["shift"][a]
                opts.append({"mask": ty["masks"][a], "cnt": 1, "comps": [(th, sh[0], sh[1])]})
            if pairs and t in pairs:
                V = ty["verts"]
                for phi in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
                    comps, w, h = rotate_pair(V, pairs[t][0], phi)
                    geom = MultiPolygon([Polygon(q) for q in pair_polys(V, comps)])
                    opts.append({"mask": make_mask_geom(geom, w, h, r), "cnt": 2, "comps": comps})
        types.append({"id": ty["id"], "qty": ty["qty"], "area": ty["area"], "circle": ty["circle"],
                      "verts": ty.get("verts"), "opts": opts})
    return types


# ------------------------- lõi đặt từng mảnh -------------------------
class Packer:
    def __init__(self, raw, types, r, P, crit, lam, pair_mode, topk=1, win=20):
        self.g = Grid(raw["L"], raw["W"], r, P)
        self.types, self.r, self.P = types, r, P
        self.crit, self.lam, self.pair_mode = crit, lam, pair_mode
        self.topk, self.win = topk, max(1, int(round(win / r)))     # win tính bằng mm
        self.out = []

    def choose(self, t, allowed, can_pair):
        g, r = self.g, self.r
        best = None
        for a in allowed:
            o = self.types[t]["opts"][a]
            if o["cnt"] == 2 and (not can_pair or self.pair_mode == 0):
                continue
            mk = o["mask"]
            if self.crit == 3:
                cands = g.find_cands((t, a), mk, self.topk, self.win)
                if not cands:
                    continue
                ne = len(mk["ext_x"])
                sc, pos = min(((i * r - self.lam * c / ne, j), (i, j)) for i, j, c in cands)
            else:
                pos = g.find((t, a), mk)
                if pos is None:
                    continue
                sc = (pos[0], pos[1])
            if self.pair_mode == 2:
                sc = (0 if o["cnt"] == 2 else 1,) + sc
            if best is None or sc < best[0]:
                best = (sc, a, pos)
        return best

    def place(self, t, a, i, j):
        self.g.place(self.types[t]["opts"][a]["mask"], i, j)
        self.out.append((t, a, i, j))
        return self.types[t]["opts"][a]["cnt"]


def run_trial(raw, types, r, order, allowed, target, best_n, P, crit=1, lam=0.0, pair_mode=0, abort=True, topk=1):
    """Trả về (n, placements, diện tích đã đặt). placements=None nếu bị dừng sớm."""
    pk = Packer(raw, types, r, P, crit, lam, pair_mode, topk)
    nt = len(types)
    placed = [0] * nt
    avail = [0] * nt
    for t in order:
        avail[t] += 1
    skip = [0] * nt
    dead = [False] * nt
    area = 0.0
    for t in order:
        if skip[t]:
            skip[t] -= 1
            continue
        avail[t] -= 1
        if dead[t]:
            continue
        best = pk.choose(t, allowed[t], avail[t] >= 1)
        if best is None:
            dead[t] = True
            if abort:
                n_possible = min(placed[k] // types[k]["qty"] if dead[k]
                                 else (placed[k] + avail[k]) // types[k]["qty"] for k in range(nt))
                if n_possible <= best_n:
                    return n_possible, None, area
            continue
        _, a, (i, j) = best
        c = pk.place(t, a, i, j)
        if c == 2:
            skip[t] += 1
            avail[t] -= 1
        placed[t] += c
        area += c * types[t]["area"]
    n = min(placed[k] // types[k]["qty"] for k in range(nt))
    return n, pk.out, area


def run_tile_trial(raw, types, r, rng, allowed, target, P, A_set, crit=1, lam=0.0, pair_mode=0, noise=0.1, topk=1):
    """Tile Mode: dựng khối k = 1, 2, 3 bộ, chọn khối có mật độ cao nhất, nhân bản, rồi lấp phần dư."""
    W = raw["W"]
    best_tile = None
    for k in (1, 2, 3):
        order = _make_order(types, k, rng, noise, False)
        n, pl, _ = run_trial(raw, types, r, order, allowed, k, -1, P, crit, lam, pair_mode, abort=False, topk=topk)
        if pl is None or n < k:
            continue
        # span theo cột ô bận thật của khối
        pk = Packer(raw, types, r, P, crit, lam, pair_mode)
        for (t, a, i, j) in pl:
            pk.place(t, a, i, j)
        cols = np.where(pk.g.occ.any(axis=1))[0]
        span = int(cols.max() - cols.min() + 1)
        density = k * A_set / (span * r * W)
        if best_tile is None or density > best_tile[0]:
            best_tile = (density, k, pl, span)
    if best_tile is None:
        return 0, None, 0.0, 0.0
    density, k, tile, span = best_tile
    pk = Packer(raw, types, r, P, crit, lam, pair_mode, topk)
    placed = [0] * len(types)
    c = 0
    while True:
        cand = [(t, a, i + c * span, j) for (t, a, i, j) in tile]
        if any(pk.g.limits(types[t]["opts"][a]["mask"])[0] < i for (t, a, i, j) in cand):
            break
        for (t, a, i, j) in cand:
            placed[t] += pk.place(t, a, i, j)
        c += 1
    pk.g.cache.clear()
    extra = max(0, target - c * k)
    if extra:
        # lấp phần dư: đếm theo số mảnh còn thiếu để đủ target bộ (cặp đặt 2 mảnh một lúc)
        need = [types[t]["qty"] * target - placed[t] for t in range(len(types))]
        order = _make_order(types, extra, rng, noise, False)
        for t in order:
            if need[t] <= 0:
                continue
            best = pk.choose(t, allowed[t], need[t] >= 2)
            if best is None:
                continue
            _, a, (i, j) = best
            cc = pk.place(t, a, i, j)
            placed[t] += cc; need[t] -= cc
    n = min(placed[q] // types[q]["qty"] for q in range(len(types)))
    return n, pk.out, sum(placed[q] * types[q]["area"] for q in range(len(types))), density


def _base_order(types, target):
    items = [t for t in range(len(types)) for _ in range(types[t]["qty"] * target)]
    return sorted(items, key=lambda t: -types[t]["area"])


def _make_order(types, target, rng, noise, by_set):
    if by_set:
        one = sorted([t for t in range(len(types)) for _ in range(types[t]["qty"])],
                     key=lambda t: -types[t]["area"] * (1 + noise * rng.standard_normal()))
        return one * target
    key = {t: types[t]["area"] * (1 + noise * rng.standard_normal()) for t in range(len(types))}
    return sorted(_base_order(types, target), key=lambda t: -key[t])


def _extend_order(order, types, add_sets):
    """Thêm add_sets bộ vào thứ tự hiện có: chèn mỗi mảnh mới ngay sau lần xuất hiện cuối của loại đó."""
    order = list(order)
    for _ in range(add_sets):
        for t in range(len(types)):
            for _q in range(types[t]["qty"]):
                last = max(i for i, x in enumerate(order) if x == t)
                order.insert(last + 1, t)
    return order


def _mutate(order, allowed, full, rng, nt):
    order = list(order)
    allowed = [list(x) for x in allowed]
    kind = rng.random()
    n = len(order)
    if kind < 0.4:                                # đổi chỗ 2 mảnh khác loại
        for _ in range(int(rng.integers(1, 3))):
            i, j = rng.integers(0, n, 2)
            order[i], order[j] = order[j], order[i]
    elif kind < 0.7:                              # dời 1 đoạn ngắn lên trước
        i = int(rng.integers(1, n))
        j = int(rng.integers(max(0, i - 40), i))
        x = order.pop(i); order.insert(j, x)
    else:                                         # đổi tập góc của 1-2 loại
        for _ in range(int(rng.integers(1, 3))):
            t = int(rng.integers(0, nt))
            if len(full[t]) > 1:
                k = int(rng.integers(1, len(full[t]) + 1))
                allowed[t] = sorted(rng.choice(full[t], size=k, replace=False).tolist())
    return order, allowed


# ------------------------- tiến trình con -------------------------
def worker(raw, seed, time_limit, start_time, cfg, pairs):
    rng = np.random.default_rng(seed)
    t_end = start_time + time_limit
    r = cfg["r"]
    crit, lam, pair_mode = cfg["crit"], cfg["lam"], cfg["pair_mode"]
    topk = cfg.get("topk", 1)
    types = prepare(raw, r, cfg["n_uniform"], pairs if pair_mode else None)
    nt = len(types)
    P = max(o["mask"]["m"] for ty in types for o in ty["opts"]) + 2
    A_set = sum(ty["area"] * ty["qty"] for ty in types)
    n_upper = int(raw["L"] * raw["W"] // A_set)
    full = [list(range(len(ty["opts"]))) for ty in types]
    best_n, best_pl = 0, []
    trials = 0
    last = 0.0
    if cfg["mode"] == "tile":
        while time.time() + 1.2 * last < t_end:
            trials += 1
            t0 = time.time()
            T = max(best_n + 1, int(0.7 * n_upper)) if best_n == 0 else best_n + 1
            n, pl, _, _ = run_tile_trial(raw, types, r, rng, full, T, P, A_set, crit, lam, pair_mode, topk=topk,
                                         noise=float(rng.uniform(0, 0.2)) if trials > 1 else 0.0)
            last = max(last * 0.7, time.time() - t0)
            if pl is not None and n > best_n:
                best_n, best_pl = n, pl
        return _result(types, r, best_n, best_pl, trials, cfg)
    # Pha 1: tìm nhị phân
    lo, hi = 0, n_upper + 1
    T = max(1, int(0.72 * n_upper))
    best_order = None
    while time.time() + 1.2 * last < t_end and hi - lo > 1:
        trials += 1
        t0 = time.time()
        order = _make_order(types, T, rng, 0.0, False)
        n, pl, _ = run_trial(raw, types, r, order, full, T, lo, P, crit, lam, pair_mode, topk=topk)
        last = max(last, time.time() - t0)
        if pl is not None and n > best_n:
            best_n, best_pl = n, pl
        lo = max(lo, best_n)
        if n >= T:
            lo = max(lo, T)
        else:
            hi = min(hi, T)
        T = (lo + hi) // 2 if hi - lo > 1 else lo
    # Pha 2
    cur = None          # (score, order, allowed) cho mục tiêu best_n + 1
    while time.time() + 1.2 * last < t_end and best_n < n_upper:
        trials += 1
        t0 = time.time()
        T = best_n + 1
        if cfg["hill"] and cur is not None and rng.random() > 0.1:
            order, allowed = _mutate(cur[1], cur[2], full, rng, nt)
        else:
            allowed = full
            if rng.random() < 0.5:
                allowed = [list(x) for x in full]
                for t in range(nt):
                    if len(full[t]) > 1 and rng.random() < 0.3:
                        k = int(rng.integers(1, len(full[t]) + 1))
                        allowed[t] = sorted(rng.choice(full[t], size=k, replace=False).tolist())
            order = _make_order(types, T, rng, float(rng.uniform(0.0, 0.25)), rng.random() < 0.15)
        n, pl, area = run_trial(raw, types, r, order, allowed, T, best_n - 1 if cfg["hill"] else best_n,
                                P, crit, lam, pair_mode, topk=topk)
        last = max(last * 0.5, time.time() - t0)
        if pl is None:
            continue
        if n > best_n:
            best_n, best_pl = n, pl
            if cfg["hill"]:
                cur = (None, _extend_order(order, types, 1), allowed)   # mục tiêu mới: chưa chấm
            continue
        if cfg["hill"]:
            mx = max(i * r + types[t]["opts"][a]["mask"]["w"] for (t, a, i, j) in pl) if pl else 0.0
            sc = (n, round(area, 3), -mx)
            if cur is None or cur[0] is None or sc >= cur[0]:
                cur = (sc, order, allowed)
    return _result(types, r, best_n, best_pl, trials, cfg)


def _result(types, r, n, pl, trials, cfg):
    """Đổi vị trí lưới -> danh sách (loại, góc, dời x, dời y) hoặc (loại, None, tâm x, tâm y)."""
    comps = []
    for (t, a, i, j) in pl:
        ox, oy = i * r + EDGE, j * r + EDGE
        ty = types[t]
        if ty["circle"] is not None:
            comps.append((t, None, ox + ty["circle"], oy + ty["circle"]))
        else:
            for th, sx, sy in ty["opts"][a]["comps"]:
                comps.append((t, th, ox + sx, oy + sy))
    maxx = max((i * r + types[t]["opts"][a]["mask"]["w"] for (t, a, i, j) in pl), default=0.0)
    return {"n": n, "comps": comps, "trials": trials, "cfg": cfg, "maxx": maxx}


def build_solution(raw, res):
    n = res["n"]
    pieces = raw["pieces"]
    per_type = {}
    for c in res["comps"]:
        per_type.setdefault(c[0], []).append(c)
    placements = []
    for t, p in enumerate(pieces):
        q = int(p["quantity"])
        for k, (_, th, x, y) in enumerate(per_type.get(t, [])[: n * q]):
            sid = k // q + 1
            if th is None:
                placements.append({"set_id": sid, "piece_id": p["id"], "center": [x, y]})
            else:
                V = np.asarray(p["vertices"], np.float64)
                Q = V @ rot_matrix(th).T + np.array([x, y])
                placements.append({"set_id": sid, "piece_id": p["id"], "vertices": Q.tolist()})
    return {"placements": placements}


DEFAULT = dict(r=1.0, crit=3, lam=30.0, topk=1, pair_mode=2, hill=False, tile_frac=0.0, n_uniform=8,
               add_r=1.0, compact_dirs=4, micro_rot=True)


def solve(problem, time_limit=20.0, workers=None, **kw):
    opt = dict(DEFAULT, **kw)
    raw = problem["raw"]
    workers = workers or os.cpu_count()
    start = time.time()
    pairs = compute_pairs(raw) if opt["pair_mode"] else {}
    reserve = max(3.0, 0.15 * time_limit)
    budget = max(1.0, time_limit - reserve - (time.time() - start))
    n_tile = int(round(opt["tile_frac"] * workers))
    configs = []
    for w in range(workers):
        cfg = {"r": opt["r"], "crit": opt["crit"], "lam": opt["lam"], "topk": opt["topk"], "pair_mode": opt["pair_mode"],
               "hill": opt["hill"], "n_uniform": opt["n_uniform"] if w % 2 == 0 else 0,
               "mode": "tile" if w >= workers - n_tile else "full"}
        if opt.get("mix"):                     # cấu hình hỗn hợp cho bản chạy thật
            cfg.update(opt["mix"][w % len(opt["mix"])])
        configs.append((raw, 1000 + w, budget, start, cfg, pairs))
    if workers == 1:
        results = [worker(*configs[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(worker, *zip(*configs)))
    # cùng n: chọn lời giải ngắn nhất (max_x nhỏ) -> còn nhiều chỗ cho bước thêm bộ
    best = max(results, key=lambda x: (x["n"], -x["maxx"]))
    sol = build_solution(raw, best)
    from .compaction import compact, try_add_sets
    from .checker import check
    hard_end = start + time_limit - max(2.5, 0.04 * time_limit)
    added = 0
    if time.time() < hard_end - 1.0:
        from .compaction import DIRS
        sol_c, _ = compact(problem, sol, deadline=hard_end - 0.4 * (hard_end - time.time()),
                           dirs=DIRS[:opt["compact_dirs"]], micro_rot=opt["micro_rot"])
        if check(problem, sol_c)["valid"]:
            sol = sol_c
    if time.time() < hard_end - 0.5:
        types = prepare_single(raw, 1.0, opt["n_uniform"])
        sol_a, added = try_add_sets(problem, sol, types, r=opt["add_r"], deadline=hard_end)
        if added and check(problem, sol_a)["valid"]:
            sol = sol_a
        else:
            added = 0
    c = best["cfg"]
    info = {"method": f"v4 r={c['r']} c{c['crit']} pair{c['pair_mode']} {c['mode']}" + (" hill" if c["hill"] else "")
                      + "+compact" + (f"+add{added}" if added else ""),
            "n": best["n"] + added,
            "n_upper": int(raw["L"] * raw["W"] // problem["A_set"]),
            "trials": sum(x["trials"] for x in results), "workers": workers,
            "per_worker_n": [x["n"] for x in results]}
    return sol, info
