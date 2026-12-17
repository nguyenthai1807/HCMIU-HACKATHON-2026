"""
solver_v5.py — LỚP 3: Engine tối ưu (không phụ thuộc hình cụ thể, không hardcode L/W/khe/góc).

Chỉ đọc đề qua ProblemSpec (problem.py) và chỉ làm hình học qua geometry_kernel.py.

Luồng solve(spec, time_limit, workers):
  0. Song song: tìm cụm siêu mảnh cho từng loại (cặp đối đầu / spoon-stacking 2-4 mảnh), chỉ nhận cụm làm mật độ
     hộp bao tăng >= 8% và cạnh dài <= 0.6 W.
  1. Tìm kiếm (search_frac thời gian): nhiều worker BLF lưới, cấu hình xen kẽ (có/không cụm, crit 1/3, lưới r).
     Mảnh nhỏ (< 3% diện tích bộ) luôn ở cuối thứ tự đặt. Kỷ lục n dùng chung giữa các worker (mp.Value) để
     dừng sớm lượt thử chắc chắn thua; đạt n_upper thì mọi worker dừng (early exit).
     Song song ở tiến trình chính: Tiling lồng khớp k = 1, 2 bộ (nén khối, trượt vector khối kế tiếp).
  2. Tinh chỉnh (phần thời gian còn lại) trên top 3 lời giải: nén đa hướng + xoay vi mô, Ruin & Recreate
     (nhấc 10-18 mảnh ở cửa sổ thưa nhất, dồn trái, xếp lại bằng Vector BLF nhiều góc hơn), rồi thêm bộ.
     Mọi bước chỉ được giữ nếu checker (chế độ safe) chấp nhận.
"""
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np

from .problem import ProblemSpec, EDGE_MARGIN
from . import geometry_kernel as gk
from .geometry import rot_matrix, min_area_rect_angle

EDGE = EDGE_MARGIN

# ----------------------------------------------------------------------------------------------
# Chia sẻ kỷ lục giữa các tiến trình
_BEST = None
_STOP = None


_NEAR = None


def _init_shared(best, stop, near=None):
    global _BEST, _STOP, _NEAR
    _BEST, _STOP, _NEAR = best, stop, near


def _publish_near(frac):
    """Tỉ lệ diện tích bộ đích (best+1) xếp được ở lượt thử tốt nhất gần đây: tín hiệu 'còn hy vọng'."""
    if _NEAR is None:
        return
    with _NEAR.get_lock():
        if frac > _NEAR.value:
            _NEAR.value = frac


def _shared_best():
    return _BEST.value if _BEST is not None else 0


def _publish(n, n_upper):
    if _BEST is None:
        return
    with _BEST.get_lock():
        if n > _BEST.value:
            _BEST.value = n
    if n >= n_upper and _STOP is not None:
        _STOP.set()


def _stopped():
    return _STOP is not None and _STOP.is_set()


# ----------------------------------------------------------------------------------------------
# Tiền xử lý
def choose_grid(spec, mode, slot=0, small_uniform=24):
    """mode: số (bước lưới cố định) hoặc 'auto' (lưới thích ứng theo quy mô bài toán).
    slot: chỉ số worker (với n_upper <= 15: worker chẵn r = 0.4, lẻ r = 0.5)."""
    if mode != "auto":
        return float(mode), 8
    n_up = spec.n_upper
    pieces_total = n_up * sum(p["qty"] for p in spec.pieces)
    if n_up <= 15:
        return (0.4 if slot % 2 == 0 else 0.5), small_uniform   # mảnh lớn, ít mảnh: lưới mịn + nhiều góc
    if pieces_total > 500:
        return 0.65, 8
    return 0.5, 8


def _candidate_angles(V, n_uniform):
    a = min_area_rect_angle(V)
    angs = [0.0, math.pi / 2, math.pi, 1.5 * math.pi] + [(a + k * math.pi / 2) % (2 * math.pi) for k in range(4)]
    if n_uniform:
        angs += [2 * math.pi * k / n_uniform for k in range(n_uniform)]
    out = []
    for t in angs:
        if all(abs(((t - u + math.pi) % (2 * math.pi)) - math.pi) > 1e-9 for u in out):
            out.append(t)
    return out


def prepare_single(spec, r, n_uniform):
    """Mỗi loại mảnh x mỗi góc ứng viên -> mặt nạ bảo thủ. Góc lấy từ spec.allowed_angles() nếu đề giới hạn."""
    types = []
    for p in spec.pieces:
        q = p["qty"]
        if p["kind"] == "circle":
            R = p["radius"]
            types.append({"id": p["id"], "qty": q, "area": p["area"], "circle": R, "angles": [0.0],
                          "shift": [np.zeros(2)], "masks": [gk.make_circle_mask(R, r)], "verts": None,
                          "free_rotation": True})
            continue
        V = p["verts"]
        allowed = spec.allowed_angles(p["id"])
        angs = list(allowed) if allowed is not None else _candidate_angles(V, n_uniform)
        masks, shifts = [], []
        for t in angs:
            Q = V @ rot_matrix(t).T
            sh = -Q.min(axis=0)
            masks.append(gk.make_piece_mask(Q + sh, r)); shifts.append(sh)
        types.append({"id": p["id"], "qty": q, "area": p["area"], "circle": None, "angles": angs, "shift": shifts,
                      "masks": masks, "verts": V, "free_rotation": allowed is None})
    return types


def _cluster_job(args):
    V, W, raw = args
    gk.configure(ProblemSpec(raw))      # tiến trình con (spawn trên Windows) không thừa hưởng khe đã cấu hình
    try:
        return gk.best_cluster(V, W)
    except Exception:
        return None


def compute_clusters(spec, pool=None):
    """{chỉ số loại: (comps, w, h, cnt, fill)} — chỉ cho loại xoay tự do (đề không giới hạn góc)."""
    jobs, idx = [], []
    for t, p in enumerate(spec.pieces):
        if p["kind"] == "poly" and spec.allowed_angles(p["id"]) is None:
            jobs.append((p["verts"], spec.W, spec.raw)); idx.append(t)
    res = list(pool.map(_cluster_job, jobs)) if pool is not None else [_cluster_job(j) for j in jobs]
    out = {}
    for t, b in zip(idx, res):
        if b is not None:
            fill, comps, w, h, cnt = b
            out[t] = (comps, w, h, cnt, fill)
    return out


def prepare(spec, r, n_uniform, clusters=None):
    base = prepare_single(spec, r, n_uniform)
    types = []
    for t, ty in enumerate(base):
        opts = []
        if ty["circle"] is not None:
            opts.append({"mask": ty["masks"][0], "cnt": 1, "comps": None})
        else:
            for a, th in enumerate(ty["angles"]):
                sh = ty["shift"][a]
                opts.append({"mask": ty["masks"][a], "cnt": 1, "comps": [(th, sh[0], sh[1])]})
            if clusters and t in clusters:
                comps0, _, _, cnt, _ = clusters[t]
                V = ty["verts"]
                for phi in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
                    comps, w, h = gk.rotate_group(V, comps0, phi)
                    opts.append({"mask": gk.make_group_mask(gk.pair_polys(V, comps), w, h, r), "cnt": cnt,
                                 "comps": comps})
        types.append({"id": ty["id"], "qty": ty["qty"], "area": ty["area"], "circle": ty["circle"],
                      "verts": ty["verts"], "opts": opts})
    return types


# ----------------------------------------------------------------------------------------------
# Lõi đặt mảnh trên lưới
class Packer:
    def __init__(self, spec, types, r, P, crit, lam, cl_mode, topk=1, win=20.0):
        self.g = gk.RasterGrid(spec, r, P)
        self.types, self.r, self.P = types, r, P
        self.crit, self.lam, self.cl_mode = crit, lam, cl_mode
        self.topk, self.win = topk, max(1, int(round(win / r)))
        self.out = []

    def choose(self, t, allowed, avail_more):
        g, r = self.g, self.r
        best = None
        for a in allowed:
            o = self.types[t]["opts"][a]
            if o["cnt"] > 1 and (self.cl_mode == 0 or avail_more < o["cnt"] - 1):
                continue
            mk = o["mask"]
            if self.crit == 3:
                cands = g.find_cands((t, a), mk, max(1, self.topk), self.win)
                if not cands:
                    continue
                ne = len(mk["ext_x"])
                sc, pos = min(((i * r - self.lam * c / ne, j), (i, j)) for i, j, c in cands)
            else:
                pos = g.find((t, a), mk)
                if pos is None:
                    continue
                sc = (pos[0], pos[1])
            if self.cl_mode == 2:
                sc = (0 if o["cnt"] > 1 else 1,) + sc
            if best is None or sc < best[0]:
                best = (sc, a, pos)
        return best

    def place(self, t, a, i, j):
        self.g.place(self.types[t]["opts"][a]["mask"], i, j)
        self.out.append((t, a, i, j))
        return self.types[t]["opts"][a]["cnt"]


def run_trial(spec, types, r, order, allowed, target, best_n, P, cfg, abort=True, deadline=None):
    pk = Packer(spec, types, r, P, cfg["crit"], cfg["lam"], cfg["cl_mode"], cfg.get("topk", 1))
    nt = len(types)
    placed, avail, skip = [0] * nt, [0] * nt, [0] * nt
    for t in order:
        avail[t] += 1
    dead = [False] * nt
    area = 0.0
    for step, t in enumerate(order):
        if deadline is not None and step % 32 == 0 and time.time() > deadline:
            return 0, None, area                      # hết giờ giữa lượt: bỏ lượt (không vượt time limit)
        if skip[t]:
            skip[t] -= 1
            continue
        avail[t] -= 1
        if dead[t]:
            continue
        best = pk.choose(t, allowed[t], avail[t])
        if best is None:
            dead[t] = True
            if abort:
                bn = max(best_n, _shared_best())
                n_possible = min(placed[k] // types[k]["qty"] if dead[k]
                                 else (placed[k] + avail[k]) // types[k]["qty"] for k in range(nt))
                if n_possible <= bn:
                    return n_possible, None, area
            continue
        _, a, (i, j) = best
        c = pk.place(t, a, i, j)
        if c > 1:
            skip[t] += c - 1
            avail[t] -= c - 1
        placed[t] += c
        area += c * types[t]["area"]
    n = min(placed[k] // types[k]["qty"] for k in range(nt))
    return n, pk.out, area


def _make_order(types, target, rng, noise, by_set, small_cut, item_noise=False):
    """Thứ tự đặt: diện tích giảm dần (có nhiễu); mảnh nhỏ (< small_cut) luôn đứng cuối.
    item_noise: nhiễu riêng cho TỪNG phần tử (các bản sao cùng loại không còn đứng liền nhau)."""
    items = [t for t in range(len(types)) for _ in range(types[t]["qty"] * target)]
    if item_noise and not by_set and noise > 0:
        small0 = {t for t in range(len(types)) if types[t]["area"] < small_cut}
        keyed = [((t in small0), -types[t]["area"] * (1 + noise * rng.standard_normal()), k, t)
                 for k, t in enumerate(items)]
        return [x[3] for x in sorted(keyed)]
    key = {t: types[t]["area"] * (1 + noise * rng.standard_normal()) for t in range(len(types))}
    small = {t for t in range(len(types)) if types[t]["area"] < small_cut}
    if by_set:
        one = sorted([t for t in range(len(types)) for _ in range(types[t]["qty"])
                      if t not in small], key=lambda t: -key[t])
        tail = sorted([t for t in items if t in small], key=lambda t: -key[t])
        return one * target + tail
    return sorted(items, key=lambda t: (t in small, -key[t]))


def _mutate(order, allowed, full, rng, nt):
    order = list(order); allowed = [list(x) for x in allowed]
    kind = rng.random(); n = len(order)
    if kind < 0.4:
        for _ in range(int(rng.integers(1, 3))):
            i, j = rng.integers(0, n, 2)
            order[i], order[j] = order[j], order[i]
    elif kind < 0.7:
        i = int(rng.integers(1, n)); j = int(rng.integers(max(0, i - 40), i))
        x = order.pop(i); order.insert(j, x)
    else:
        for _ in range(int(rng.integers(1, 3))):
            t = int(rng.integers(0, nt))
            if len(full[t]) > 1:
                k = int(rng.integers(1, len(full[t]) + 1))
                allowed[t] = sorted(rng.choice(full[t], size=k, replace=False).tolist())
    return order, allowed


def _to_comps(types, r, pl):
    comps = []
    for (t, a, i, j) in pl:
        ox, oy = i * r + EDGE, j * r + EDGE
        ty = types[t]
        if ty["circle"] is not None:
            comps.append((t, None, ox + ty["circle"], oy + ty["circle"]))
        else:
            for th, sx, sy in ty["opts"][a]["comps"]:
                comps.append((t, th, ox + sx, oy + sy))
    return comps


def worker(raw, seed, t_end, cfg, clusters):
    spec = ProblemSpec(raw)
    gk.configure(spec)
    rng = np.random.default_rng(seed)
    r, n_uniform = choose_grid(spec, cfg["r"], cfg.get("slot", 0), cfg.get("small_uniform", 24))
    if cfg.get("n_uniform") is not None and cfg["r"] != "auto":
        n_uniform = cfg["n_uniform"]
    types = prepare(spec, r, n_uniform, clusters if cfg["cl_mode"] else None)
    nt = len(types)
    P = max(o["mask"]["m"] for ty in types for o in ty["opts"]) + 2
    A_set = spec.A_set
    n_upper = spec.n_upper
    small_cut = cfg.get("small_frac", 0.03) * A_set
    full = [list(range(len(ty["opts"]))) for ty in types]
    best_n, best_pl, trials, last = 0, [], 0, 0.0

    def record(n, pl):
        nonlocal best_n, best_pl
        if pl is not None and n > best_n:
            best_n, best_pl = n, pl
            _publish(n, n_upper)

    lo, hi = 0, n_upper + 1
    T = max(1, int(0.72 * n_upper))
    while time.time() + 1.2 * last < t_end and hi - lo > 1 and not _stopped():
        trials += 1
        t0 = time.time()
        order = _make_order(types, T, rng, 0.0, bool(cfg.get("by_set")), small_cut)
        n, pl, _ = run_trial(spec, types, r, order, full, T, lo, P, cfg, deadline=t_end)
        last = max(last, time.time() - t0)
        record(n, pl)
        lo = max(lo, best_n)
        if n >= T:
            lo = max(lo, T)
        else:
            hi = min(hi, T)
        T = (lo + hi) // 2 if hi - lo > 1 else lo
    cur = None
    while time.time() + 1.2 * last < t_end and best_n < n_upper and not _stopped():
        trials += 1
        t0 = time.time()
        T = best_n + 1
        if cfg.get("hill") and cur is not None and rng.random() > 0.1:
            order, allowed = _mutate(cur[1], cur[2], full, rng, nt)
        else:
            allowed = full
            if rng.random() < 0.5:
                allowed = [list(x) for x in full]
                for t in range(nt):
                    if len(full[t]) > 1 and rng.random() < 0.3:
                        k = int(rng.integers(1, len(full[t]) + 1))
                        allowed[t] = sorted(rng.choice(full[t], size=k, replace=False).tolist())
            p_set = cfg.get("p_set", 0.6 if cfg.get("by_set") else 0.15)
            order = _make_order(types, T, rng, float(rng.uniform(0.0, 0.25)), rng.random() < p_set, small_cut,
                                cfg.get("item_noise", False))
        n, pl, area = run_trial(spec, types, r, order, allowed, T, best_n - 1 if cfg.get("hill") else best_n,
                                P, cfg, deadline=t_end)
        last = max(last * 0.5, time.time() - t0)
        if T == max(best_n, _shared_best()) + 1:
            _publish_near(area / (T * spec.A_set))
        if pl is None:
            continue
        if n > best_n:
            record(n, pl)
            cur = None
            continue
        if cfg.get("hill"):
            mx = max(i * r + types[t]["opts"][a]["mask"]["w"] for (t, a, i, j) in pl) if pl else 0.0
            sc = (n, round(area, 3), -mx)
            if cur is None or sc >= cur[0]:
                cur = (sc, order, allowed)
    maxx = max((i * r + types[t]["opts"][a]["mask"]["w"] for (t, a, i, j) in best_pl), default=0.0)
    return {"n": best_n, "comps": _to_comps(types, r, best_pl), "trials": trials, "cfg": cfg, "maxx": maxx,
            "r": r}


# ----------------------------------------------------------------------------------------------
def build_solution(spec, n, comps):
    per_type = {}
    for c in comps:
        per_type.setdefault(c[0], []).append(c)
    placements = []
    for t, p in enumerate(spec.pieces):
        q = p["qty"]
        for k, (_, th, x, y) in enumerate(per_type.get(t, [])[: n * q]):
            sid = k // q + 1
            if th is None:
                placements.append({"set_id": sid, "piece_id": p["id"], "center": [x, y]})
            else:
                Q = p["verts"] @ rot_matrix(th).T + np.array([x, y])
                placements.append({"set_id": sid, "piece_id": p["id"], "vertices": Q.tolist()})
    return {"placements": placements}


def _maxx(sol):
    m = 0.0
    for pl in sol["placements"]:
        if "center" in pl:
            continue
        m = max(m, max(v[0] for v in pl["vertices"]))
    return m


def _cp_add(spec, sol, single, ptypes, deadline, r=1.0):
    from .compaction import try_add_sets
    return try_add_sets(spec, sol, single, r=r, deadline=deadline, ptypes=ptypes)


def _sumx(sol, ve):
    return float(sum(g.area * g.centroid.x for g in (ve.geom(p) for p in sol["placements"])))


def _nsets(sol):
    return len({pl["set_id"] for pl in sol["placements"]})


# ------------------------------- Tiling lồng khớp -------------------------------
def interlock_tiling(spec, deadline, ks=(1, 2), seed=7, r=1.0, clusters=None):
    """Khối k bộ (BLF) -> nén vector -> tìm bước dời dx nhỏ nhất để khối kế tiếp cách khối trước >= khe
    (trượt vector) -> nhân bản -> Vector BLF lấp phần dư. Trả về lời giải tốt nhất (n, sol) hoặc (0, None)."""
    from .checker import check
    from shapely import MultiPolygon
    from shapely.affinity import translate
    import shapely
    ve = gk.VectorEngine(spec)
    types = prepare(spec, r, 8, clusters)
    P = max(o["mask"]["m"] for ty in types for o in ty["opts"]) + 2
    full = [list(range(len(ty["opts"]))) for ty in types]
    rng = np.random.default_rng(seed)
    best = (0, None)
    single = prepare_single(spec, 1.0, 0)
    for k in ks:
        if time.time() > deadline:
            break
        order = _make_order(types, k, rng, 0.0, False, 0.03 * spec.A_set)
        n, pl, _ = run_trial(spec, types, r, order, full, k, -1, P,
                             {"crit": 1, "lam": 0.0, "cl_mode": 2 if clusters else 0}, abort=False, deadline=deadline)
        if n < k or pl is None:
            continue
        block = build_solution(spec, k, _to_comps(types, r, pl))
        if time.time() > deadline:
            break
        block, _ = ve.compact(block, deadline=min(deadline, time.time() + 3), passes=2)
        geoms = [ve.geom(p) for p in block["placements"]]
        G = MultiPolygon([g if g.geom_type == "Polygon" else g for g in geoms]) if all(
            g.geom_type == "Polygon" for g in geoms) else shapely.union_all(geoms)
        x0, _, x1, _ = G.bounds
        bw = x1 - x0
        # bước dời nhỏ nhất: trượt bản sao từ xa về trái tới khi khoảng cách = khe
        far = bw + ve.gap + 1.0

        def ok(dx):
            return shapely.distance(G, translate(G, dx, 0.0)) >= ve.gap and \
                shapely.distance(G, translate(G, 2 * dx, 0.0)) >= ve.gap
        d, step = far, 2.0
        while d - step > 0 and ok(d - step):
            d -= step
        lo, hi = d - step, d
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if ok(mid):
                hi = mid
            else:
                lo = mid
        dx = hi
        copies = int(math.floor((spec.L - EDGE - x1) / dx)) + 1
        pls = []
        for c in range(copies):
            for p in block["placements"]:
                q = dict(p); q["set_id"] = p["set_id"] + c * k
                if "center" in q:
                    q["center"] = [q["center"][0] + c * dx, q["center"][1]]
                else:
                    q["vertices"] = (np.asarray(p["vertices"]) + [c * dx, 0.0]).tolist()
                pls.append(q)
        sol = {"placements": pls}
        if not check(spec, sol)["valid"]:
            continue
        sol2, added = ve.add_sets(sol, single, deadline=deadline)
        if added and check(spec, sol2)["valid"]:
            sol = sol2
        n_t = _nsets(sol)
        if n_t > best[0]:
            best = (n_t, sol)
    return best


# ------------------------------- Ruin & Recreate -------------------------------
def ruin_recreate(spec, sol, deadline, rng, ptypes, max_iter=1000, k_min=10, k_max=18, r=1.0):
    """LNS: nhấc 10-18 mảnh trong cửa sổ thưa nhất (theo x), dồn trái phần còn lại, xếp lại bằng Vector BLF
    với nhiều góc. Nhận nếu mọi mảnh được đặt lại và max_x giảm. Trả về (sol, số lần cải thiện)."""
    from .checker import check
    from .compaction import VectorBLF, compact
    ve = gk.VectorEngine(spec)
    id2t = {p["id"]: t for t, p in enumerate(spec.pieces)}
    improved = 0
    cur = sol
    cur_mx = _maxx(cur)
    cur_sx = _sumx(cur, ve)
    it = 0
    stats = {"iter": 0, "few": 0, "fail_place": 0, "no_gain": 0, "bad": 0}
    while time.time() < deadline and it < max_iter:
        it += 1
        pls = cur["placements"]
        geoms = [ve.geom(p) for p in pls]
        cx = np.array([g.centroid.x for g in geoms])
        areas = np.array([g.area for g in geoms])
        # mật độ theo cửa sổ: diện tích mảnh có tâm trong [x, x+w) / (w * W)
        w = max(100.0, 3.0 * float(np.median([g.bounds[2] - g.bounds[0] for g in geoms])))
        starts = np.arange(0.0, max(1.0, cur_mx - w * 0.5), w * 0.5)
        dens = np.array([areas[(cx >= s) & (cx < s + w)].sum() / (w * spec.W) for s in starts])
        if rng.random() < 0.5 and len(starts) > 1:
            s0 = float(starts[int(np.argmin(dens))])                 # cửa sổ thưa nhất
        else:
            s0 = max(0.0, cur_mx - w * float(rng.uniform(1.0, 2.5)))  # vùng trước biên phải
        idx = np.where((cx >= s0) & (cx < s0 + w))[0]
        stats["iter"] += 1
        if len(idx) < 2:
            stats["few"] += 1
            continue
        kk = int(rng.integers(k_min, k_max + 1))
        if len(idx) > kk:
            mid = s0 + w / 2
            idx = idx[np.argsort(np.abs(cx[idx] - mid))[:kk]]
        removed = [pls[i] for i in idx]
        keep = [p for i, p in enumerate(pls) if i not in set(idx.tolist())]
        part, _ = compact(spec, {"placements": keep}, passes=1, deadline=min(deadline, time.time() + 2.0),
                          dirs=[(-1.0, 0.0)], micro_rot=False, x_from=s0)
        vb = VectorBLF(spec, part["placements"], ptypes, r=r, deadline=deadline, x_from=s0)
        if not vb.ok:
            break
        ok_all = True
        for p in sorted(removed, key=lambda p: -spec.pieces[id2t[p["piece_id"]]]["area"]):
            if time.time() > deadline or vb.place(id2t[p["piece_id"]], p["set_id"]) is None:
                ok_all = False; break
        if not ok_all:
            stats["fail_place"] += 1
            continue
        cand = {"placements": vb.pls}
        # mục tiêu (max_x, tổng diện tích x hoành độ tâm): không được dài hơn, và phải dồn trái hơn
        mx = _maxx(cand)
        sx = _sumx(cand, ve)
        if mx > cur_mx + 1e-6 or sx >= cur_sx - 1e-3 * spec.A_set:
            stats["no_gain"] += 1
        elif check(spec, cand)["valid"]:
            cur, cur_mx, cur_sx = cand, mx, sx
            improved += 1
        else:
            stats["bad"] += 1
    ruin_recreate.stats = stats
    return cur, improved


# ----------------------------------------------------------------------------------------------
DEFAULT = dict(
    r=1.0,                 # 'auto' = lưới thích ứng theo quy mô bài toán
    crit=3, lam=30.0, topk=1, cl_mode=2, hill=False, n_uniform=8, small_frac=0.03,
    mix=None,              # list cấu hình xoay vòng cho các worker
    tiling=False, lns=True, top=3, search_frac=0.85,   # đo ở 20 s/4 lõi: tiling thắng 0/24 file nên mặc định tắt
    p_set=None, item_noise=False, small_uniform=24, tiling_r=1.0, tiling_clusters=False, post_r=1.0,
    # Dừng sớm (tie-breaker thời gian; đo 9/12 trên 25 file 000–250): bộ cuối thường ra trong <= 12 s.
    # Dừng khi đứng yên `stall` s (sau ít nhất `stall_min` s), TRỪ KHI lượt thử tốt nhất đã xếp được >= near_keep
    # diện tích bộ đích (set_000223: 98% rồi tìm ra bộ thứ 9 ở giây 76; các file không thêm được bộ: <= 96.8%).
    # Mặc định TẮT ở v5 (giữ hành vi cũ khi chạy --solver v5); solver_v6 bật với EARLY_STOP bên dưới.
    stall=None, stall_min=12.0, near_keep=0.96, post_budget=4.0,
)

EARLY_STOP = dict(stall=10.0, stall_min=12.0, near_keep=0.96, post_budget=4.0)

MIX_DEFAULT = [
    {"cl_mode": 2, "crit": 3},
    {"cl_mode": 2, "crit": 1},
    {"cl_mode": 0, "crit": 3},          # luôn có worker xếp mảnh đơn
    {"cl_mode": 2, "crit": 3, "hill": True},
]


def solve(spec, time_limit=110.0, workers=None, **kw):
    """spec: ProblemSpec. Trả về (solution, info)."""
    from .checker import check
    from .compaction import build_ptypes
    if not isinstance(spec, ProblemSpec):
        spec = ProblemSpec(spec["raw"])
    gk.configure(spec)
    opt = dict(DEFAULT, **kw)
    workers = workers or os.cpu_count()
    start = time.time()
    hard_end = start + time_limit - max(2.0, 0.03 * time_limit)     # phần cuối cho ghi file + tự kiểm tra
    search_end = start + opt["search_frac"] * time_limit
    n_upper = spec.n_upper
    ctx = mp.get_context()
    best_v, stop_e, near_v = ctx.Value("i", 0), ctx.Event(), ctx.Value("d", 0.0)
    mix = opt["mix"] if opt["mix"] is not None else MIX_DEFAULT
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_shared, initargs=(best_v, stop_e, near_v))
    if True:
        clusters = compute_clusters(spec, ex) if any(m.get("cl_mode", opt["cl_mode"]) for m in mix) else {}
        futs = []
        for w in range(workers):
            cfg = {k: opt[k] for k in ("r", "crit", "lam", "topk", "cl_mode", "hill", "n_uniform", "small_frac",
                                       "item_noise", "small_uniform")}
            if opt["p_set"] is not None:
                cfg["p_set"] = opt["p_set"]
            cfg.update(mix[w % len(mix)])
            cfg["slot"] = w // 2
            if cfg["r"] == "auto" and w % 2 == 1 and not opt.get("auto_all", False):
                cfg["r"] = opt.get("auto_half_r", 1.0)   # một nửa worker ở lưới cố định (mặc định 1 mm, nhanh)
            if w % 2 == 1 and cfg["r"] != "auto":
                cfg["n_uniform"] = 0
            futs.append(ex.submit(worker, spec.raw, 1000 + w, search_end, cfg, clusters))
        tile_n, tile_sol = (0, None)
        if opt["tiling"]:
            try:
                tile_n, tile_sol = interlock_tiling(spec, search_end, r=opt["tiling_r"],
                                                    clusters=clusters if opt["tiling_clusters"] else None)
            except Exception:
                tile_n, tile_sol = 0, None
        # tiến trình chính rảnh trong lúc worker tìm kiếm: chuẩn bị sẵn mặt nạ cho pha tinh chỉnh
        single = prepare_single(spec, 1.0, 0)
        ptypes = build_ptypes(single, opt["post_r"])
        ptypes_more = build_ptypes(single, opt["post_r"], extra_angles=16) if opt["lns"] else None
        # không chờ worker nào quá hạn (vd. tiền xử lý lưới mịn quá lâu): bỏ kết quả của nó, dừng tiến trình
        # Theo dõi tiến độ chung (best_v) để ghi mốc thời gian + DỪNG SỚM khi không tiến bộ (tie-breaker thời gian)
        timeline, seen, t_last = [], 0, time.time()
        near_log, t_near = [], time.time()
        stall = opt.get("stall")
        stopped_early = False
        while True:
            done, not_done = wait(futs, timeout=0.25)
            now = time.time()
            if best_v.value > seen:
                seen, t_last = best_v.value, now
                timeline.append((round(now - start, 2), seen))
                with near_v.get_lock():
                    near_v.value = 0.0                  # đích mới (best+1): đo lại độ "suýt được"
            if now - t_near >= 5.0:
                near_log.append((round(now - start, 1), round(near_v.value, 4)))
                t_near = now
            if not not_done or now >= search_end + 1.0:
                break
            if (stall is not None and seen > 0 and now - start >= opt.get("stall_min", 0.0)
                    and now - t_last >= stall and near_v.value < opt.get("near_keep", 2.0)
                    and not stop_e.is_set()):
                stop_e.set()                            # worker tự thoát sau thử nghiệm đang chạy
                stopped_early = True
                search_end = min(search_end, now + 3.0)  # chờ tối đa 3 s rồi bỏ worker chậm
        done, not_done = wait(futs, timeout=max(0.0, search_end + 1.0 - time.time()))
        results = [f.result() for f in done]
        if not_done:
            for proc in list(getattr(ex, "_processes", {}).values()):
                proc.terminate()
        ex.shutdown(wait=not not_done, cancel_futures=True)
        if not results:
            results = [{"n": 0, "comps": [], "trials": 0, "cfg": {}, "maxx": 0.0, "r": 1.0}]
    t_search = time.time() - start
    results.sort(key=lambda x: (x["n"], -x["maxx"]), reverse=True)
    cands = []
    for res in results[: opt["top"]]:
        cands.append(("search", res, build_solution(spec, res["n"], res["comps"])))
    if tile_sol is not None and tile_n >= results[0]["n"]:
        cands.insert(0, ("tiling", None, tile_sol))
    # ------------- Tinh chỉnh -------------
    ve = gk.VectorEngine(spec)
    rng = np.random.default_rng(42)
    if stopped_early:   # hậu xử lý gọn: phần lớn ca không thêm được bộ ở đây
        hard_end = min(hard_end, time.time() + opt.get("post_budget", 8.0))
    best_sol, best_n, best_src, lns_gain, added_total = None, -1, "", 0, 0
    for ci, (src, res, sol) in enumerate(cands):
        if time.time() > hard_end - 0.5:
            if best_sol is None:
                best_sol, best_n, best_src = sol, _nsets(sol), src
            break
        remaining = hard_end - time.time()
        share = remaining / (len(cands) - ci)
        c_end = time.time() + share
        if _nsets(sol) >= n_upper:                      # early exit: đã đạt cận trên
            if _nsets(sol) > best_n:
                best_sol, best_n, best_src = sol, _nsets(sol), src
            break
        s1, _ = ve.compact(sol, deadline=time.time() + 0.35 * share)
        if check(spec, s1)["valid"]:
            sol = s1
        if opt["lns"] and time.time() < c_end - 1.0:
            s2, g = ruin_recreate(spec, sol, c_end - 0.3 * share, rng, ptypes_more, r=opt["post_r"])
            if g:
                sol, lns_gain = s2, lns_gain + g
        if time.time() < c_end:
            s3, added = _cp_add(spec, sol, single, ptypes, c_end, r=opt["post_r"])
            if added and check(spec, s3)["valid"]:
                sol, added_total = s3, added_total + added
        n_c = _nsets(sol)
        if n_c > max(best_n, seen):
            timeline.append((round(time.time() - start, 2), n_c))
        if n_c > best_n or (n_c == best_n and _maxx(sol) < _maxx(best_sol)):
            best_sol, best_n, best_src = sol, n_c, src
    info = {"method": f"v5 {best_src} r={results[0]['r']} " + ("+lns" if lns_gain else "") +
                      (f"+add{added_total}" if added_total else ""),
            "n": best_n, "n_upper": n_upper,
            "trials": sum(x["trials"] for x in results), "workers": workers,
            "per_worker_n": [x["n"] for x in results], "tile_n": tile_n, "lns_gain": lns_gain,
            "t_search": round(t_search, 2), "t_total": round(time.time() - start, 2),
            "timeline": timeline, "stopped_early": stopped_early, "near": near_log}
    return best_sol, info
