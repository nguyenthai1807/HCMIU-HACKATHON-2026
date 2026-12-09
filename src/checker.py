import json
import math
import sys
from collections import defaultdict

EPS = 1e-6
GAP = 1.0


def poly_area(pts):
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def point_seg_dist_sq(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * dx
    cy = ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def on_seg(ax, ay, bx, by, px, py):
    return (
        min(ax, bx) - 1e-12 <= px <= max(ax, bx) + 1e-12
        and min(ay, by) - 1e-12 <= py <= max(ay, by) + 1e-12
    )


def segs_intersect(ax, ay, bx, by, cx, cy, dx, dy):
    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    if (o1 > 0 and o2 < 0 or o1 < 0 and o2 > 0) and (
        o3 > 0 and o4 < 0 or o3 < 0 and o4 > 0
    ):
        return True
    if abs(o1) <= 1e-12 and on_seg(ax, ay, bx, by, cx, cy):
        return True
    if abs(o2) <= 1e-12 and on_seg(ax, ay, bx, by, dx, dy):
        return True
    if abs(o3) <= 1e-12 and on_seg(cx, cy, dx, dy, ax, ay):
        return True
    if abs(o4) <= 1e-12 and on_seg(cx, cy, dx, dy, bx, by):
        return True
    return False


def point_in_poly(px, py, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi) + xi
        ):
            inside = not inside
        j = i
    return inside


def poly_poly_dist(p1, p2):
    n1, n2 = len(p1), len(p2)
    # Check intersection
    for i in range(n1):
        ax, ay = p1[i]
        bx, by = p1[(i + 1) % n1]
        for j in range(n2):
            cx, cy = p2[j]
            dx, dy = p2[(j + 1) % n2]
            if segs_intersect(ax, ay, bx, by, cx, cy, dx, dy):
                return 0.0
    # Check containment
    if point_in_poly(p1[0][0], p1[0][1], p2) or point_in_poly(
        p2[0][0], p2[0][1], p1
    ):
        return 0.0
    # Min vertex-edge distance
    best = float("inf")
    for i in range(n1):
        px, py = p1[i]
        for j in range(n2):
            ax, ay = p2[j]
            bx, by = p2[(j + 1) % n2]
            d2 = point_seg_dist_sq(px, py, ax, ay, bx, by)
            if d2 < best:
                best = d2
    for j in range(n2):
        px, py = p2[j]
        for i in range(n1):
            ax, ay = p1[i]
            bx, by = p1[(i + 1) % n1]
            d2 = point_seg_dist_sq(px, py, ax, ay, bx, by)
            if d2 < best:
                best = d2
    return math.sqrt(best)


def circle_poly_dist(cx, cy, r, poly):
    if point_in_poly(cx, cy, poly):
        return 0.0
    best = float("inf")
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        d2 = point_seg_dist_sq(cx, cy, ax, ay, bx, by)
        if d2 < best:
            best = d2
    return max(0.0, math.sqrt(best) - r)


def check_rigid_transform(orig, placed):
    if len(orig) != len(placed):
        return False, "vertex count mismatch"
    n = len(orig)
    # Centroids
    ox = sum(p[0] for p in orig) / n
    oy = sum(p[1] for p in orig) / n
    qx = sum(p[0] for p in placed) / n
    qy = sum(p[1] for p in placed) / n
    # Estimate rotation (proper rotation only, det=+1)
    c_num = 0.0
    s_num = 0.0
    for (px, py), (rx, ry) in zip(orig, placed):
        dx, dy = px - ox, py - oy
        ex, ey = rx - qx, ry - qy
        c_num += dx * ex + dy * ey
        s_num += dx * ey - dy * ex
    norm = math.hypot(c_num, s_num)
    if norm < 1e-12:
        return False, "degenerate transform"
    cos_t = c_num / norm
    sin_t = s_num / norm
    max_err = 0.0
    for (px, py), (rx, ry) in zip(orig, placed):
        dx, dy = px - ox, py - oy
        tx = qx + cos_t * dx - sin_t * dy
        ty = qy + sin_t * dx + cos_t * dy
        err = math.hypot(tx - rx, ty - ry)
        if err > max_err:
            max_err = err
    if max_err > EPS:
        return False, f"rigid transform error {max_err:.2e} > {EPS}"
    return True, ""


def verify(input_path, output_path):
    inp = json.load(open(input_path, "r", encoding="utf-8"))
    out = json.load(open(output_path, "r", encoding="utf-8"))
    L, W = inp["L"], inp["W"]
    piece_map = {p["id"]: p for p in inp["pieces"]}

    a_set = 0.0
    for p in inp["pieces"]:
        if "radius" in p:
            a_set += math.pi * p["radius"] ** 2 * p["quantity"]
        else:
            a_set += poly_area(p["vertices"]) * p["quantity"]

    placements = out.get("placements", [])
    errors = []
    sets_count = defaultdict(lambda: defaultdict(int))
    items = []  # (set_id, piece_id, is_circle, geom, bbox)

    for idx, pl in enumerate(placements):
        sid = pl["set_id"]
        pid = pl["piece_id"]
        if pid not in piece_map:
            errors.append(f"Placement {idx}: unknown piece_id {pid}")
            continue
        spec = piece_map[pid]
        sets_count[sid][pid] += 1
        if "radius" in spec:
            r = spec["radius"]
            cx, cy = pl["center"]
            if (
                cx - r < -EPS
                or cx + r > L + EPS
                or cy - r < -EPS
                or cy + r > W + EPS
            ):
                errors.append(f"Placement {idx} ({pid}): circle out of bounds")
            items.append((sid, pid, True, (cx, cy, r), (cx - r, cy - r, cx + r, cy + r)))
        else:
            verts = pl["vertices"]
            ok, msg = check_rigid_transform(spec["vertices"], verts)
            if not ok:
                errors.append(f"Placement {idx} ({pid}): {msg}")
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            mnx, mxx, mny, mxy = min(xs), max(xs), min(ys), max(ys)
            if mnx < -EPS or mxx > L + EPS or mny < -EPS or mxy > W + EPS:
                errors.append(
                    f"Placement {idx} ({pid}): out of bounds [{mnx:.4f},{mxx:.4f}]x[{mny:.4f},{mxy:.4f}]"
                )
            items.append((sid, pid, False, verts, (mnx, mny, mxx, mxy)))

    # Set completeness
    for sid, counts in sets_count.items():
        for pid, spec in piece_map.items():
            if counts[pid] != spec["quantity"]:
                errors.append(
                    f"Set {sid}: piece {pid} count {counts[pid]} != {spec['quantity']}"
                )

    # Spatial grid for fast pairwise gap check
    cell = 200.0
    grid = defaultdict(list)
    for i, item in enumerate(items):
        mnx, mny, mxx, mxy = item[4]
        x0 = int(math.floor((mnx - GAP) / cell))
        x1 = int(math.floor((mxx + GAP) / cell))
        y0 = int(math.floor((mny - GAP) / cell))
        y1 = int(math.floor((mxy + GAP) / cell))
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                grid[(gx, gy)].append(i)

    checked = set()
    min_gap = float("inf")
    for bucket in grid.values():
        m = len(bucket)
        for a in range(m):
            i = bucket[a]
            bi = items[i][4]
            for b in range(a + 1, m):
                j = bucket[b]
                pair = (i, j) if i < j else (j, i)
                if pair in checked:
                    continue
                checked.add(pair)
                bj = items[j][4]
                if (
                    bi[2] + GAP < bj[0]
                    or bj[2] + GAP < bi[0]
                    or bi[3] + GAP < bj[1]
                    or bj[3] + GAP < bi[1]
                ):
                    continue
                if items[i][2] and items[j][2]:
                    cx1, cy1, r1 = items[i][3]
                    cx2, cy2, r2 = items[j][3]
                    d = math.hypot(cx1 - cx2, cy1 - cy2) - r1 - r2
                elif items[i][2]:
                    cx, cy, r = items[i][3]
                    d = circle_poly_dist(cx, cy, r, items[j][3])
                elif items[j][2]:
                    cx, cy, r = items[j][3]
                    d = circle_poly_dist(cx, cy, r, items[i][3])
                else:
                    d = poly_poly_dist(items[i][3], items[j][3])
                if d < min_gap:
                    min_gap = d
                if d < GAP - EPS:
                    errors.append(
                        f"Gap violation between #{i}({items[i][1]}) and #{j}({items[j][1]}): dist={d:.6f} < {GAP}"
                    )
                    if len(errors) > 20:
                        break
            if len(errors) > 20:
                break
        if len(errors) > 20:
            break

    n_sets = len(sets_count) if not errors else 0
    wa = L * W - n_sets * a_set
    util = (n_sets * a_set) / (L * W) * 100.0
    print(
        f"VALID={len(errors)==0} | n={n_sets} | WA={wa:.2f} mm2 | Util={util:.2f}% | min_gap={min_gap:.4f} mm | errors={len(errors)}"
    )
    for e in errors[:5]:
        print("  ERR:", e)
    return len(errors) == 0


if __name__ == "__main__":
    ok = verify(sys.argv[1], sys.argv[2])
    sys.exit(0 if ok else 1)
