import json
import math
import sys
from typing import List, Tuple, Dict, Any

EPS = 1e-6
KERF = 1.0


def polygon_area(pts: List[Tuple[float, float]]) -> float:
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def fit_rigid_transform(src: List[Tuple[float, float]], dst: List[Tuple[float, float]]):
    """Find best-fit rotation (no flip) + translation from src to dst via complex inner product."""
    n = len(src)
    sx = sum(p[0] for p in src) / n
    sy = sum(p[1] for p in src) / n
    dx = sum(p[0] for p in dst) / n
    dy = sum(p[1] for p in dst) / n
    re = 0.0
    im = 0.0
    for (px, py), (qx, qy) in zip(src, dst):
        ux, uy = px - sx, py - sy
        vx, vy = qx - dx, qy - dy
        # (vx + i vy) * conj(ux + i uy) = (vx*ux + vy*uy) + i(vy*ux - vx*uy)
        re += vx * ux + vy * uy
        im += vy * ux - vx * uy
    norm = math.hypot(re, im)
    if norm < 1e-15:
        c, s = 1.0, 0.0
    else:
        c, s = re / norm, im / norm
    fitted = []
    max_err = 0.0
    for (px, py), (qx, qy) in zip(src, dst):
        ux, uy = px - sx, py - sy
        fx = dx + c * ux - s * uy
        fy = dy + s * ux + c * uy
        fitted.append((fx, fy))
        err = math.hypot(fx - qx, fy - qy)
        if err > max_err:
            max_err = err
    return fitted, max_err


def point_to_segment_dist_sq(px, py, ax, ay, bx, by) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    c1 = vx * wx + vy * wy
    if c1 <= 0.0:
        return wx * wx + wy * wy
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        dx, dy = px - bx, py - by
        return dx * dx + dy * dy
    t = c1 / c2
    projx = ax + t * vx
    projy = ay + t * vy
    dx, dy = px - projx, py - projy
    return dx * dx + dy * dy


def segments_intersect(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    def on_seg(px, py, qx, qy, rx, ry):
        return (min(px, rx) - 1e-12 <= qx <= max(px, rx) + 1e-12 and
                min(py, ry) - 1e-12 <= qy <= max(py, ry) + 1e-12)

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)

    if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and ((o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)):
        return True
    if abs(o1) <= 1e-12 and on_seg(ax, ay, cx, cy, bx, by):
        return True
    if abs(o2) <= 1e-12 and on_seg(ax, ay, dx, dy, bx, by):
        return True
    if abs(o3) <= 1e-12 and on_seg(cx, cy, ax, ay, dx, dy):
        return True
    if abs(o4) <= 1e-12 and on_seg(cx, cy, bx, by, dx, dy):
        return True
    return False


def point_in_polygon(px, py, poly: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def poly_poly_distance(p1: List[Tuple[float, float]], p2: List[Tuple[float, float]]) -> float:
    n1, n2 = len(p1), len(p2)
    # Edge intersections
    for i in range(n1):
        ax, ay = p1[i]
        bx, by = p1[(i + 1) % n1]
        for j in range(n2):
            cx, cy = p2[j]
            dx, dy = p2[(j + 1) % n2]
            if segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
                return 0.0
    # Containment
    if point_in_polygon(p1[0][0], p1[0][1], p2) or point_in_polygon(p2[0][0], p2[0][1], p1):
        return 0.0
    # Min vertex-to-edge distance
    min_d2 = float('inf')
    for x, y in p1:
        for j in range(n2):
            cx, cy = p2[j]
            dx, dy = p2[(j + 1) % n2]
            d2 = point_to_segment_dist_sq(x, y, cx, cy, dx, dy)
            if d2 < min_d2:
                min_d2 = d2
    for x, y in p2:
        for i in range(n1):
            ax, ay = p1[i]
            bx, by = p1[(i + 1) % n1]
            d2 = point_to_segment_dist_sq(x, y, ax, ay, bx, by)
            if d2 < min_d2:
                min_d2 = d2
    return math.sqrt(min_d2)


def poly_circle_distance(poly: List[Tuple[float, float]], cx: float, cy: float, r: float) -> float:
    if point_in_polygon(cx, cy, poly):
        return 0.0
    n = len(poly)
    min_d2 = float('inf')
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        d2 = point_to_segment_dist_sq(cx, cy, ax, ay, bx, by)
        if d2 < min_d2:
            min_d2 = d2
    return max(0.0, math.sqrt(min_d2) - r)


def check_solution(inp: Dict[str, Any], out: Dict[str, Any], demo_id_mode: bool = False) -> Dict[str, Any]:
    L = inp.get("L", 6000)
    W = inp.get("W", 1500)
    piece_defs = {p["id"]: p for p in inp["pieces"]}

    set_area = 0.0
    for p in inp["pieces"]:
        if "radius" in p:
            a = math.pi * (p["radius"] ** 2)
        else:
            a = polygon_area(p["vertices"])
        set_area += a * p["quantity"]

    placements = out.get("placements", [])
    errors = []
    parsed = []
    sets: Dict[int, Dict[str, int]] = {}

    for idx, pl in enumerate(placements):
        sid = pl.get("set_id")
        pid = pl.get("piece_id")
        base_pid = pid
        if base_pid not in piece_defs and demo_id_mode:
            # Strip trailing digits (e.g. A1 -> A)
            stripped = pid.rstrip("0123456789")
            if stripped in piece_defs:
                base_pid = stripped
        if base_pid not in piece_defs:
            errors.append(f"Placement {idx}: unknown piece_id {pid}")
            continue
        pdef = piece_defs[base_pid]
        sets.setdefault(sid, {})
        sets[sid][base_pid] = sets[sid].get(base_pid, 0) + 1

        if "radius" in pdef:
            r = float(pdef["radius"])
            cx, cy = pl["center"]
            if cx - r < -EPS or cx + r > L + EPS or cy - r < -EPS or cy + r > W + EPS:
                errors.append(f"Placement {idx} ({pid}, set {sid}): out of bounds")
            bbox = (cx - r, cy - r, cx + r, cy + r)
            parsed.append(("circle", (cx, cy, r), bbox, sid, pid))
        else:
            verts = [(float(v[0]), float(v[1])) for v in pl.get("vertices", [])]
            src = [(float(v[0]), float(v[1])) for v in pdef["vertices"]]
            if len(verts) != len(src):
                errors.append(f"Placement {idx} ({pid}, set {sid}): vertex count mismatch")
                continue
            fitted, max_err = fit_rigid_transform(src, verts)
            if max_err > EPS:
                errors.append(f"Placement {idx} ({pid}, set {sid}): rigid transform error {max_err:.2e} > {EPS}")
            xs = [v[0] for v in fitted]
            ys = [v[1] for v in fitted]
            minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
            if minx < -EPS or maxx > L + EPS or miny < -EPS or maxy > W + EPS:
                errors.append(f"Placement {idx} ({pid}, set {sid}): out of bounds [{minx:.3f},{maxx:.3f}]x[{miny:.3f},{maxy:.3f}]")
            parsed.append(("poly", fitted, (minx, miny, maxx, maxy), sid, pid))

    # Check complete sets
    for sid, counts in sets.items():
        for pid, pdef in piece_defs.items():
            if counts.get(pid, 0) != pdef["quantity"]:
                errors.append(f"Set {sid}: piece {pid} count {counts.get(pid, 0)} != {pdef['quantity']}")

    # Check kerf gap between all pairs (sweep-line sorted by minx for speed, 100% exact)
    parsed.sort(key=lambda item: item[2][0])
    m = len(parsed)
    min_gap_seen = float('inf')
    for i in range(m):
        ti, gi, bi, sidi, pidi = parsed[i]
        limit_x = bi[2] + KERF + 2.0
        for j in range(i + 1, m):
            tj, gj, bj, sidj, pidj = parsed[j]
            if bj[0] > limit_x:
                break
            if bi[3] + KERF + 2.0 <= bj[1] or bj[3] + KERF + 2.0 <= bi[1]:
                continue
            if ti == "poly" and tj == "poly":
                d = poly_poly_distance(gi, gj)
            elif ti == "circle" and tj == "circle":
                d = max(0.0, math.hypot(gi[0] - gj[0], gi[1] - gj[1]) - gi[2] - gj[2])
            elif ti == "poly" and tj == "circle":
                d = poly_circle_distance(gi, gj[0], gj[1], gj[2])
            else:
                d = poly_circle_distance(gj, gi[0], gi[1], gi[2])
            if d < min_gap_seen:
                min_gap_seen = d
            if d < KERF - EPS:
                errors.append(f"Kerf violation ({d:.6f} mm): ({pidi},set {sidi}) vs ({pidj},set {sidj})")

    valid = len(errors) == 0
    n_sets = len(sets) if valid else 0
    total_area = L * W
    used_area = n_sets * set_area
    wa = total_area - used_area
    util = used_area / total_area if total_area > 0 else 0.0
    return {
        "valid": valid,
        "n_sets": n_sets,
        "set_area": set_area,
        "used_area": used_area,
        "waste_area": wa,
        "utilization": util,
        "min_gap": min_gap_seen,
        "errors": errors[:20],
        "total_errors": len(errors),
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python checker.py <input.json> <output.json> [--demo-id]")
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        inp = json.load(f)
    with open(sys.argv[2], "r", encoding="utf-8") as f:
        out = json.load(f)
    demo_mode = "--demo-id" in sys.argv
    res = check_solution(inp, out, demo_id_mode=demo_mode)
    print(json.dumps(res, indent=2))
