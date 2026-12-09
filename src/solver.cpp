#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>

using namespace std;

static constexpr double PI = 3.14159265358979323846;
static constexpr double GAP_SAFE = 0.505; // half of 1.0 mm + 0.005 mm safety margin
static constexpr double EXACT_GAP = 1.005;

struct Pt {
    double x, y;
};

struct PieceSpec {
    string id;
    int quantity = 1;
    bool is_circle = false;
    double radius = 0.0;
    vector<Pt> orig_verts;
    double area = 0.0;
    double max_dim = 0.0;
    double mabr_angle = 0.0;
    double longest_edge_angle = 0.0;
};

struct Problem {
    int L = 6000;
    int W = 1500;
    vector<PieceSpec> pieces;
    double set_area = 0.0;
    int total_pcs_per_set = 0;
};

// ---------------- Minimal JSON Parser ----------------
struct JsonParser {
    const string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t'))
            pos++;
    }
    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) { pos++; return true; }
        return false;
    }
    string parse_string() {
        skip_ws();
        if (s[pos] == '"') pos++;
        string res;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) pos++;
            res.push_back(s[pos++]);
        }
        if (pos < s.size() && s[pos] == '"') pos++;
        return res;
    }
    double parse_number() {
        skip_ws();
        size_t start = pos;
        if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) pos++;
        while (pos < s.size() && (isdigit((unsigned char)s[pos]) || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '-' || s[pos] == '+')) {
            if ((s[pos] == '-' || s[pos] == '+') && pos > start && s[pos - 1] != 'e' && s[pos - 1] != 'E') break;
            pos++;
        }
        return stod(s.substr(start, pos - start));
    }
    void skip_value() {
        skip_ws();
        if (pos >= s.size()) return;
        if (s[pos] == '"') { parse_string(); return; }
        if (s[pos] == '{') {
            pos++;
            while (!consume('}')) {
                parse_string();
                consume(':');
                skip_value();
                consume(',');
            }
            return;
        }
        if (s[pos] == '[') {
            pos++;
            while (!consume(']')) {
                skip_value();
                consume(',');
            }
            return;
        }
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && !isspace((unsigned char)s[pos]))
            pos++;
    }
};

double poly_area(const vector<Pt>& pts) {
    double a = 0.0;
    size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p1 = pts[i];
        const auto& p2 = pts[(i + 1) % n];
        a += p1.x * p2.y - p2.x * p1.y;
    }
    return fabs(a) * 0.5;
}

void compute_angles(const vector<Pt>& pts, double& mabr_ang, double& longest_ang) {
    mabr_ang = 0.0;
    longest_ang = 0.0;
    if (pts.size() < 3) return;
    vector<Pt> p = pts;
    sort(p.begin(), p.end(), [](const Pt& a, const Pt& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    auto cross = [](const Pt& o, const Pt& a, const Pt& b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    };
    vector<Pt> h;
    for (const auto& pt : p) {
        while (h.size() >= 2 && cross(h[h.size() - 2], h.back(), pt) <= 0) h.pop_back();
        h.push_back(pt);
    }
    size_t t = h.size() + 1;
    for (int i = (int)p.size() - 2; i >= 0; --i) {
        while (h.size() >= t && cross(h[h.size() - 2], h.back(), p[i]) <= 0) h.pop_back();
        h.push_back(p[i]);
    }
    if (h.size() > 1) h.pop_back();

    double best_area = 1e30;
    double best_len = -1.0;
    for (size_t i = 0; i < h.size(); ++i) {
        const auto& a = h[i];
        const auto& b = h[(i + 1) % h.size()];
        double len = hypot(b.x - a.x, b.y - a.y);
        double ang = -atan2(b.y - a.y, b.x - a.x);
        if (len > best_len) {
            best_len = len;
            longest_ang = ang;
        }
        double ca = cos(ang), sa = sin(ang);
        double mnx = 1e30, mxx = -1e30, mny = 1e30, mxy = -1e30;
        for (const auto& v : h) {
            double rx = ca * v.x - sa * v.y;
            double ry = sa * v.x + ca * v.y;
            if (rx < mnx) mnx = rx;
            if (rx > mxx) mxx = rx;
            if (ry < mny) mny = ry;
            if (ry > mxy) mxy = ry;
        }
        double ar = (mxx - mnx) * (mxy - mny);
        if (ar < best_area) {
            best_area = ar;
            mabr_ang = ang;
            if ((mxy - mny) > (mxx - mnx)) mabr_ang += PI * 0.5;
        }
    }
}

Problem parse_problem(const string& filename) {
    ifstream ifs(filename);
    stringstream ss;
    ss << ifs.rdbuf();
    string content = ss.str();
    JsonParser jp{content, 0};
    Problem prob;
    jp.consume('{');
    while (!jp.consume('}')) {
        string key = jp.parse_string();
        jp.consume(':');
        if (key == "L") prob.L = (int)llround(jp.parse_number());
        else if (key == "W") prob.W = (int)llround(jp.parse_number());
        else if (key == "pieces") {
            jp.consume('[');
            while (!jp.consume(']')) {
                PieceSpec ps;
                jp.consume('{');
                while (!jp.consume('}')) {
                    string pk = jp.parse_string();
                    jp.consume(':');
                    if (pk == "id") ps.id = jp.parse_string();
                    else if (pk == "quantity") ps.quantity = (int)llround(jp.parse_number());
                    else if (pk == "radius") {
                        ps.is_circle = true;
                        ps.radius = jp.parse_number();
                    } else if (pk == "vertices") {
                        jp.consume('[');
                        while (!jp.consume(']')) {
                            jp.consume('[');
                            double x = jp.parse_number();
                            jp.consume(',');
                            double y = jp.parse_number();
                            jp.consume(']');
                            ps.orig_verts.push_back({x, y});
                            jp.consume(',');
                        }
                    } else {
                        jp.skip_value();
                    }
                    jp.consume(',');
                }
                if (ps.is_circle) {
                    ps.area = PI * ps.radius * ps.radius;
                    ps.max_dim = 2.0 * ps.radius;
                    ps.mabr_angle = 0.0;
                    ps.longest_edge_angle = 0.0;
                } else {
                    ps.area = poly_area(ps.orig_verts);
                    compute_angles(ps.orig_verts, ps.mabr_angle, ps.longest_edge_angle);
                    double mnx = 1e30, mxx = -1e30, mny = 1e30, mxy = -1e30;
                    for (auto& v : ps.orig_verts) {
                        mnx = min(mnx, v.x); mxx = max(mxx, v.x);
                        mny = min(mny, v.y); mxy = max(mxy, v.y);
                    }
                    ps.max_dim = max(mxx - mnx, mxy - mny);
                }
                prob.set_area += ps.area * ps.quantity;
                prob.total_pcs_per_set += ps.quantity;
                prob.pieces.push_back(std::move(ps));
                jp.consume(',');
            }
        } else {
            jp.skip_value();
        }
        jp.consume(',');
    }
    return prob;
}

// ---------------- Exact Geometry Helpers ----------------
static inline double point_seg_dist_sq(double px, double py, double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay;
    double l2 = dx * dx + dy * dy;
    if (l2 == 0.0) return (px - ax) * (px - ax) + (py - ay) * (py - ay);
    double t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    double cx = ax + t * dx, cy = ay + t * dy;
    return (px - cx) * (px - cx) + (py - cy) * (py - cy);
}

static inline double point_box_dist_sq(double px, double py, double x0, double y0, double x1, double y1) {
    double dx = (px < x0) ? (x0 - px) : ((px > x1) ? (px - x1) : 0.0);
    double dy = (py < y0) ? (y0 - py) : ((py > y1) ? (py - y1) : 0.0);
    return dx * dx + dy * dy;
}

static inline bool seg_intersects_box(double ax, double ay, double bx, double by,
                                      double x0, double y0, double x1, double y1) {
    double dx = bx - ax, dy = by - ay;
    double t0 = 0.0, t1 = 1.0;
    auto clip = [&](double p, double q) -> bool {
        if (fabs(p) < 1e-15) return q >= 0.0;
        double r = q / p;
        if (p < 0.0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
        return true;
    };
    return clip(-dx, ax - x0) && clip(dx, x1 - ax) && clip(-dy, ay - y0) && clip(dy, y1 - ay);
}

static inline bool box_seg_within(double x0, double y0, double x1, double y1,
                                  double ax, double ay, double bx, double by, double r, double r2) {
    if (max(ax, bx) < x0 - r || min(ax, bx) > x1 + r ||
        max(ay, by) < y0 - r || min(ay, by) > y1 + r) return false;
    if (seg_intersects_box(ax, ay, bx, by, x0, y0, x1, y1)) return true;
    if (point_box_dist_sq(ax, ay, x0, y0, x1, y1) <= r2) return true;
    if (point_box_dist_sq(bx, by, x0, y0, x1, y1) <= r2) return true;
    if (point_seg_dist_sq(x0, y0, ax, ay, bx, by) <= r2) return true;
    if (point_seg_dist_sq(x1, y0, ax, ay, bx, by) <= r2) return true;
    if (point_seg_dist_sq(x0, y1, ax, ay, bx, by) <= r2) return true;
    if (point_seg_dist_sq(x1, y1, ax, ay, bx, by) <= r2) return true;
    return false;
}

static inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

static inline bool segs_intersect_exact(double ax, double ay, double bx, double by,
                                        double cx, double cy, double dx, double dy) {
    if (max(ax, bx) < min(cx, dx) || max(cx, dx) < min(ax, bx) ||
        max(ay, by) < min(cy, dy) || max(cy, dy) < min(ay, by)) return false;
    double o1 = orient2d(ax, ay, bx, by, cx, cy);
    double o2 = orient2d(ax, ay, bx, by, dx, dy);
    double o3 = orient2d(cx, cy, dx, dy, ax, ay);
    double o4 = orient2d(cx, cy, dx, dy, bx, by);
    if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
        ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) return true;
    return false;
}

static inline bool point_in_poly_exact(double px, double py, const vector<Pt>& poly, double ox, double oy) {
    bool inside = false;
    int n = (int)poly.size();
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = poly[i].x + ox, yi = poly[i].y + oy;
        double xj = poly[j].x + ox, yj = poly[j].y + oy;
        if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
            inside = !inside;
    }
    return inside;
}

// Returns true if exact distance between two placed polygons is < min_dist
static bool polys_too_close(const vector<Pt>& p1, double ox1, double oy1,
                            const vector<Pt>& p2, double ox2, double oy2, double min_dist) {
    double md2 = min_dist * min_dist;
    int n1 = (int)p1.size(), n2 = (int)p2.size();
    for (int i = 0; i < n1; ++i) {
        double ax = p1[i].x + ox1, ay = p1[i].y + oy1;
        double bx = p1[(i + 1) % n1].x + ox1, by = p1[(i + 1) % n1].y + oy1;
        for (int j = 0; j < n2; ++j) {
            double cx = p2[j].x + ox2, cy = p2[j].y + oy2;
            double dx = p2[(j + 1) % n2].x + ox2, dy = p2[(j + 1) % n2].y + oy2;
            if (segs_intersect_exact(ax, ay, bx, by, cx, cy, dx, dy)) return true;
            if (point_seg_dist_sq(ax, ay, cx, cy, dx, dy) < md2) return true;
            if (point_seg_dist_sq(cx, cy, ax, ay, bx, by) < md2) return true;
        }
    }
    if (point_in_poly_exact(p1[0].x + ox1, p1[0].y + oy1, p2, ox2, oy2)) return true;
    if (point_in_poly_exact(p2[0].x + ox2, p2[0].y + oy2, p1, ox1, oy1)) return true;
    return false;
}

// ---------------- Rotated Variant & Pairwise Cluster ----------------
struct RotatedVariant {
    double angle = 0.0;
    double cos_a = 1.0, sin_a = 0.0;
    double shift_x = 0.0, shift_y = 0.0;
    double exact_w = 0.0, exact_h = 0.0;
    vector<Pt> local_verts;

    int pw = 0, ph = 0, nwords = 0;
    vector<uint64_t> mask;
    vector<int> col_order;
};

void build_col_order(RotatedVariant& rv) {
    vector<int> non_empty;
    for (int c = 0; c < rv.pw; ++c) {
        uint64_t any = 0;
        for (int w = 0; w < rv.nwords; ++w) any |= rv.mask[(size_t)c * rv.nwords + w];
        if (any) non_empty.push_back(c);
    }
    vector<bool> used(rv.pw, false);
    auto add_col = [&](int c) {
        if (c >= 0 && c < rv.pw && !used[c]) {
            rv.col_order.push_back(c);
            used[c] = true;
        }
    };
    if (!non_empty.empty()) {
        add_col(non_empty[non_empty.size() / 2]);
        add_col(non_empty[0]);
        add_col(non_empty.back());
        add_col(non_empty[non_empty.size() / 4]);
        add_col(non_empty[(non_empty.size() * 3) / 4]);
        for (int c : non_empty) add_col(c);
    }
}

RotatedVariant build_variant(const PieceSpec& ps, double angle, double cell) {
    RotatedVariant rv;
    rv.angle = angle;
    rv.cos_a = cos(angle);
    rv.sin_a = sin(angle);

    if (ps.is_circle) {
        rv.exact_w = 2.0 * ps.radius;
        rv.exact_h = 2.0 * ps.radius;
        rv.shift_x = ps.radius;
        rv.shift_y = ps.radius;
    } else {
        double mnx = 1e30, mxx = -1e30, mny = 1e30, mxy = -1e30;
        rv.local_verts.resize(ps.orig_verts.size());
        for (size_t i = 0; i < ps.orig_verts.size(); ++i) {
            double rx = rv.cos_a * ps.orig_verts[i].x - rv.sin_a * ps.orig_verts[i].y;
            double ry = rv.sin_a * ps.orig_verts[i].x + rv.cos_a * ps.orig_verts[i].y;
            rv.local_verts[i] = {rx, ry};
            if (rx < mnx) mnx = rx;
            if (rx > mxx) mxx = rx;
            if (ry < mny) mny = ry;
            if (ry > mxy) mxy = ry;
        }
        rv.shift_x = -mnx;
        rv.shift_y = -mny;
        rv.exact_w = mxx - mnx;
        rv.exact_h = mxy - mny;
        for (auto& v : rv.local_verts) {
            v.x += rv.shift_x;
            v.y += rv.shift_y;
        }
    }

    int pad = (int)ceil(GAP_SAFE / cell);
    int base_w = (int)ceil(rv.exact_w / cell);
    int base_h = (int)ceil(rv.exact_h / cell);
    rv.pw = base_w + 2 * pad;
    rv.ph = base_h + 2 * pad;
    rv.nwords = (rv.ph + 63) / 64;
    rv.mask.assign((size_t)rv.pw * rv.nwords, 0ULL);

    auto set_bit = [&](int c, int r) {
        if (c >= 0 && c < rv.pw && r >= 0 && r < rv.ph) {
            rv.mask[(size_t)c * rv.nwords + (r >> 6)] |= (1ULL << (r & 63));
        }
    };

    double r_safe = GAP_SAFE;
    double r_safe_sq = r_safe * r_safe;

    if (ps.is_circle) {
        double cx = ps.radius, cy = ps.radius;
        double rad_eff = ps.radius + r_safe;
        double rad_sq = rad_eff * rad_eff;
        for (int c = 0; c < rv.pw; ++c) {
            double x0 = (c - pad) * cell, x1 = x0 + cell;
            for (int r = 0; r < rv.ph; ++r) {
                double y0 = (r - pad) * cell, y1 = y0 + cell;
                if (point_box_dist_sq(cx, cy, x0, y0, x1, y1) <= rad_sq) set_bit(c, r);
            }
        }
    } else {
        const auto& V = rv.local_verts;
        int n = (int)V.size();
        vector<double> xs;
        xs.reserve(32);
        for (int r = 0; r < rv.ph; ++r) {
            double wy = (r - pad + 0.5) * cell;
            xs.clear();
            for (int i = 0; i < n; ++i) {
                const Pt& a = V[i];
                const Pt& b = V[(i + 1) % n];
                if ((a.y <= wy && b.y > wy) || (b.y <= wy && a.y > wy)) {
                    xs.push_back(a.x + (wy - a.y) * (b.x - a.x) / (b.y - a.y));
                }
            }
            sort(xs.begin(), xs.end());
            for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                int c0 = max(0, (int)floor(xs[k] / cell) + pad);
                int c1 = min(rv.pw - 1, (int)ceil(xs[k + 1] / cell) + pad);
                for (int c = c0; c <= c1; ++c) {
                    double wx = (c - pad + 0.5) * cell;
                    if (wx >= xs[k] && wx <= xs[k + 1]) set_bit(c, r);
                }
            }
        }
        int margin_cells = (int)ceil(r_safe / cell) + 1;
        for (int i = 0; i < n; ++i) {
            const Pt& a = V[i];
            const Pt& b = V[(i + 1) % n];
            int c0 = max(0, (int)floor(min(a.x, b.x) / cell) + pad - margin_cells);
            int c1 = min(rv.pw - 1, (int)ceil(max(a.x, b.x) / cell) + pad + margin_cells);
            int r0 = max(0, (int)floor(min(a.y, b.y) / cell) + pad - margin_cells);
            int r1 = min(rv.ph - 1, (int)ceil(max(a.y, b.y) / cell) + pad + margin_cells);
            for (int c = c0; c <= c1; ++c) {
                double x0 = (c - pad) * cell, x1 = x0 + cell;
                for (int r = r0; r <= r1; ++r) {
                    if (rv.mask[(size_t)c * rv.nwords + (r >> 6)] & (1ULL << (r & 63))) continue;
                    double y0 = (r - pad) * cell, y1 = y0 + cell;
                    if (box_seg_within(x0, y0, x1, y1, a.x, a.y, b.x, b.y, r_safe, r_safe_sq)) {
                        set_bit(c, r);
                    }
                }
            }
        }
    }
    build_col_order(rv);
    return rv;
}

// Pairwise Pre-Cluster: 2 copies of the same piece interlocked head-to-toe!
struct PairCluster {
    bool valid = false;
    int var1 = 0, var2 = 1;
    double off1_x = 0.0, off1_y = 0.0;
    double off2_x = 0.0, off2_y = 0.0;
    double fill_ratio = 0.0;
    RotatedVariant combined; // union bitmask of the pair!
};

static bool masks_overlap_offset(const RotatedVariant& a, const RotatedVariant& b, int dx, int dy) {
    // Check if a at (0,0) overlaps b at (dx, dy)
    for (int cb : b.col_order) {
        int ca = cb + dx;
        if (ca < 0 || ca >= a.pw) continue;
        const uint64_t* ma = a.mask.data() + (size_t)ca * a.nwords;
        const uint64_t* mb = b.mask.data() + (size_t)cb * b.nwords;
        for (int wb = 0; wb < b.nwords; ++wb) {
            uint64_t m = mb[wb];
            if (!m) continue;
            int bit_pos = (wb << 6) + dy;
            if (bit_pos >= 0) {
                int wa = bit_pos >> 6;
                int sh = bit_pos & 63;
                if (wa < a.nwords && (ma[wa] & (m << sh))) return true;
                if (sh > 0 && wa + 1 < a.nwords && (ma[wa + 1] & (m >> (64 - sh)))) return true;
            } else {
                // bit_pos < 0
                int shift_right = -bit_pos;
                if (shift_right < 64) {
                    if (0 < a.nwords && (ma[0] & (m >> shift_right))) return true;
                }
            }
        }
    }
    return false;
}

PairCluster build_best_pair(const PieceSpec& ps, const vector<RotatedVariant>& vars,
                            int v1, int v2, double cell, int pad, double max_W) {
    PairCluster pc;
    if (ps.is_circle || v1 >= (int)vars.size() || v2 >= (int)vars.size()) return pc;
    const auto& a = vars[v1];
    const auto& b = vars[v2];
    int bw_a = (int)ceil(a.exact_w / cell);
    int bh_a = (int)ceil(a.exact_h / cell);
    int bw_b = (int)ceil(b.exact_w / cell);
    int bh_b = (int)ceil(b.exact_h / cell);

    double single_fill = ps.area / (a.exact_w * a.exact_h);
    double best_area = 1e30;
    int best_dx = 0, best_dy = 0;
    bool found = false;

    int step = 2;
    for (int dy = -bh_b; dy <= bh_a; dy += step) {
        double y_min = min(0.0, dy * cell);
        double y_max = max(a.exact_h, dy * cell + b.exact_h);
        if (y_max - y_min > max_W) continue;
        for (int dx = -bw_b; dx <= bw_a; dx += step) {
            double x_min = min(0.0, dx * cell);
            double x_max = max(a.exact_w, dx * cell + b.exact_w);
            double comb_area = (x_max - x_min) * (y_max - y_min);
            if (comb_area >= best_area) continue;
            if (!masks_overlap_offset(a, b, dx, dy)) {
                best_area = comb_area;
                best_dx = dx; best_dy = dy;
                found = true;
            }
        }
    }
    if (!found) return pc;

    // Fine 1-cell local refinement around (best_dx, best_dy)
    int cdx = best_dx, cdy = best_dy;
    for (int dy = cdy - 2; dy <= cdy + 2; ++dy) {
        double y_min = min(0.0, dy * cell);
        double y_max = max(a.exact_h, dy * cell + b.exact_h);
        if (y_max - y_min > max_W) continue;
        for (int dx = cdx - 2; dx <= cdx + 2; ++dx) {
            double x_min = min(0.0, dx * cell);
            double x_max = max(a.exact_w, dx * cell + b.exact_w);
            double comb_area = (x_max - x_min) * (y_max - y_min);
            if (comb_area >= best_area) continue;
            if (!masks_overlap_offset(a, b, dx, dy)) {
                best_area = comb_area;
                best_dx = dx; best_dy = dy;
            }
        }
    }

    double pair_fill = (2.0 * ps.area) / best_area;
    if (pair_fill <= single_fill * 1.03) return pc; // only keep if pair genuinely improves density by >3%

    int min_gx = min(0, best_dx);
    int min_gy = min(0, best_dy);
    int sh1_x = -min_gx, sh1_y = -min_gy;
    int sh2_x = best_dx - min_gx, sh2_y = best_dy - min_gy;

    pc.valid = true;
    pc.var1 = v1;
    pc.var2 = v2;
    pc.off1_x = sh1_x * cell;
    pc.off1_y = sh1_y * cell;
    pc.off2_x = sh2_x * cell;
    pc.off2_y = sh2_y * cell;
    pc.fill_ratio = pair_fill;

    auto& comb = pc.combined;
    comb.exact_w = max(pc.off1_x + a.exact_w, pc.off2_x + b.exact_w);
    comb.exact_h = max(pc.off1_y + a.exact_h, pc.off2_y + b.exact_h);
    comb.pw = max(sh1_x + a.pw, sh2_x + b.pw);
    comb.ph = max(sh1_y + a.ph, sh2_y + b.ph);
    comb.nwords = (comb.ph + 63) / 64;
    comb.mask.assign((size_t)comb.pw * comb.nwords, 0ULL);

    auto or_into = [&](const RotatedVariant& src, int ox, int oy) {
        int word_off = oy >> 6;
        int bit_off = oy & 63;
        int rshift = 64 - bit_off;
        for (int c = 0; c < src.pw; ++c) {
            const uint64_t* sm = src.mask.data() + (size_t)c * src.nwords;
            uint64_t* dm = comb.mask.data() + (size_t)(c + ox) * comb.nwords + word_off;
            for (int w = 0; w < src.nwords; ++w) {
                uint64_t m = sm[w];
                if (!m) continue;
                dm[w] |= (m << bit_off);
                if (bit_off > 0 && word_off + w + 1 < comb.nwords) dm[w + 1] |= (m >> rshift);
            }
        }
    };
    or_into(a, sh1_x, sh1_y);
    or_into(b, sh2_x, sh2_y);
    build_col_order(comb);
    return pc;
}

struct Placement {
    int set_id;
    int piece_idx;
    int var_idx;
    double x0, y0;
};

struct BitboardSolver {
    const Problem& prob;
    double cell;
    int pad;
    int GX, GY, BGX, BGY, BWORDS;
    // Variants per piece:
    // 0: mabr + 0, 1: mabr + 180, 2: mabr + 90, 3: mabr + 270
    // 4: longest_edge + 0, 5: longest_edge + 180 (if distinct)
    vector<vector<RotatedVariant>> variants;
    vector<vector<PairCluster>> pairs; // [piece_idx] -> horizontal pair, vertical pair, longest-edge pair
    double max_piece_area = 0.0;

    BitboardSolver(const Problem& p, double cell_mm, bool build_pairs = true)
        : prob(p), cell(cell_mm) {
        pad = (int)ceil(GAP_SAFE / cell);
        GX = (int)floor(prob.L / cell);
        GY = (int)floor(prob.W / cell);
        BGX = GX + 2 * pad + 2;
        BGY = GY + 2 * pad + 2;
        BWORDS = (BGY + 63) / 64 + 1;

        variants.resize(prob.pieces.size());
        pairs.resize(prob.pieces.size());
        for (size_t i = 0; i < prob.pieces.size(); ++i) {
            max_piece_area = max(max_piece_area, prob.pieces[i].area);
        }
        for (size_t i = 0; i < prob.pieces.size(); ++i) {
            const auto& ps = prob.pieces[i];
            if (ps.is_circle) {
                variants[i].push_back(build_variant(ps, 0.0, cell));
            } else {
                variants[i].push_back(build_variant(ps, ps.mabr_angle, cell));
                variants[i].push_back(build_variant(ps, ps.mabr_angle + PI, cell));
                variants[i].push_back(build_variant(ps, ps.mabr_angle + PI * 0.5, cell));
                variants[i].push_back(build_variant(ps, ps.mabr_angle + PI * 1.5, cell));
                double diff = fmod(fabs(ps.longest_edge_angle - ps.mabr_angle), PI * 0.5);
                if (diff > PI * 0.25) diff = PI * 0.5 - diff;
                if (diff > 0.04) {
                    variants[i].push_back(build_variant(ps, ps.longest_edge_angle, cell));
                    variants[i].push_back(build_variant(ps, ps.longest_edge_angle + PI, cell));
                }
                if (build_pairs && ps.area >= 0.15 * max_piece_area) {
                    // Build pairwise pre-clusters for horizontal, vertical, and longest-edge axes!
                    auto p_hor = build_best_pair(ps, variants[i], 0, 1, cell, pad, prob.W);
                    auto p_ver = build_best_pair(ps, variants[i], 2, 3, cell, pad, prob.W);
                    if (p_hor.valid) pairs[i].push_back(std::move(p_hor));
                    if (p_ver.valid) pairs[i].push_back(std::move(p_ver));
                    if (variants[i].size() >= 6) {
                        auto p_le = build_best_pair(ps, variants[i], 4, 5, cell, pad, prob.W);
                        if (p_le.valid) pairs[i].push_back(std::move(p_le));
                    }
                    // Sort pairs by fill_ratio descending
                    sort(pairs[i].begin(), pairs[i].end(), [](const PairCluster& a, const PairCluster& b) {
                        return a.fill_ratio > b.fill_ratio;
                    });
                }
            }
        }
    }

    inline bool collides(const vector<uint64_t>& board, const RotatedVariant& rv, int gx, int gy) const {
        int word_off = gy >> 6;
        int bit_off = gy & 63;
        const int nw = rv.nwords;
        const uint64_t* mdata = rv.mask.data();
        const uint64_t* bdata = board.data();

        if (bit_off == 0) {
            for (int c : rv.col_order) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                const uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + word_off;
                for (int w = 0; w < nw; ++w) {
                    if (mc[w] & bc[w]) return true;
                }
            }
        } else {
            const int rshift = 64 - bit_off;
            for (int c : rv.col_order) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                const uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + word_off;
                for (int w = 0; w < nw; ++w) {
                    uint64_t m = mc[w];
                    if (!m) continue;
                    if ((bc[w] & (m << bit_off)) || (bc[w + 1] & (m >> rshift))) return true;
                }
            }
        }
        return false;
    }

    inline void stamp(vector<uint64_t>& board, const RotatedVariant& rv, int gx, int gy) const {
        int word_off = gy >> 6;
        int bit_off = gy & 63;
        const int nw = rv.nwords;
        const uint64_t* mdata = rv.mask.data();
        uint64_t* bdata = board.data();
        if (bit_off == 0) {
            for (int c = 0; c < rv.pw; ++c) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + word_off;
                for (int w = 0; w < nw; ++w) bc[w] |= mc[w];
            }
        } else {
            const int rshift = 64 - bit_off;
            for (int c = 0; c < rv.pw; ++c) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + word_off;
                for (int w = 0; w < nw; ++w) {
                    uint64_t m = mc[w];
                    if (!m) continue;
                    bc[w] |= (m << bit_off);
                    bc[w + 1] |= (m >> rshift);
                }
            }
        }
    }

    // Continuous Vector Compaction: slide every placed piece left (-x) and down (-y) in exact double space!
    void compact_vector(vector<Placement>& pls) const {
        if (pls.empty()) return;
        // Sort by x0 ascending so leftmost pieces compact first
        vector<int> order(pls.size());
        for (size_t i = 0; i < pls.size(); ++i) order[i] = (int)i;
        sort(order.begin(), order.end(), [&](int a, int b) { return pls[a].x0 < pls[b].x0; });

        vector<double> mnx(pls.size()), mxx(pls.size()), mny(pls.size()), mxy(pls.size());
        auto update_bb = [&](int i) {
            const auto& rv = variants[pls[i].piece_idx][pls[i].var_idx];
            mnx[i] = pls[i].x0; mxx[i] = pls[i].x0 + rv.exact_w;
            mny[i] = pls[i].y0; mxy[i] = pls[i].y0 + rv.exact_h;
        };
        for (size_t i = 0; i < pls.size(); ++i) update_bb((int)i);

        auto is_valid_pos = [&](int idx, double nx, double ny) -> bool {
            const auto& ps = prob.pieces[pls[idx].piece_idx];
            const auto& rv = variants[pls[idx].piece_idx][pls[idx].var_idx];
            if (nx < 0.0 || ny < 0.0 || nx + rv.exact_w > prob.L || ny + rv.exact_h > prob.W) return false;
            double x1 = nx + rv.exact_w, y1 = ny + rv.exact_h;
            for (size_t j = 0; j < pls.size(); ++j) {
                if ((int)j == idx) continue;
                if (x1 + EXACT_GAP < mnx[j] || mxx[j] + EXACT_GAP < nx ||
                    y1 + EXACT_GAP < mny[j] || mxy[j] + EXACT_GAP < ny) continue;
                const auto& ps2 = prob.pieces[pls[j].piece_idx];
                const auto& rv2 = variants[pls[j].piece_idx][pls[j].var_idx];
                if (!ps.is_circle && !ps2.is_circle) {
                    if (polys_too_close(rv.local_verts, nx, ny, rv2.local_verts, pls[j].x0, pls[j].y0, EXACT_GAP))
                        return false;
                } else {
                    return false; // keep circles conservative
                }
            }
            return true;
        };

        // 2 passes of left + down continuous slide
        for (int pass = 0; pass < 2; ++pass) {
            for (int idx : order) {
                if (prob.pieces[pls[idx].piece_idx].is_circle) continue;
                // Try sliding left up to 20 mm (or until blocked)
                double max_shift = min(pls[idx].x0, 20.0);
                if (max_shift > 0.05) {
                    double lo = 0.0, hi = max_shift;
                    if (is_valid_pos(idx, pls[idx].x0 - hi, pls[idx].y0)) {
                        lo = hi;
                    } else {
                        for (int it = 0; it < 10; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (is_valid_pos(idx, pls[idx].x0 - mid, pls[idx].y0)) lo = mid;
                            else hi = mid;
                        }
                    }
                    if (lo > 0.01) {
                        pls[idx].x0 -= lo;
                        update_bb(idx);
                    }
                }
                // Try sliding down up to 8 mm
                double max_dy = min(pls[idx].y0, 8.0);
                if (max_dy > 0.05) {
                    double lo = 0.0, hi = max_dy;
                    if (is_valid_pos(idx, pls[idx].x0, pls[idx].y0 - hi)) {
                        lo = hi;
                    } else {
                        for (int it = 0; it < 8; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (is_valid_pos(idx, pls[idx].x0, pls[idx].y0 - mid)) lo = mid;
                            else hi = mid;
                        }
                    }
                    if (lo > 0.01) {
                        pls[idx].y0 -= lo;
                        update_bb(idx);
                    }
                }
            }
        }
    }

    // use_pairs: true = pack large piece types as pre-nested interlocking pairs first!
    bool try_pack(int n_sets, int axis_mode, int sort_mode, double x_weight, int tie_mode,
                  int y_step, bool use_pairs, vector<Placement>& out_placements) const {
        if (n_sets == 0) { out_placements.clear(); return true; }

        vector<int> type_order(prob.pieces.size());
        for (size_t i = 0; i < prob.pieces.size(); ++i) type_order[i] = (int)i;
        sort(type_order.begin(), type_order.end(), [&](int a, int b) {
            if (sort_mode == 0) return prob.pieces[a].area > prob.pieces[b].area;
            if (sort_mode == 1) return prob.pieces[a].max_dim > prob.pieces[b].max_dim;
            return (prob.pieces[a].area * prob.pieces[a].quantity) >
                   (prob.pieces[b].area * prob.pieces[b].quantity);
        });

        vector<uint64_t> board((size_t)BGX * BWORDS, 0ULL);
        out_placements.clear();
        out_placements.reserve((size_t)n_sets * prob.total_pcs_per_set);

        for (int pidx : type_order) {
            const auto& ps = prob.pieces[pidx];
            const auto& vars = variants[pidx];
            int total_copies = n_sets * ps.quantity;
            int nvars = (int)vars.size();
            int placed_copies = 0;

            // 1. Pairwise Pre-Clustering phase for large pieces!
            if (use_pairs && !pairs[pidx].empty() && total_copies >= 2) {
                int npairs = total_copies / 2;
                int np_cand = (int)pairs[pidx].size();
                // Filter pair candidates by axis_mode if requested
                vector<int> p_allowed;
                if (axis_mode == 0 || axis_mode == 4 || axis_mode == 3) {
                    for (int k = 0; k < np_cand; ++k) p_allowed.push_back(k);
                } else {
                    p_allowed.push_back(0); // best fill_ratio pair
                }

                vector<int> p_max_gx(np_cand, -1), p_max_gy(np_cand, -1), p_pw(np_cand, 0);
                vector<vector<int>> p_min_x(np_cand);
                for (int k : p_allowed) {
                    const auto& rv = pairs[pidx][k].combined;
                    p_max_gx[k] = (int)floor((prob.L - rv.exact_w) / cell);
                    p_max_gy[k] = (int)floor((prob.W - rv.exact_h) / cell);
                    p_pw[k] = (int)ceil(rv.exact_w / cell);
                    if (p_max_gy[k] >= 0) p_min_x[k].assign(p_max_gy[k] + 1, 0);
                }

                bool pair_ok = true;
                for (int pcopy = 0; pcopy < npairs; ++pcopy) {
                    double best_score = 1e30, best_xm = 1e30;
                    int best_k = -1, best_gx = -1, best_gy = -1;
                    for (int k : p_allowed) {
                        if (p_max_gx[k] < 0 || p_max_gy[k] < 0) continue;
                        const auto& rv = pairs[pidx][k].combined;
                        int x_stride = (p_pw[k] >= 20) ? 4 : 1;
                        for (int gy = 0; gy <= p_max_gy[k]; gy += y_step) {
                            int gx_start = p_min_x[k][gy];
                            int gx_limit = p_max_gx[k];
                            if (best_k >= 0) gx_limit = min(gx_limit, (int)floor(best_xm - x_weight * p_pw[k]));
                            if (gx_start > gx_limit) continue;

                            int found_gx = -1;
                            int gx = gx_start;
                            while (gx <= gx_limit) {
                                if (!collides(board, rv, gx, gy)) {
                                    int b = max(gx_start, gx - x_stride + 1);
                                    while (b < gx && collides(board, rv, b, gy)) b++;
                                    found_gx = b;
                                    break;
                                }
                                gx += x_stride;
                            }
                            if (found_gx < 0 && gx - x_stride < gx_limit) {
                                for (int b = max(gx_start, gx - x_stride + 1); b <= gx_limit; ++b) {
                                    if (!collides(board, rv, b, gy)) { found_gx = b; break; }
                                }
                            }
                            if (found_gx >= 0) {
                                p_min_x[k][gy] = found_gx;
                                double xm = (double)found_gx + x_weight * p_pw[k];
                                double tie = (tie_mode == 0) ? (double)gy : (double)min(gy, p_max_gy[k] - gy);
                                double sc = xm * 10000.0 + tie;
                                if (sc < best_score) {
                                    best_score = sc; best_xm = xm;
                                    best_k = k; best_gx = found_gx; best_gy = gy;
                                }
                            } else {
                                p_min_x[k][gy] = gx_limit + 1;
                            }
                        }
                    }
                    if (best_k < 0) { pair_ok = false; break; }
                    const auto& pc = pairs[pidx][best_k];
                    stamp(board, pc.combined, best_gx, best_gy);
                    int s1 = (placed_copies / ps.quantity) + 1;
                    out_placements.push_back({s1, pidx, pc.var1, best_gx * cell + pc.off1_x, best_gy * cell + pc.off1_y});
                    placed_copies++;
                    int s2 = (placed_copies / ps.quantity) + 1;
                    out_placements.push_back({s2, pidx, pc.var2, best_gx * cell + pc.off2_x, best_gy * cell + pc.off2_y});
                    placed_copies++;
                }
                // Any remaining copies (or if pair couldn't fit near the right edge) fall through to single-piece packing!
                (void)pair_ok;
            }

            // 2. Single-piece packing for all remaining copies
            if (placed_copies >= total_copies) continue;

            vector<int> allowed;
            double unlock_thresh = (axis_mode == 4) ? 0.35 : 0.18;
            if (ps.is_circle || nvars == 1) {
                allowed = {0};
            } else if (axis_mode == 3 || ps.area < unlock_thresh * max_piece_area) {
                allowed = {0, 1, 2, 3};
            } else if (axis_mode == 1) {
                allowed = {0, 1};
            } else if (axis_mode == 2) {
                allowed = {2, 3};
            } else if (axis_mode == 5 && nvars >= 6) {
                allowed = {4, 5}; // longest hull edge axis!
            } else {
                double h_hor = vars[0].exact_h + 1.5;
                double h_ver = vars[2].exact_h + 1.5;
                double fill_hor = (h_hor <= prob.W) ? (floor(prob.W / h_hor) * h_hor / prob.W) : 0.0;
                double fill_ver = (h_ver <= prob.W) ? (floor(prob.W / h_ver) * h_ver / prob.W) : 0.0;
                if (fill_hor >= fill_ver) allowed = {0, 1};
                else allowed = {2, 3};
            }

            vector<int> max_gx(nvars, -1), max_gy(nvars, -1), pw_nom(nvars, 0);
            vector<vector<int>> min_x(nvars);
            for (int v : allowed) {
                max_gx[v] = (int)floor((prob.L - vars[v].exact_w) / cell);
                max_gy[v] = (int)floor((prob.W - vars[v].exact_h) / cell);
                pw_nom[v] = (int)ceil(vars[v].exact_w / cell);
                if (max_gy[v] >= 0) min_x[v].assign(max_gy[v] + 1, 0);
            }

            for (int copy = placed_copies; copy < total_copies; ++copy) {
                int set_id = (copy / ps.quantity) + 1;
                double best_score = 1e30;
                double best_xm = 1e30;
                int best_v = -1, best_gx = -1, best_gy = -1;

                auto eval_pos = [&](int v, int gx, int gy) {
                    double xm = (double)gx + x_weight * pw_nom[v];
                    double tie = (tie_mode == 0) ? (double)gy : (double)min(gy, max_gy[v] - gy);
                    double sc = xm * 10000.0 + tie;
                    if (sc < best_score) {
                        best_score = sc;
                        best_xm = xm;
                        best_v = v; best_gx = gx; best_gy = gy;
                    }
                };

                for (int v : allowed) {
                    if (max_gx[v] < 0 || max_gy[v] < 0) continue;
                    const auto& rv = vars[v];
                    int x_stride = (pw_nom[v] >= 20) ? 4 : 1;

                    for (int gy = 0; gy <= max_gy[v]; gy += y_step) {
                        int gx_start = min_x[v][gy];
                        int gx_limit = max_gx[v];
                        if (best_v >= 0) {
                            gx_limit = min(gx_limit, (int)floor(best_xm - x_weight * pw_nom[v]));
                        }
                        if (gx_start > gx_limit) continue;

                        int found_gx = -1;
                        if (x_stride == 1) {
                            for (int gx = gx_start; gx <= gx_limit; ++gx) {
                                if (!collides(board, rv, gx, gy)) { found_gx = gx; break; }
                            }
                        } else {
                            int gx = gx_start;
                            while (gx <= gx_limit) {
                                if (!collides(board, rv, gx, gy)) {
                                    int b = max(gx_start, gx - x_stride + 1);
                                    while (b < gx && collides(board, rv, b, gy)) b++;
                                    found_gx = b;
                                    break;
                                }
                                gx += x_stride;
                            }
                            if (found_gx < 0 && gx - x_stride < gx_limit) {
                                for (int b = max(gx_start, gx - x_stride + 1); b <= gx_limit; ++b) {
                                    if (!collides(board, rv, b, gy)) { found_gx = b; break; }
                                }
                            }
                        }

                        if (found_gx >= 0) {
                            min_x[v][gy] = found_gx;
                            eval_pos(v, found_gx, gy);
                        } else {
                            min_x[v][gy] = gx_limit + 1;
                        }
                    }
                }

                if (best_v >= 0 && y_step > 1) {
                    const auto& rv = vars[best_v];
                    int r_lo = max(0, best_gy - y_step + 1);
                    int r_hi = min(max_gy[best_v], best_gy + y_step - 1);
                    for (int gy = r_lo; gy <= r_hi; ++gy) {
                        if (gy == best_gy) continue;
                        int gx_start = min_x[best_v][gy];
                        int gx_limit = min(max_gx[best_v], best_gx);
                        for (int gx = gx_start; gx <= gx_limit; ++gx) {
                            if (!collides(board, rv, gx, gy)) {
                                min_x[best_v][gy] = gx;
                                eval_pos(best_v, gx, gy);
                                break;
                            }
                        }
                    }
                }

                if (best_v < 0) return false;
                stamp(board, vars[best_v], best_gx, best_gy);
                out_placements.push_back({set_id, pidx, best_v, best_gx * cell, best_gy * cell});
            }
        }
        return true;
    }

    // Interleaved Set-by-Set packing (packs k_batch sets at a time, largest to smallest inside each batch)
    bool try_pack_interleaved(int n_sets, int k_batch, int axis_mode, double x_weight, int y_step,
                              vector<Placement>& out_placements) const {
        if (n_sets == 0) { out_placements.clear(); return true; }
        vector<int> type_order(prob.pieces.size());
        for (size_t i = 0; i < prob.pieces.size(); ++i) type_order[i] = (int)i;
        sort(type_order.begin(), type_order.end(), [&](int a, int b) {
            return prob.pieces[a].area > prob.pieces[b].area;
        });

        vector<uint64_t> board((size_t)BGX * BWORDS, 0ULL);
        out_placements.clear();
        out_placements.reserve((size_t)n_sets * prob.total_pcs_per_set);

        // Precompute allowed variants & min_x cache per piece type across batches
        int ntypes = (int)prob.pieces.size();
        vector<vector<int>> allowed(ntypes);
        vector<vector<int>> max_gx(ntypes), max_gy(ntypes), pw_nom(ntypes);
        vector<vector<vector<int>>> min_x(ntypes);

        for (int pidx = 0; pidx < ntypes; ++pidx) {
            const auto& ps = prob.pieces[pidx];
            const auto& vars = variants[pidx];
            int nvars = (int)vars.size();
            if (ps.is_circle || nvars == 1) allowed[pidx] = {0};
            else if (axis_mode == 3 || ps.area < 0.25 * max_piece_area) allowed[pidx] = {0, 1, 2, 3};
            else if (axis_mode == 1) allowed[pidx] = {0, 1};
            else if (axis_mode == 2) allowed[pidx] = {2, 3};
            else {
                double h_hor = vars[0].exact_h + 1.5;
                double h_ver = vars[2].exact_h + 1.5;
                double f_hor = (h_hor <= prob.W) ? (floor(prob.W / h_hor) * h_hor / prob.W) : 0.0;
                double f_ver = (h_ver <= prob.W) ? (floor(prob.W / h_ver) * h_ver / prob.W) : 0.0;
                allowed[pidx] = (f_hor >= f_ver) ? vector<int>{0, 1} : vector<int>{2, 3};
            }
            max_gx[pidx].assign(nvars, -1);
            max_gy[pidx].assign(nvars, -1);
            pw_nom[pidx].assign(nvars, 0);
            min_x[pidx].resize(nvars);
            for (int v : allowed[pidx]) {
                max_gx[pidx][v] = (int)floor((prob.L - vars[v].exact_w) / cell);
                max_gy[pidx][v] = (int)floor((prob.W - vars[v].exact_h) / cell);
                pw_nom[pidx][v] = (int)ceil(vars[v].exact_w / cell);
                if (max_gy[pidx][v] >= 0) min_x[pidx][v].assign(max_gy[pidx][v] + 1, 0);
            }
        }

        for (int s0 = 1; s0 <= n_sets; s0 += k_batch) {
            int s1 = min(n_sets, s0 + k_batch - 1);
            int cur_sets = s1 - s0 + 1;
            for (int pidx : type_order) {
                const auto& ps = prob.pieces[pidx];
                const auto& vars = variants[pidx];
                int copies = cur_sets * ps.quantity;
                for (int c = 0; c < copies; ++c) {
                    int set_id = s0 + (c / ps.quantity);
                    double best_score = 1e30, best_xm = 1e30;
                    int best_v = -1, best_gx = -1, best_gy = -1;
                    for (int v : allowed[pidx]) {
                        if (max_gx[pidx][v] < 0 || max_gy[pidx][v] < 0) continue;
                        const auto& rv = vars[v];
                        int x_stride = (pw_nom[pidx][v] >= 20) ? 4 : 1;
                        for (int gy = 0; gy <= max_gy[pidx][v]; gy += y_step) {
                            int gx_start = min_x[pidx][v][gy];
                            int gx_limit = max_gx[pidx][v];
                            if (best_v >= 0) gx_limit = min(gx_limit, (int)floor(best_xm - x_weight * pw_nom[pidx][v]));
                            if (gx_start > gx_limit) continue;
                            int found_gx = -1;
                            int gx = gx_start;
                            while (gx <= gx_limit) {
                                if (!collides(board, rv, gx, gy)) {
                                    int b = max(gx_start, gx - x_stride + 1);
                                    while (b < gx && collides(board, rv, b, gy)) b++;
                                    found_gx = b;
                                    break;
                                }
                                gx += x_stride;
                            }
                            if (found_gx < 0 && gx - x_stride < gx_limit) {
                                for (int b = max(gx_start, gx - x_stride + 1); b <= gx_limit; ++b) {
                                    if (!collides(board, rv, b, gy)) { found_gx = b; break; }
                                }
                            }
                            if (found_gx >= 0) {
                                min_x[pidx][v][gy] = found_gx;
                                double xm = (double)found_gx + x_weight * pw_nom[pidx][v];
                                double sc = xm * 10000.0 + (double)gy;
                                if (sc < best_score) {
                                    best_score = sc; best_xm = xm;
                                    best_v = v; best_gx = found_gx; best_gy = gy;
                                }
                            } else {
                                min_x[pidx][v][gy] = gx_limit + 1;
                            }
                        }
                    }
                    if (best_v < 0) return false;
                    stamp(board, vars[best_v], best_gx, best_gy);
                    out_placements.push_back({set_id, pidx, best_v, best_gx * cell, best_gy * cell});
                }
            }
        }
        return true;
    }

    // Try adding +1 extra complete set AFTER Continuous Vector Compaction of an existing solution!
    bool try_compact_and_add_set(int cur_n, vector<Placement>& pls) const {
        vector<Placement> compacted = pls;
        compact_vector(compacted);

        // Re-stamp compacted placements onto a fresh bitboard (using exact cell rounding)
        vector<uint64_t> board((size_t)BGX * BWORDS, 0ULL);
        for (const auto& pl : compacted) {
            const auto& rv = variants[pl.piece_idx][pl.var_idx];
            // Conservative stamp at floor and ceil if fractional, or exact stamp
            int gx0 = (int)floor(pl.x0 / cell);
            int gy0 = (int)floor(pl.y0 / cell);
            int gx1 = (int)ceil(pl.x0 / cell);
            int gy1 = (int)ceil(pl.y0 / cell);
            stamp(board, rv, gx0, gy0);
            if (gx1 != gx0) stamp(board, rv, gx1, gy0);
            if (gy1 != gy0) stamp(board, rv, gx0, gy1);
            if (gx1 != gx0 && gy1 != gy0) stamp(board, rv, gx1, gy1);
        }

        // Now try to pack 1 more complete set (set_id = cur_n + 1), largest pieces first, all cardinal angles unlocked!
        vector<int> type_order(prob.pieces.size());
        for (size_t i = 0; i < prob.pieces.size(); ++i) type_order[i] = (int)i;
        sort(type_order.begin(), type_order.end(), [&](int a, int b) {
            return prob.pieces[a].area > prob.pieces[b].area;
        });

        int new_set_id = cur_n + 1;
        for (int pidx : type_order) {
            const auto& ps = prob.pieces[pidx];
            const auto& vars = variants[pidx];
            int nvars = min((int)vars.size(), 4);
            for (int q = 0; q < ps.quantity; ++q) {
                int best_v = -1, best_gx = -1, best_gy = -1;
                double best_sc = 1e30;
                for (int v = 0; v < nvars; ++v) {
                    const auto& rv = vars[v];
                    int mgx = (int)floor((prob.L - rv.exact_w) / cell);
                    int mgy = (int)floor((prob.W - rv.exact_h) / cell);
                    for (int gy = 0; gy <= mgy; gy += 2) {
                        int lim = (best_v >= 0) ? min(mgx, best_gx) : mgx;
                        for (int gx = 0; gx <= lim; ++gx) {
                            if (!collides(board, rv, gx, gy)) {
                                double sc = gx * 10000.0 + gy;
                                if (sc < best_sc) {
                                    best_sc = sc; best_v = v; best_gx = gx; best_gy = gy;
                                }
                                break;
                            }
                        }
                    }
                }
                if (best_v < 0) return false;
                stamp(board, vars[best_v], best_gx, best_gy);
                compacted.push_back({new_set_id, pidx, best_v, best_gx * cell, best_gy * cell});
            }
        }
        pls = std::move(compacted);
        return true;
    }
};

void write_output(const string& out_path, const Problem& prob, const BitboardSolver& solver,
                  const vector<Placement>& placements) {
    ofstream ofs(out_path);
    ofs << fixed << setprecision(9);
    ofs << "{\"placements\":[\n";
    for (size_t i = 0; i < placements.size(); ++i) {
        const auto& pl = placements[i];
        const auto& ps = prob.pieces[pl.piece_idx];
        const auto& rv = solver.variants[pl.piece_idx][pl.var_idx];
        ofs << "  {\"set_id\":" << pl.set_id << ",\"piece_id\":\"" << ps.id << "\",";
        if (ps.is_circle) {
            ofs << "\"center\":[" << (pl.x0 + rv.shift_x) << "," << (pl.y0 + rv.shift_y) << "]}";
        } else {
            ofs << "\"vertices\":[";
            for (size_t k = 0; k < rv.local_verts.size(); ++k) {
                if (k) ofs << ",";
                ofs << "[" << (pl.x0 + rv.local_verts[k].x) << "," << (pl.y0 + rv.local_verts[k].y) << "]";
            }
            ofs << "]}";
        }
        if (i + 1 < placements.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "]}\n";
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: solver <input.json> <output.json>\n";
        return 1;
    }
    string in_path = argv[1];
    string out_path = argv[2];

    auto t0 = chrono::high_resolution_clock::now();
    Problem prob = parse_problem(in_path);
    int n_upper = (int)floor((double)prob.L * prob.W / prob.set_area);

    // Stage 1: 2.0 mm grid WITH Pairwise Pre-Clustering!
    BitboardSolver solver2(prob, 2.0, true);
    auto t1 = chrono::high_resolution_clock::now();

    int best_n = 0;
    vector<Placement> best_placements;
    vector<Placement> cur_placements;
    string best_tag = "2mm";

    // Binary search with Pairwise Pre-Clustering (use_pairs = true)!
    int lo = 0, hi = n_upper;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (solver2.try_pack(mid, 0, 0, 0.0, 0, 2, true, cur_placements)) {
            lo = mid;
            if (mid > best_n) { best_n = mid; best_placements = cur_placements; best_tag = "2mm+pair"; }
        } else {
            hi = mid - 1;
        }
    }

    struct Strat { int axis_mode; int sort_mode; double xw; int tie; int ys; bool pair; const char* tag; };
    vector<Strat> strats = {
        {1, 0, 0.0, 0, 2, true,  "2mm+pair"},
        {0, 2, 0.0, 0, 2, true,  "2mm+pair"},
        {0, 0, 0.0, 1, 2, true,  "2mm+pair"},
        {0, 0, 0.0, 0, 2, false, "2mm"},
        {1, 0, 0.0, 0, 2, false, "2mm"},
        {2, 0, 0.0, 0, 2, false, "2mm"},
        {5, 0, 0.0, 0, 2, false, "2mm+hull"},
        {4, 0, 0.0, 0, 2, false, "2mm"},
        {0, 2, 0.0, 0, 2, false, "2mm"},
        {3, 0, 0.0, 0, 2, false, "2mm"},
        {0, 0, 0.0, 0, 1, true,  "2mm+pair"},
        {0, 0, 0.0, 0, 1, false, "2mm"},
    };
    for (const auto& st : strats) {
        if (best_n >= n_upper) break;
        while (best_n < n_upper && solver2.try_pack(best_n + 1, st.axis_mode, st.sort_mode, st.xw, st.tie, st.ys, st.pair, cur_placements)) {
            best_n++;
            best_placements = cur_placements;
            best_tag = st.tag;
        }
    }

    // Stage 1b: Interleaved Set-by-Set packing (eliminates inter-type seams!)
    int inter_cfgs[][3] = {{1, 0, 2}, {2, 0, 2}, {3, 0, 2}, {1, 1, 2}, {1, 2, 2}, {2, 3, 2}};
    for (auto& ic : inter_cfgs) {
        if (best_n >= n_upper) break;
        while (best_n < n_upper && solver2.try_pack_interleaved(best_n + 1, ic[0], ic[1], 0.0, ic[2], cur_placements)) {
            best_n++;
            best_placements = cur_placements;
            best_tag = "2mm+inter";
        }
    }

    // Stage 2: Continuous Vector Compaction + Add Set on 2mm solver!
    if (best_n < n_upper && best_n > 0) {
        while (best_n < n_upper && solver2.try_compact_and_add_set(best_n, best_placements)) {
            best_n++;
            best_tag = "2mm+compact";
        }
    }

    // Stage 3: High-density 1.0 mm grid with Pairwise Pre-Clustering + Compaction ONLY if still < n_upper!
    BitboardSolver* fine_ptr = nullptr;
    bool best_from_fine = false;
    if (best_n < n_upper) {
        fine_ptr = new BitboardSolver(prob, 1.0, true);
        vector<Strat> fine_strats = {
            {0, 0, 0.0, 0, 4, true,  "1mm+pair"},
            {1, 0, 0.0, 0, 4, true,  "1mm+pair"},
            {0, 0, 0.0, 0, 4, false, "1mm"},
            {1, 0, 0.0, 0, 4, false, "1mm"},
            {2, 0, 0.0, 0, 4, false, "1mm"},
            {5, 0, 0.0, 0, 4, false, "1mm+hull"},
            {0, 0, 0.0, 0, 2, true,  "1mm+pair"},
        };
        for (const auto& st : fine_strats) {
            if (best_n >= n_upper) break;
            while (best_n < n_upper && fine_ptr->try_pack(best_n + 1, st.axis_mode, st.sort_mode, st.xw, st.tie, st.ys, st.pair, cur_placements)) {
                best_n++;
                best_placements = cur_placements;
                best_from_fine = true;
                best_tag = st.tag;
            }
        }
        int fine_inter[][3] = {{1, 0, 4}, {2, 0, 4}, {1, 3, 4}};
        for (auto& ic : fine_inter) {
            if (best_n >= n_upper) break;
            while (best_n < n_upper && fine_ptr->try_pack_interleaved(best_n + 1, ic[0], ic[1], 0.0, ic[2], cur_placements)) {
                best_n++;
                best_placements = cur_placements;
                best_from_fine = true;
                best_tag = "1mm+inter";
            }
        }
        if (best_from_fine && best_n < n_upper) {
            while (best_n < n_upper && fine_ptr->try_compact_and_add_set(best_n, best_placements)) {
                best_n++;
                best_tag = "1mm+compact";
            }
        }
    }

    if (best_from_fine && fine_ptr) write_output(out_path, prob, *fine_ptr, best_placements);
    else write_output(out_path, prob, solver2, best_placements);
    delete fine_ptr;

    auto t2 = chrono::high_resolution_clock::now();
    double prep_ms = chrono::duration<double, milli>(t1 - t0).count();
    double total_ms = chrono::duration<double, milli>(t2 - t0).count();
    double wa = (double)prob.L * prob.W - best_n * prob.set_area;
    double util = (best_n * prob.set_area) / ((double)prob.L * prob.W) * 100.0;

    cout << "n=" << best_n << "/" << n_upper
         << " | WA=" << fixed << setprecision(2) << wa
         << " | Util=" << setprecision(2) << util << "%"
         << " | prep=" << setprecision(1) << prep_ms << "ms"
         << " | total=" << setprecision(1) << total_ms << "ms"
         << " [" << best_tag << "]\n";
    return 0;
}
