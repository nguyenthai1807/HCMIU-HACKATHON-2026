#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static constexpr double PI = 3.14159265358979323846;
static constexpr double GAP_SAFE = 0.503;
static constexpr double EXACT_GAP = 1.0012; // safe margin above 1.0000 mm (checker eps = 1e-6)
static string G_STOP_FILE;
static chrono::high_resolution_clock::time_point G_LAST_STOP_CHK;
static bool G_STOPPED = false;
static inline bool ext_should_stop() {
    if (G_STOPPED) return true;
    if (G_STOP_FILE.empty()) return false;
    auto now = chrono::high_resolution_clock::now();
    if (chrono::duration<double>(now - G_LAST_STOP_CHK).count() >= 0.04) {
        G_LAST_STOP_CHK = now;
        if (ifstream(G_STOP_FILE).good()) G_STOPPED = true;
    }
    return G_STOPPED;
}

struct Pt { double x, y; };

struct PieceSpec {
    string id;
    int quantity = 1;
    bool is_circle = false;
    double radius = 0.0;
    vector<Pt> orig_verts;
    double area = 0.0;
    double max_dim = 0.0;
    double mabr_angle = 0.0;
};

struct Problem {
    int L = 6000;
    int W = 1500;
    vector<PieceSpec> pieces;
    double set_area = 0.0;
    int total_pcs_per_set = 0;
};

struct JsonParser {
    const string& s;
    size_t pos = 0;
    void skip_ws() { while (pos < s.size() && isspace((unsigned char)s[pos])) pos++; }
    bool consume(char c) { skip_ws(); if (pos < s.size() && s[pos] == c) { pos++; return true; } return false; }
    string parse_string() {
        skip_ws(); if (s[pos] == '"') pos++;
        string res;
        while (pos < s.size() && s[pos] != '"') { if (s[pos] == '\\' && pos + 1 < s.size()) pos++; res.push_back(s[pos++]); }
        if (pos < s.size() && s[pos] == '"') pos++;
        return res;
    }
    double parse_number() {
        skip_ws(); size_t st = pos;
        if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) pos++;
        while (pos < s.size() && (isdigit((unsigned char)s[pos]) || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '-' || s[pos] == '+')) {
            if ((s[pos] == '-' || s[pos] == '+') && pos > st && s[pos - 1] != 'e' && s[pos - 1] != 'E') break;
            pos++;
        }
        return stod(s.substr(st, pos - st));
    }
    void skip_value() {
        skip_ws(); if (pos >= s.size()) return;
        if (s[pos] == '"') { parse_string(); return; }
        if (s[pos] == '{') { pos++; while (!consume('}')) { parse_string(); consume(':'); skip_value(); consume(','); } return; }
        if (s[pos] == '[') { pos++; while (!consume(']')) { skip_value(); consume(','); } return; }
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && !isspace((unsigned char)s[pos])) pos++;
    }
};

double poly_area(const vector<Pt>& pts) {
    double a = 0.0;
    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& p1 = pts[i]; const auto& p2 = pts[(i + 1) % pts.size()];
        a += p1.x * p2.y - p2.x * p1.y;
    }
    return fabs(a) * 0.5;
}

double compute_mabr_angle(const vector<Pt>& pts) {
    if (pts.size() < 3) return 0.0;
    vector<Pt> p = pts;
    sort(p.begin(), p.end(), [](const Pt& a, const Pt& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    auto cross = [](const Pt& o, const Pt& a, const Pt& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
    vector<Pt> h;
    for (const auto& pt : p) { while (h.size() >= 2 && cross(h[h.size() - 2], h.back(), pt) <= 0) h.pop_back(); h.push_back(pt); }
    size_t t = h.size() + 1;
    for (int i = (int)p.size() - 2; i >= 0; --i) { while (h.size() >= t && cross(h[h.size() - 2], h.back(), p[i]) <= 0) h.pop_back(); h.push_back(p[i]); }
    if (h.size() > 1) h.pop_back();
    double best_area = 1e30, best_ang = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        const auto& a = h[i]; const auto& b = h[(i + 1) % h.size()];
        double ang = -atan2(b.y - a.y, b.x - a.x);
        double ca = cos(ang), sa = sin(ang);
        double mnx = 1e30, mxx = -1e30, mny = 1e30, mxy = -1e30;
        for (const auto& v : h) {
            double rx = ca * v.x - sa * v.y, ry = sa * v.x + ca * v.y;
            mnx = min(mnx, rx); mxx = max(mxx, rx); mny = min(mny, ry); mxy = max(mxy, ry);
        }
        double ar = (mxx - mnx) * (mxy - mny);
        if (ar < best_area) { best_area = ar; best_ang = ang; if ((mxy - mny) > (mxx - mnx)) best_ang += PI * 0.5; }
    }
    return best_ang;
}

Problem parse_problem(const string& filename) {
    ifstream ifs(filename); stringstream ss; ss << ifs.rdbuf(); string content = ss.str();
    JsonParser jp{content, 0}; Problem prob;
    jp.consume('{');
    while (!jp.consume('}')) {
        string key = jp.parse_string(); jp.consume(':');
        if (key == "L") prob.L = (int)llround(jp.parse_number());
        else if (key == "W") prob.W = (int)llround(jp.parse_number());
        else if (key == "pieces") {
            jp.consume('[');
            while (!jp.consume(']')) {
                PieceSpec ps; jp.consume('{');
                while (!jp.consume('}')) {
                    string pk = jp.parse_string(); jp.consume(':');
                    if (pk == "id") ps.id = jp.parse_string();
                    else if (pk == "quantity") ps.quantity = (int)llround(jp.parse_number());
                    else if (pk == "radius") { ps.is_circle = true; ps.radius = jp.parse_number(); }
                    else if (pk == "vertices") {
                        jp.consume('[');
                        while (!jp.consume(']')) {
                            jp.consume('['); double x = jp.parse_number(); jp.consume(','); double y = jp.parse_number(); jp.consume(']');
                            ps.orig_verts.push_back({x, y}); jp.consume(',');
                        }
                    } else jp.skip_value();
                    jp.consume(',');
                }
                if (ps.is_circle) { ps.area = PI * ps.radius * ps.radius; ps.max_dim = 2.0 * ps.radius; }
                else {
                    ps.area = poly_area(ps.orig_verts);
                    ps.mabr_angle = compute_mabr_angle(ps.orig_verts);
                    double mnx = 1e30, mxx = -1e30, mny = 1e30, mxy = -1e30;
                    for (auto& v : ps.orig_verts) { mnx = min(mnx, v.x); mxx = max(mxx, v.x); mny = min(mny, v.y); mxy = max(mxy, v.y); }
                    ps.max_dim = max(mxx - mnx, mxy - mny);
                }
                prob.set_area += ps.area * ps.quantity;
                prob.total_pcs_per_set += ps.quantity;
                prob.pieces.push_back(std::move(ps)); jp.consume(',');
            }
        } else jp.skip_value();
        jp.consume(',');
    }
    return prob;
}

// ---------------- Exact Geometry Helpers ----------------
static inline double point_seg_dist_sq(double px, double py, double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
    if (l2 == 0.0) return (px - ax) * (px - ax) + (py - ay) * (py - ay);
    double t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
    double cx = ax + t * dx, cy = ay + t * dy;
    return (px - cx) * (px - cx) + (py - cy) * (py - cy);
}

static inline double point_box_dist_sq(double px, double py, double x0, double y0, double x1, double y1) {
    double dx = (px < x0) ? (x0 - px) : ((px > x1) ? (px - x1) : 0.0);
    double dy = (py < y0) ? (y0 - py) : ((py > y1) ? (py - y1) : 0.0);
    return dx * dx + dy * dy;
}

static inline bool seg_intersects_box(double ax, double ay, double bx, double by, double x0, double y0, double x1, double y1) {
    double dx = bx - ax, dy = by - ay, t0 = 0.0, t1 = 1.0;
    auto clip = [&](double p, double q) -> bool {
        if (fabs(p) < 1e-15) return q >= 0.0;
        double r = q / p;
        if (p < 0.0) { if (r > t1) return false; if (r > t0) t0 = r; }
        else { if (r < t0) return false; if (r < t1) t1 = r; }
        return true;
    };
    return clip(-dx, ax - x0) && clip(dx, x1 - ax) && clip(-dy, ay - y0) && clip(dy, y1 - ay);
}

static inline bool box_seg_within(double x0, double y0, double x1, double y1,
                                  double ax, double ay, double bx, double by, double r, double r2) {
    if (max(ax, bx) < x0 - r || min(ax, bx) > x1 + r || max(ay, by) < y0 - r || min(ay, by) > y1 + r) return false;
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

static inline bool segs_intersect_exact(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) {
    if (max(ax, bx) < min(cx, dx) || max(cx, dx) < min(ax, bx) || max(ay, by) < min(cy, dy) || max(cy, dy) < min(ay, by)) return false;
    double o1 = orient2d(ax, ay, bx, by, cx, cy), o2 = orient2d(ax, ay, bx, by, dx, dy);
    double o3 = orient2d(cx, cy, dx, dy, ax, ay), o4 = orient2d(cx, cy, dx, dy, bx, by);
    return (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0)));
}

static inline bool point_in_poly_world(double px, double py, const vector<Pt>& poly) {
    bool inside = false; int n = (int)poly.size();
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
        if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) inside = !inside;
    }
    return inside;
}

static bool polys_too_close_world(const vector<Pt>& p1, const vector<Pt>& p2, double min_dist) {
    double md2 = min_dist * min_dist;
    int n1 = (int)p1.size(), n2 = (int)p2.size();
    for (int i = 0; i < n1; ++i) {
        double ax = p1[i].x, ay = p1[i].y, bx = p1[(i + 1) % n1].x, by = p1[(i + 1) % n1].y;
        for (int j = 0; j < n2; ++j) {
            double cx = p2[j].x, cy = p2[j].y, dx = p2[(j + 1) % n2].x, dy = p2[(j + 1) % n2].y;
            if (segs_intersect_exact(ax, ay, bx, by, cx, cy, dx, dy)) return true;
            if (point_seg_dist_sq(ax, ay, cx, cy, dx, dy) < md2) return true;
            if (point_seg_dist_sq(cx, cy, ax, ay, bx, by) < md2) return true;
        }
    }
    if (point_in_poly_world(p1[0].x, p1[0].y, p2)) return true;
    if (point_in_poly_world(p2[0].x, p2[0].y, p1)) return true;
    return false;
}

struct ContinuousPlacement {
    int set_id;
    int piece_idx;
    double angle;
    double tx, ty;
    double mnx, mny, mxx, mxy;
    vector<Pt> world_verts;
};

ContinuousPlacement make_cont(const Problem& prob, int set_id, int pidx, double angle, double x0, double y0) {
    ContinuousPlacement cp;
    cp.set_id = set_id; cp.piece_idx = pidx; cp.angle = angle;
    const auto& ps = prob.pieces[pidx];
    if (ps.is_circle) {
        cp.tx = x0 + ps.radius; cp.ty = y0 + ps.radius;
        cp.mnx = x0; cp.mny = y0; cp.mxx = x0 + 2 * ps.radius; cp.mxy = y0 + 2 * ps.radius;
        return cp;
    }
    double ca = cos(angle), sa = sin(angle);
    double rmnx = 1e30, rmxx = -1e30, rmny = 1e30, rmxy = -1e30;
    cp.world_verts.resize(ps.orig_verts.size());
    for (size_t i = 0; i < ps.orig_verts.size(); ++i) {
        double rx = ca * ps.orig_verts[i].x - sa * ps.orig_verts[i].y;
        double ry = sa * ps.orig_verts[i].x + ca * ps.orig_verts[i].y;
        cp.world_verts[i] = {rx, ry};
        rmnx = min(rmnx, rx); rmxx = max(rmxx, rx); rmny = min(rmny, ry); rmxy = max(rmxy, ry);
    }
    double sx = x0 - rmnx, sy = y0 - rmny;
    cp.tx = sx; cp.ty = sy;
    for (auto& v : cp.world_verts) { v.x += sx; v.y += sy; }
    cp.mnx = x0; cp.mny = y0; cp.mxx = x0 + (rmxx - rmnx); cp.mxy = y0 + (rmxy - rmny);
    return cp;
}

void shift_cont(ContinuousPlacement& cp, double dx, double dy) {
    cp.tx += dx; cp.ty += dy; cp.mnx += dx; cp.mxx += dx; cp.mny += dy; cp.mxy += dy;
    for (auto& v : cp.world_verts) { v.x += dx; v.y += dy; }
}

// ---------------- Bitboard + Contact Halo (`contact-blf`) ----------------
struct RotatedVariant {
    double angle = 0.0;
    double exact_w = 0.0, exact_h = 0.0;
    vector<Pt> local_verts;
    int pw = 0, ph = 0, nwords = 0;
    vector<uint64_t> mask;
    vector<uint64_t> halo; // 2-cell dilated outer contact ring for POPCNT contact-blf!
    int mask_pop = 1;
    vector<int> col_order;
};

void build_halo_and_order(RotatedVariant& rv) {
    rv.halo.assign((size_t)rv.pw * rv.nwords, 0ULL);
    rv.mask_pop = 0;
    // Dilate mask by +-2 columns and +-2 rows to build outer contact halo
    for (int c = 0; c < rv.pw; ++c) {
        for (int w = 0; w < rv.nwords; ++w) {
            uint64_t m = rv.mask[(size_t)c * rv.nwords + w];
            if (!m) continue;
            rv.mask_pop += __builtin_popcountll(m);
            uint64_t v_dil = m | (m << 1) | (m << 2) | (m >> 1) | (m >> 2);
            uint64_t carry_up = (m >> 62);
            uint64_t carry_dn = (m << 62);
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= rv.pw) continue;
                rv.halo[(size_t)nc * rv.nwords + w] |= v_dil;
                if (carry_up && w + 1 < rv.nwords) rv.halo[(size_t)nc * rv.nwords + w + 1] |= carry_up;
                if (carry_dn && w > 0) rv.halo[(size_t)nc * rv.nwords + w - 1] |= carry_dn;
            }
        }
    }
    for (size_t i = 0; i < rv.halo.size(); ++i) rv.halo[i] &= ~rv.mask[i];

    vector<int> non_empty;
    for (int c = 0; c < rv.pw; ++c) {
        uint64_t any = 0;
        for (int w = 0; w < rv.nwords; ++w) any |= rv.mask[(size_t)c * rv.nwords + w];
        if (any) non_empty.push_back(c);
    }
    vector<bool> used(rv.pw, false);
    auto add_col = [&](int c) { if (c >= 0 && c < rv.pw && !used[c]) { rv.col_order.push_back(c); used[c] = true; } };
    if (!non_empty.empty()) {
        add_col(non_empty[non_empty.size() / 2]);
        add_col(non_empty[0]); add_col(non_empty.back());
        add_col(non_empty[non_empty.size() / 4]); add_col(non_empty[(non_empty.size() * 3) / 4]);
        for (int c : non_empty) add_col(c);
    }
}

RotatedVariant build_variant(const PieceSpec& ps, double angle, double cell) {
    RotatedVariant rv;
    rv.angle = angle;
    double ca = cos(angle), sa = sin(angle);
    if (ps.is_circle) { rv.exact_w = 2.0 * ps.radius; rv.exact_h = 2.0 * ps.radius; }
    else {
        double mnx = 1e30, mxx = -1e30, mny = 1e30, mxy = -1e30;
        rv.local_verts.resize(ps.orig_verts.size());
        for (size_t i = 0; i < ps.orig_verts.size(); ++i) {
            double rx = ca * ps.orig_verts[i].x - sa * ps.orig_verts[i].y;
            double ry = sa * ps.orig_verts[i].x + ca * ps.orig_verts[i].y;
            rv.local_verts[i] = {rx, ry};
            mnx = min(mnx, rx); mxx = max(mxx, rx); mny = min(mny, ry); mxy = max(mxy, ry);
        }
        rv.exact_w = mxx - mnx; rv.exact_h = mxy - mny;
        for (auto& v : rv.local_verts) { v.x -= mnx; v.y -= mny; }
    }
    int pad = (int)ceil(GAP_SAFE / cell) + 2; // +2 for 2-cell contact halo
    rv.pw = (int)ceil(rv.exact_w / cell) + 2 * pad;
    rv.ph = (int)ceil(rv.exact_h / cell) + 2 * pad;
    rv.nwords = (rv.ph + 63) / 64;
    rv.mask.assign((size_t)rv.pw * rv.nwords, 0ULL);

    auto set_bit = [&](int c, int r) {
        if (c >= 0 && c < rv.pw && r >= 0 && r < rv.ph)
            rv.mask[(size_t)c * rv.nwords + (r >> 6)] |= (1ULL << (r & 63));
    };

    double r_safe = GAP_SAFE, r_safe_sq = r_safe * r_safe;
    if (ps.is_circle) {
        double cx = ps.radius, cy = ps.radius, rad_sq = (ps.radius + r_safe) * (ps.radius + r_safe);
        for (int c = 0; c < rv.pw; ++c) {
            double x0 = (c - pad) * cell, x1 = x0 + cell;
            for (int r = 0; r < rv.ph; ++r) {
                double y0 = (r - pad) * cell, y1 = y0 + cell;
                if (point_box_dist_sq(cx, cy, x0, y0, x1, y1) <= rad_sq) set_bit(c, r);
            }
        }
    } else {
        const auto& V = rv.local_verts; int n = (int)V.size();
        vector<double> xs; xs.reserve(32);
        for (int r = 0; r < rv.ph; ++r) {
            double wy = (r - pad + 0.5) * cell; xs.clear();
            for (int i = 0; i < n; ++i) {
                const Pt& a = V[i]; const Pt& b = V[(i + 1) % n];
                if ((a.y <= wy && b.y > wy) || (b.y <= wy && a.y > wy))
                    xs.push_back(a.x + (wy - a.y) * (b.x - a.x) / (b.y - a.y));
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
        int mc = (int)ceil(r_safe / cell) + 1;
        for (int i = 0; i < n; ++i) {
            const Pt& a = V[i]; const Pt& b = V[(i + 1) % n];
            int c0 = max(0, (int)floor(min(a.x, b.x) / cell) + pad - mc);
            int c1 = min(rv.pw - 1, (int)ceil(max(a.x, b.x) / cell) + pad + mc);
            int r0 = max(0, (int)floor(min(a.y, b.y) / cell) + pad - mc);
            int r1 = min(rv.ph - 1, (int)ceil(max(a.y, b.y) / cell) + pad + mc);
            for (int c = c0; c <= c1; ++c) {
                double x0 = (c - pad) * cell, x1 = x0 + cell;
                for (int r = r0; r <= r1; ++r) {
                    if (rv.mask[(size_t)c * rv.nwords + (r >> 6)] & (1ULL << (r & 63))) continue;
                    double y0 = (r - pad) * cell, y1 = y0 + cell;
                    if (box_seg_within(x0, y0, x1, y1, a.x, a.y, b.x, b.y, r_safe, r_safe_sq)) set_bit(c, r);
                }
            }
        }
    }
    build_halo_and_order(rv);
    return rv;
}

static bool masks_overlap_offset(const RotatedVariant& a, const RotatedVariant& b, int dx, int dy) {
    for (int cb : b.col_order) {
        int ca = cb + dx;
        if (ca < 0 || ca >= a.pw) continue;
        const uint64_t* ma = a.mask.data() + (size_t)ca * a.nwords;
        const uint64_t* mb = b.mask.data() + (size_t)cb * b.nwords;
        for (int wb = 0; wb < b.nwords; ++wb) {
            uint64_t m = mb[wb]; if (!m) continue;
            int bit_pos = (wb << 6) + dy;
            if (bit_pos >= 0) {
                int wa = bit_pos >> 6, sh = bit_pos & 63;
                if (wa < a.nwords && (ma[wa] & (m << sh))) return true;
                if (sh > 0 && wa + 1 < a.nwords && (ma[wa + 1] & (m >> (64 - sh)))) return true;
            } else {
                int sr = -bit_pos;
                if (sr < 64 && 0 < a.nwords && (ma[0] & (m >> sr))) return true;
            }
        }
    }
    return false;
}

struct PairCluster {
    bool valid = false;
    int p1 = 0, p2 = 0;
    int var1 = 0, var2 = 1;
    double off1_x = 0.0, off1_y = 0.0, off2_x = 0.0, off2_y = 0.0;
    double fill_ratio = 0.0;
    RotatedVariant combined;
};

PairCluster build_generic_pair(int p1, int p2, double area1, double area2,
                               const RotatedVariant& a, const RotatedVariant& b,
                               int v1, int v2, double cell, double max_W) {
    PairCluster pc;
    int bw_a = (int)ceil(a.exact_w / cell), bh_a = (int)ceil(a.exact_h / cell);
    int bw_b = (int)ceil(b.exact_w / cell), bh_b = (int)ceil(b.exact_h / cell);

    double best_area = 1e30; int best_dx = 0, best_dy = 0; bool found = false;
    int step = (cell <= 1.2) ? 4 : 2;
    for (int dy = -bh_b; dy <= bh_a; dy += step) {
        double y_min = min(0.0, dy * cell), y_max = max(a.exact_h, dy * cell + b.exact_h);
        if (y_max - y_min > max_W) continue;
        for (int dx = -bw_b; dx <= bw_a; dx += step) {
            double x_min = min(0.0, dx * cell), x_max = max(a.exact_w, dx * cell + b.exact_w);
            double ar = (x_max - x_min) * (y_max - y_min);
            if (ar >= best_area) continue;
            if (!masks_overlap_offset(a, b, dx, dy)) { best_area = ar; best_dx = dx; best_dy = dy; found = true; }
        }
    }
    if (!found) return pc;
    int cdx = best_dx, cdy = best_dy;
    for (int dy = cdy - step; dy <= cdy + step; ++dy) {
        double y_min = min(0.0, dy * cell), y_max = max(a.exact_h, dy * cell + b.exact_h);
        if (y_max - y_min > max_W) continue;
        for (int dx = cdx - step; dx <= cdx + step; ++dx) {
            double x_min = min(0.0, dx * cell), x_max = max(a.exact_w, dx * cell + b.exact_w);
            double ar = (x_max - x_min) * (y_max - y_min);
            if (ar >= best_area) continue;
            if (!masks_overlap_offset(a, b, dx, dy)) { best_area = ar; best_dx = dx; best_dy = dy; }
        }
    }
    double pair_fill = (area1 + area2) / best_area;
    int min_gx = min(0, best_dx), min_gy = min(0, best_dy);
    int sh1_x = -min_gx, sh1_y = -min_gy, sh2_x = best_dx - min_gx, sh2_y = best_dy - min_gy;

    pc.valid = true; pc.p1 = p1; pc.p2 = p2; pc.var1 = v1; pc.var2 = v2;
    pc.off1_x = sh1_x * cell; pc.off1_y = sh1_y * cell;
    pc.off2_x = sh2_x * cell; pc.off2_y = sh2_y * cell;
    pc.fill_ratio = pair_fill;

    auto& comb = pc.combined;
    comb.exact_w = max(pc.off1_x + a.exact_w, pc.off2_x + b.exact_w);
    comb.exact_h = max(pc.off1_y + a.exact_h, pc.off2_y + b.exact_h);
    comb.pw = max(sh1_x + a.pw, sh2_x + b.pw); comb.ph = max(sh1_y + a.ph, sh2_y + b.ph);
    comb.nwords = (comb.ph + 63) / 64;
    comb.mask.assign((size_t)comb.pw * comb.nwords, 0ULL);

    auto or_into = [&](const RotatedVariant& src, int ox, int oy) {
        int wo = oy >> 6, bo = oy & 63, rs = 64 - bo;
        for (int c = 0; c < src.pw; ++c) {
            const uint64_t* sm = src.mask.data() + (size_t)c * src.nwords;
            uint64_t* dm = comb.mask.data() + (size_t)(c + ox) * comb.nwords + wo;
            for (int w = 0; w < src.nwords; ++w) {
                uint64_t m = sm[w]; if (!m) continue;
                dm[w] |= (m << bo);
                if (bo > 0 && wo + w + 1 < comb.nwords) dm[w + 1] |= (m >> rs);
            }
        }
    };
    or_into(a, sh1_x, sh1_y); or_into(b, sh2_x, sh2_y);
    build_halo_and_order(comb);
    return pc;
}

// ---------------- V10 Engine: Pairwise + Contact-BLF (POPCNT) + Compact4 (Diagonal Ramp) ----------------
struct OptP4Engine {
    const Problem& prob;
    double cell;
    int pad, GX, GY, BGX, BGY, BWORDS;
    int n_angles;
    vector<vector<RotatedVariant>> variants;
    vector<vector<PairCluster>> same_pairs;
    vector<PairCluster> cross_pairs;
    double max_piece_area = 0.0;

    OptP4Engine(const Problem& p, double cell_mm = 1.5, int num_angles = 24)
        : prob(p), cell(cell_mm), n_angles(num_angles) {
        pad = (int)ceil(GAP_SAFE / cell) + 2;
        GX = (int)floor(prob.L / cell);
        GY = (int)floor(prob.W / cell);
        BGX = GX + 2 * pad + 2;
        BGY = GY + 2 * pad + 2;
        BWORDS = (BGY + 63) / 64 + 1;

        int ntypes = (int)prob.pieces.size();
        variants.resize(ntypes);
        same_pairs.resize(ntypes);
        for (const auto& ps : prob.pieces) max_piece_area = max(max_piece_area, ps.area);

        int half = n_angles / 2;
        for (int i = 0; i < ntypes; ++i) {
            const auto& ps = prob.pieces[i];
            if (ps.is_circle) {
                variants[i].push_back(build_variant(ps, 0.0, cell));
            } else {
                for (int k = 0; k < n_angles; ++k) {
                    double a = ps.mabr_angle + (2.0 * PI * k) / n_angles;
                    variants[i].push_back(build_variant(ps, a, cell));
                }
                if (ps.area >= 0.12 * max_piece_area) {
                    vector<PairCluster> cands;
                    for (int k = 0; k < half; k += 2) {
                        auto pc = build_generic_pair(i, i, ps.area, ps.area, variants[i][k], variants[i][k + half], k, k + half, cell, prob.W);
                        if (pc.valid) cands.push_back(std::move(pc));
                    }
                    sort(cands.begin(), cands.end(), [](const PairCluster& a, const PairCluster& b) { return a.fill_ratio > b.fill_ratio; });
                    for (size_t k = 0; k < min<size_t>(5, cands.size()); ++k) same_pairs[i].push_back(std::move(cands[k]));
                }
            }
        }

        vector<int> large_types;
        for (int i = 0; i < ntypes; ++i)
            if (!prob.pieces[i].is_circle && prob.pieces[i].area >= 0.25 * max_piece_area)
                large_types.push_back(i);

        int q = n_angles / 4;
        int cardinal[4] = {0, half, q, q + half};
        for (size_t a = 0; a < large_types.size(); ++a) {
            for (size_t b = a + 1; b < large_types.size(); ++b) {
                int i = large_types[a], j = large_types[b];
                double base_fill = 0.5 * (prob.pieces[i].area / (variants[i][0].exact_w * variants[i][0].exact_h) +
                                          prob.pieces[j].area / (variants[j][0].exact_w * variants[j][0].exact_h));
                PairCluster best_cp;
                for (int c1 = 0; c1 < 2; ++c1) {
                    int v1 = cardinal[c1 * 2];
                    for (int c2 = 0; c2 < 2; ++c2) {
                        int v2 = cardinal[c1 * 2 + c2];
                        auto pc = build_generic_pair(i, j, prob.pieces[i].area, prob.pieces[j].area,
                                                     variants[i][v1], variants[j][v2], v1, v2, cell, prob.W);
                        if (pc.valid && pc.fill_ratio > best_cp.fill_ratio) best_cp = std::move(pc);
                    }
                }
                if (best_cp.valid && best_cp.fill_ratio > base_fill * 1.06) cross_pairs.push_back(std::move(best_cp));
            }
        }
        sort(cross_pairs.begin(), cross_pairs.end(), [](const PairCluster& a, const PairCluster& b) { return a.fill_ratio > b.fill_ratio; });
    }

    inline bool collides(const vector<uint64_t>& board, const RotatedVariant& rv, int gx, int gy) const {
        int wo = gy >> 6, bo = gy & 63, nw = rv.nwords;
        const uint64_t* mdata = rv.mask.data();
        const uint64_t* bdata = board.data();
        if (bo == 0) {
            for (int c : rv.col_order) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                const uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + wo;
                for (int w = 0; w < nw; ++w) if (mc[w] & bc[w]) return true;
            }
        } else {
            int rs = 64 - bo;
            for (int c : rv.col_order) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                const uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + wo;
                for (int w = 0; w < nw; ++w) {
                    uint64_t m = mc[w]; if (!m) continue;
                    if ((bc[w] & (m << bo)) || (bc[w + 1] & (m >> rs))) return true;
                }
            }
        }
        return false;
    }

    // POPCNT Contact Score (`contact-blf`!): counts touching bits between piece's outer halo and already-occupied board + walls!
    inline int contact_bits(const vector<uint64_t>& board, const RotatedVariant& rv, int gx, int gy, int max_gy) const {
        int wo = gy >> 6, bo = gy & 63, nw = rv.nwords;
        const uint64_t* hdata = rv.halo.data();
        const uint64_t* bdata = board.data();
        int hits = 0;
        if (bo == 0) {
            for (int c = 0; c < rv.pw; c += 2) {
                const uint64_t* hc = hdata + (size_t)c * nw;
                const uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + wo;
                for (int w = 0; w < nw; ++w) hits += __builtin_popcountll(hc[w] & bc[w]);
            }
        } else {
            int rs = 64 - bo;
            for (int c = 0; c < rv.pw; c += 2) {
                const uint64_t* hc = hdata + (size_t)c * nw;
                const uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + wo;
                for (int w = 0; w < nw; ++w) {
                    uint64_t h = hc[w]; if (!h) continue;
                    hits += __builtin_popcountll(bc[w] & (h << bo));
                    hits += __builtin_popcountll(bc[w + 1] & (h >> rs));
                }
            }
        }
        // Wall-touch bonus (hugging bottom y=0, top y=W, or left x=0 keeps open corridors clean!)
        if (gx <= 1) hits += rv.ph / 3;
        if (gy <= 1 || gy >= max_gy - 1) hits += rv.pw / 3;
        return hits;
    }

    inline void stamp(vector<uint64_t>& board, const RotatedVariant& rv, int gx, int gy) const {
        int wo = gy >> 6, bo = gy & 63, nw = rv.nwords;
        const uint64_t* mdata = rv.mask.data();
        uint64_t* bdata = board.data();
        if (bo == 0) {
            for (int c = 0; c < rv.pw; ++c) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + wo;
                for (int w = 0; w < nw; ++w) bc[w] |= mc[w];
            }
        } else {
            int rs = 64 - bo;
            for (int c = 0; c < rv.pw; ++c) {
                const uint64_t* mc = mdata + (size_t)c * nw;
                uint64_t* bc = bdata + (size_t)(gx + c) * BWORDS + wo;
                for (int w = 0; w < nw; ++w) {
                    uint64_t m = mc[w]; if (!m) continue;
                    bc[w] |= (m << bo); bc[w + 1] |= (m >> rs);
                }
            }
        }
    }

    void rasterize_cont_to_board(vector<uint64_t>& board, const ContinuousPlacement& cp) const {
        const auto& ps = prob.pieces[cp.piece_idx];
        auto set_bit = [&](int gx, int gy) {
            int c = gx + pad, r = gy + pad;
            if (c >= 0 && c < BGX && r >= 0 && r < BGY)
                board[(size_t)c * BWORDS + (r >> 6)] |= (1ULL << (r & 63));
        };
        double r_safe = GAP_SAFE, r_safe_sq = r_safe * r_safe;
        if (ps.is_circle) return;
        const auto& V = cp.world_verts; int n = (int)V.size();
        int r_min = max(-pad, (int)floor(cp.mny / cell) - 1);
        int r_max = min(GY + pad, (int)ceil(cp.mxy / cell) + 1);
        vector<double> xs; xs.reserve(32);
        for (int gy = r_min; gy <= r_max; ++gy) {
            double wy = (gy + 0.5) * cell; xs.clear();
            for (int i = 0; i < n; ++i) {
                const Pt& a = V[i]; const Pt& b = V[(i + 1) % n];
                if ((a.y <= wy && b.y > wy) || (b.y <= wy && a.y > wy))
                    xs.push_back(a.x + (wy - a.y) * (b.x - a.x) / (b.y - a.y));
            }
            sort(xs.begin(), xs.end());
            for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                int c0 = max(-pad, (int)floor(xs[k] / cell));
                int c1 = min(GX + pad, (int)ceil(xs[k + 1] / cell));
                for (int gx = c0; gx <= c1; ++gx) {
                    double wx = (gx + 0.5) * cell;
                    if (wx >= xs[k] && wx <= xs[k + 1]) set_bit(gx, gy);
                }
            }
        }
        int mc = (int)ceil(r_safe / cell) + 1;
        for (int i = 0; i < n; ++i) {
            const Pt& a = V[i]; const Pt& b = V[(i + 1) % n];
            int c0 = max(-pad, (int)floor(min(a.x, b.x) / cell) - mc);
            int c1 = min(GX + pad, (int)ceil(max(a.x, b.x) / cell) + mc);
            int r0 = max(-pad, (int)floor(min(a.y, b.y) / cell) - mc);
            int r1 = min(GY + pad, (int)ceil(max(a.y, b.y) / cell) + mc);
            for (int gx = c0; gx <= c1; ++gx) {
                double x0 = gx * cell, x1 = x0 + cell;
                for (int gy = r0; gy <= r1; ++gy) {
                    int c = gx + pad, r = gy + pad;
                    if (c < 0 || c >= BGX || r < 0 || r >= BGY) continue;
                    if (board[(size_t)c * BWORDS + (r >> 6)] & (1ULL << (r & 63))) continue;
                    double y0 = gy * cell, y1 = y0 + cell;
                    if (box_seg_within(x0, y0, x1, y1, a.x, a.y, b.x, b.y, r_safe, r_safe_sq)) set_bit(gx, gy);
                }
            }
        }
    }

    // Contact-BLF placement of PairCluster copies!
    void place_cluster_contact(vector<uint64_t>& board, const PairCluster& pc, int n_copies,
                               vector<int>& placed_cnt, double contact_w, int y_step,
                               vector<ContinuousPlacement>& out_pls) const {
        const auto& rv = pc.combined;
        int mgx = (int)floor((prob.L - rv.exact_w) / cell);
        int mgy = (int)floor((prob.W - rv.exact_h) / cell);
        if (mgx < 0 || mgy < 0) return;
        vector<int> min_x(mgy + 1, 0);
        int x_stride = (rv.pw >= 20) ? 4 : 2;
        int band = (contact_w > 0.0) ? (int)ceil(22.0 / cell) : 0;

        for (int k = 0; k < n_copies; ++k) {
            int global_min_gx = mgx + 1;
            struct Cand { int gx, gy; };
            vector<Cand> cands;
            cands.reserve(mgy / y_step + 2);

            for (int gy = 0; gy <= mgy; gy += y_step) {
                int gx_s = min_x[gy];
                int gx_lim = min(mgx, global_min_gx + band);
                if (gx_s > gx_lim) continue;
                int fgx = -1, gx = gx_s;
                while (gx <= gx_lim) {
                    if (!collides(board, rv, gx, gy)) {
                        int b = max(gx_s, gx - x_stride + 1);
                        while (b < gx && collides(board, rv, b, gy)) b++;
                        fgx = b; break;
                    }
                    gx += x_stride;
                }
                if (fgx < 0 && gx - x_stride < gx_lim) {
                    for (int b = max(gx_s, gx - x_stride + 1); b <= gx_lim; ++b)
                        if (!collides(board, rv, b, gy)) { fgx = b; break; }
                }
                if (fgx >= 0) {
                    min_x[gy] = fgx;
                    if (fgx < global_min_gx) global_min_gx = fgx;
                    cands.push_back({fgx, gy});
                } else min_x[gy] = gx_lim + 1;
            }
            if (cands.empty()) break;

            double best_sc = 1e30;
            int best_gx = -1, best_gy = -1;
            for (const auto& cd : cands) {
                if (cd.gx > global_min_gx + band) continue;
                int cbits = (contact_w > 0.0) ? contact_bits(board, rv, cd.gx, cd.gy, mgy) : 0;
                double sc = cd.gx * cell - contact_w * cbits + 0.001 * min(cd.gy, mgy - cd.gy);
                if (sc < best_sc) { best_sc = sc; best_gx = cd.gx; best_gy = cd.gy; }
            }
            stamp(board, rv, best_gx, best_gy);
            int s1 = (placed_cnt[pc.p1] / prob.pieces[pc.p1].quantity) + 1;
            out_pls.push_back(make_cont(prob, s1, pc.p1, variants[pc.p1][pc.var1].angle, best_gx * cell + pc.off1_x, best_gy * cell + pc.off1_y));
            placed_cnt[pc.p1]++;
            int s2 = (placed_cnt[pc.p2] / prob.pieces[pc.p2].quantity) + 1;
            out_pls.push_back(make_cont(prob, s2, pc.p2, variants[pc.p2][pc.var2].angle, best_gx * cell + pc.off2_x, best_gy * cell + pc.off2_y));
            placed_cnt[pc.p2]++;
        }
    }

    int try_pack_contact(int n_sets, const vector<int>& type_order, const vector<int>& pair_choice,
                         bool use_cross, double contact_w, int y_step,
                         vector<ContinuousPlacement>& out_pls, int& failed_pidx) const {
        vector<uint64_t> board((size_t)BGX * BWORDS, 0ULL);
        out_pls.clear();
        out_pls.reserve((size_t)n_sets * prob.total_pcs_per_set);
        failed_pidx = -1;

        int ntypes = (int)prob.pieces.size();
        vector<int> placed_cnt(ntypes, 0);

        if (use_cross && !cross_pairs.empty()) {
            vector<bool> used_type(ntypes, false);
            for (const auto& cp : cross_pairs) {
                if (used_type[cp.p1] || used_type[cp.p2]) continue;
                int np = min(n_sets * prob.pieces[cp.p1].quantity - placed_cnt[cp.p1],
                             n_sets * prob.pieces[cp.p2].quantity - placed_cnt[cp.p2]);
                if (np >= 2) {
                    place_cluster_contact(board, cp, np, placed_cnt, contact_w, y_step, out_pls);
                    used_type[cp.p1] = used_type[cp.p2] = true;
                }
            }
        }

        int unplaced = 0;
        int band = (contact_w > 0.0) ? (int)ceil(20.0 / cell) : 0;

        for (int pidx : type_order) {
            const auto& ps = prob.pieces[pidx];
            const auto& vars = variants[pidx];
            int total_copies = n_sets * ps.quantity;
            int rem = total_copies - placed_cnt[pidx];
            if (rem <= 0) continue;

            int pchoice = pair_choice[pidx];
            if (pchoice >= 0 && pchoice < (int)same_pairs[pidx].size() && rem >= 2) {
                place_cluster_contact(board, same_pairs[pidx][pchoice], rem / 2, placed_cnt, contact_w, y_step, out_pls);
            }
            if (placed_cnt[pidx] >= total_copies) continue;

            vector<int> allowed;
            if (ps.is_circle || vars.size() == 1) allowed = {0};
            else if (ps.area < 0.28 * max_piece_area) {
                for (int v = 0; v < (int)vars.size(); v += 2) allowed.push_back(v); // 12 angles!
            } else {
                int q = n_angles / 4;
                allowed = {0, n_angles / 2, q, q + n_angles / 2};
                for (const auto& sp : same_pairs[pidx]) {
                    if (find(allowed.begin(), allowed.end(), sp.var1) == allowed.end()) {
                        allowed.push_back(sp.var1); allowed.push_back(sp.var2);
                    }
                    if (allowed.size() >= 8) break;
                }
            }

            int nvars = (int)vars.size();
            vector<int> max_gx(nvars, -1), max_gy(nvars, -1);
            vector<vector<int>> min_x(nvars);
            for (int v : allowed) {
                max_gx[v] = (int)floor((prob.L - vars[v].exact_w) / cell);
                max_gy[v] = (int)floor((prob.W - vars[v].exact_h) / cell);
                if (max_gy[v] >= 0) min_x[v].assign(max_gy[v] + 1, 0);
            }

            for (int copy = placed_cnt[pidx]; copy < total_copies; ++copy) {
                if ((copy & 15) == 0 && ext_should_stop()) return total_copies;
                int set_id = (copy / ps.quantity) + 1;
                int global_min_gx = GX + 100;
                struct VCand { int v, gx, gy; };
                vector<VCand> cands;
                cands.reserve(allowed.size() * (GY / y_step + 2));

                for (int v : allowed) {
                    if (max_gx[v] < 0 || max_gy[v] < 0) continue;
                    const auto& rv = vars[v];
                    int x_stride = (rv.pw >= 20) ? 4 : 2;
                    for (int gy = 0; gy <= max_gy[v]; gy += y_step) {
                        int gx_s = min_x[v][gy];
                        int gx_lim = min(max_gx[v], global_min_gx + band);
                        if (gx_s > gx_lim) continue;
                        int fgx = -1, gx = gx_s;
                        while (gx <= gx_lim) {
                            if (!collides(board, rv, gx, gy)) {
                                int b = max(gx_s, gx - x_stride + 1);
                                while (b < gx && collides(board, rv, b, gy)) b++;
                                fgx = b; break;
                            }
                            gx += x_stride;
                        }
                        if (fgx < 0 && gx - x_stride < gx_lim) {
                            for (int b = max(gx_s, gx - x_stride + 1); b <= gx_lim; ++b)
                                if (!collides(board, rv, b, gy)) { fgx = b; break; }
                        }
                        if (fgx >= 0) {
                            min_x[v][gy] = fgx;
                            if (fgx < global_min_gx) global_min_gx = fgx;
                            cands.push_back({v, fgx, gy});
                        } else min_x[v][gy] = gx_lim + 1;
                    }
                }

                int best_v = -1, best_gx = -1, best_gy = -1;
                double best_sc = 1e30;
                for (const auto& cd : cands) {
                    if (cd.gx > global_min_gx + band) continue;
                    int cbits = (contact_w > 0.0) ? contact_bits(board, vars[cd.v], cd.gx, cd.gy, max_gy[cd.v]) : 0;
                    double sc = cd.gx * cell - contact_w * cbits + 0.001 * min(cd.gy, max_gy[cd.v] - cd.gy);
                    if (sc < best_sc) { best_sc = sc; best_v = cd.v; best_gx = cd.gx; best_gy = cd.gy; }
                }

                if (best_v < 0) {
                    if (failed_pidx < 0) failed_pidx = pidx;
                    unplaced += (total_copies - copy);
                    if (unplaced > 16) return unplaced;
                    break;
                }
                stamp(board, vars[best_v], best_gx, best_gy);
                out_pls.push_back(make_cont(prob, set_id, pidx, vars[best_v].angle, best_gx * cell, best_gy * cell));
                placed_cnt[pidx]++;
            }
        }
        return unplaced;
    }

    // COMPACT4: Multi-Directional + Diagonal Ramp Sliding (-x, diag down-left, diag up-left, wall-split +-y) + Micro-Rotation!
    bool compact4_and_repair(vector<ContinuousPlacement>& pls, const vector<pair<int, int>>& missing) const {
        vector<int> order(pls.size());
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](int a, int b) { return pls[a].mnx < pls[b].mnx; });

        auto valid_at = [&](int ignore_idx, const ContinuousPlacement& cand) -> bool {
            if (cand.mnx < 0.0 || cand.mny < 0.0 || cand.mxx > prob.L || cand.mxy > prob.W) return false;
            const auto& ps1 = prob.pieces[cand.piece_idx];
            for (size_t j = 0; j < pls.size(); ++j) {
                if ((int)j == ignore_idx) continue;
                const auto& o = pls[j];
                if (cand.mxx + EXACT_GAP < o.mnx || o.mxx + EXACT_GAP < cand.mnx ||
                    cand.mxy + EXACT_GAP < o.mny || o.mxy + EXACT_GAP < cand.mny) continue;
                const auto& ps2 = prob.pieces[o.piece_idx];
                if (!ps1.is_circle && !ps2.is_circle) {
                    if (polys_too_close_world(cand.world_verts, o.world_verts, EXACT_GAP)) return false;
                } else return false;
            }
            return true;
        };

        auto slide_dir = [&](int idx, double ux, double uy, double max_step) {
            if (max_step <= 0.05) return;
            double lo = 0.0, hi = max_step;
            ContinuousPlacement tmp = pls[idx];
            shift_cont(tmp, ux * hi, uy * hi);
            if (valid_at(idx, tmp)) {
                lo = hi;
            } else {
                for (int it = 0; it < 9; ++it) {
                    double mid = 0.5 * (lo + hi);
                    tmp = pls[idx]; shift_cont(tmp, ux * mid, uy * mid);
                    if (valid_at(idx, tmp)) lo = mid; else hi = mid;
                }
            }
            if (lo > 0.02) shift_cont(pls[idx], ux * lo, uy * lo);
        };

        const double d_angs[4] = {-0.03, 0.03, -0.065, 0.065};
        for (int pass = 0; pass < 3; ++pass) {
            if (ext_should_stop()) return false;
            for (int idx : order) {
                if ((idx & 31) == 0 && ext_should_stop()) return false;
                if (prob.pieces[pls[idx].piece_idx].is_circle) continue;
                // 1. Pure Left (-1, 0)
                slide_dir(idx, -1.0, 0.0, min(pls[idx].mnx, 100.0));
                // 2. Diagonal Down-Left & Up-Left (glides past slanted edges!)
                slide_dir(idx, -0.8944, -0.4472, min(pls[idx].mnx / 0.9, min(pls[idx].mny / 0.45, 35.0)));
                slide_dir(idx, -0.8944, +0.4472, min(pls[idx].mnx / 0.9, min((prob.W - pls[idx].mxy) / 0.45, 35.0)));
                // 3. Wall-Split Gravity: bottom half slides DOWN (-y), top half slides UP (+y) to open center corridor!
                double cy = 0.5 * (pls[idx].mny + pls[idx].mxy);
                if (cy < 0.5 * prob.W) slide_dir(idx, 0.0, -1.0, min(pls[idx].mny, 25.0));
                else slide_dir(idx, 0.0, +1.0, min(prob.W - pls[idx].mxy, 25.0));
                // 4. Micro-rotation + Pure Left again
                if (pass == 1 && pls[idx].mnx > 4.0) {
                    double best_x = pls[idx].mnx;
                    ContinuousPlacement best_cp = pls[idx];
                    for (double da : d_angs) {
                        ContinuousPlacement rot = make_cont(prob, pls[idx].set_id, pls[idx].piece_idx,
                                                            pls[idx].angle + da, max(0.0, pls[idx].mnx - 5.0), pls[idx].mny);
                        if (valid_at(idx, rot) && rot.mnx < best_x - 0.4) { best_x = rot.mnx; best_cp = std::move(rot); }
                    }
                    if (best_x < pls[idx].mnx - 0.4) pls[idx] = std::move(best_cp);
                }
                slide_dir(idx, -1.0, 0.0, min(pls[idx].mnx, 30.0));
            }
        }

        // Re-rasterize compacted layout & fill missing pieces across all 24 angles with Contact-BLF!
        vector<uint64_t> board((size_t)BGX * BWORDS, 0ULL);
        for (const auto& cp : pls) rasterize_cont_to_board(board, cp);

        vector<pair<int, int>> miss = missing;
        sort(miss.begin(), miss.end(), [&](const pair<int, int>& a, const pair<int, int>& b) {
            return prob.pieces[a.second].area > prob.pieces[b.second].area;
        });

        for (auto& mp : miss) {
            int set_id = mp.first, pidx = mp.second;
            const auto& vars = variants[pidx];
            int best_v = -1, best_gx = -1, best_gy = -1;
            for (int v = 0; v < (int)vars.size(); ++v) {
                const auto& rv = vars[v];
                int mgx = (int)floor((prob.L - rv.exact_w) / cell);
                int mgy = (int)floor((prob.W - rv.exact_h) / cell);
                if (mgx < 0 || mgy < 0) continue;
                int x_stride = (rv.pw >= 20) ? 4 : 1;
                for (int gy = 0; gy <= mgy; gy += 2) {
                    int lim = (best_v >= 0) ? min(mgx, best_gx) : mgx;
                    int gx = 0;
                    while (gx <= lim) {
                        if (!collides(board, rv, gx, gy)) {
                            int b = max(0, gx - x_stride + 1);
                            while (b < gx && collides(board, rv, b, gy)) b++;
                            if (best_v < 0 || b < best_gx) { best_v = v; best_gx = b; best_gy = gy; }
                            break;
                        }
                        gx += x_stride;
                    }
                }
            }
            if (best_v < 0) return false;
            stamp(board, vars[best_v], best_gx, best_gy);
            pls.push_back(make_cont(prob, set_id, pidx, vars[best_v].angle, best_gx * cell, best_gy * cell));
        }
        return true;
    }
};

void write_output(const string& out_path, const Problem& prob, const vector<ContinuousPlacement>& pls) {
    ofstream ofs(out_path);
    ofs << fixed << setprecision(9);
    ofs << "{\"placements\":[\n";
    for (size_t i = 0; i < pls.size(); ++i) {
        const auto& pl = pls[i]; const auto& ps = prob.pieces[pl.piece_idx];
        ofs << "  {\"set_id\":" << pl.set_id << ",\"piece_id\":\"" << ps.id << "\",";
        if (ps.is_circle) ofs << "\"center\":[" << pl.tx << "," << pl.ty << "]}";
        else {
            ofs << "\"vertices\":[";
            for (size_t k = 0; k < pl.world_verts.size(); ++k) {
                if (k) ofs << ",";
                ofs << "[" << pl.world_verts[k].x << "," << pl.world_verts[k].y << "]";
            }
            ofs << "]}";
        }
        if (i + 1 < pls.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "]}\n";
}

int main(int argc, char** argv) {
    if (argc < 4) {
        cerr << "Usage: v10_contact_compact4 <input.json> <output.json> <start_n> [budget_sec=10.0]\n";
        return 1;
    }
    string in_path = argv[1], out_path = argv[2];
    int start_n = atoi(argv[3]);
    double budget_sec = (argc >= 5) ? atof(argv[4]) : 10.0;
    if (argc >= 6) G_STOP_FILE = argv[5];
    G_LAST_STOP_CHK = chrono::high_resolution_clock::now();

    auto t0 = chrono::high_resolution_clock::now();
    Problem prob = parse_problem(in_path);
    int n_upper = (int)floor((double)prob.L * prob.W / prob.set_area);
    if (start_n >= n_upper) {
        cout << "IMPROVED=0 | n=" << start_n << "/" << n_upper << "\n";
        return 0;
    }

    OptP4Engine eng(prob, 1.25, 24);
    mt19937 rng(20261210 + start_n * 6151);

    int best_n = start_n;
    vector<ContinuousPlacement> best_pls;
    bool improved = false;
    string win_tag = "none";

    int ntypes = (int)prob.pieces.size();
    vector<double> gls_weight(ntypes, 1.0);
    int target_n = best_n + 1;
    int iter = 0;

    auto elapsed = [&]() { return chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count(); };
    cerr << "[TTB_V10] init_done start_n=" << start_n << " t=" << fixed << setprecision(3) << elapsed() << endl;

    const double cw_choices[4] = {0.35, 0.70, 0.15, 0.0};

    while (target_n <= n_upper && elapsed() < budget_sec && !ext_should_stop()) {
        iter++;
        vector<int> order(ntypes);
        iota(order.begin(), order.end(), 0);
        vector<double> key(ntypes);
        uniform_real_distribution<double> u01(0.80, 1.20);
        for (int i = 0; i < ntypes; ++i) {
            double base = (iter % 3 == 0) ? (prob.pieces[i].area * prob.pieces[i].quantity) : prob.pieces[i].area;
            key[i] = base * gls_weight[i] * ((iter <= 4) ? 1.0 : u01(rng));
        }
        sort(order.begin(), order.end(), [&](int a, int b) { return key[a] > key[b]; });

        vector<int> pair_choice(ntypes, -1);
        for (int i = 0; i < ntypes; ++i) {
            if (!eng.same_pairs[i].empty()) {
                if (iter <= 2) pair_choice[i] = 0;
                else if (iter == 3) pair_choice[i] = -1;
                else {
                    int c = (int)(rng() % (eng.same_pairs[i].size() + 1));
                    pair_choice[i] = (c == (int)eng.same_pairs[i].size()) ? -1 : c;
                }
            }
        }

        bool use_cross = (iter % 2 == 0);
        double cw = cw_choices[(iter - 1) % 4];
        int y_step = 3;

        vector<ContinuousPlacement> cand_pls;
        int failed_pidx = -1;
        int unplaced = eng.try_pack_contact(target_n, order, pair_choice, use_cross, cw, y_step, cand_pls, failed_pidx);

        if (unplaced == 0) {
            best_n = target_n;
            best_pls = std::move(cand_pls);
            improved = true;
            win_tag = "pair+contact-blf";
            cerr << "[TTB_V10] start_n=" << start_n << " t=" << fixed << setprecision(3) << elapsed()
                 << " n=" << best_n << " tag=" << win_tag << endl;
            target_n = best_n + 1;
            fill(gls_weight.begin(), gls_weight.end(), 1.0);
        } else {
            if (failed_pidx >= 0) gls_weight[failed_pidx] *= 1.35;
            if (unplaced <= 14 && elapsed() < budget_sec * 0.90 && !ext_should_stop()) {
                vector<vector<int>> have(target_n + 1, vector<int>(ntypes, 0));
                for (const auto& pl : cand_pls) have[pl.set_id][pl.piece_idx]++;
                vector<pair<int, int>> missing;
                for (int s = 1; s <= target_n; ++s)
                    for (int p = 0; p < ntypes; ++p)
                        while (have[s][p] < prob.pieces[p].quantity) { missing.push_back({s, p}); have[s][p]++; }

                if (eng.compact4_and_repair(cand_pls, missing)) {
                    best_n = target_n;
                    best_pls = std::move(cand_pls);
                    improved = true;
                    win_tag = "pair+contact-blf+compact4";
                    cerr << "[TTB_V10] start_n=" << start_n << " t=" << fixed << setprecision(3) << elapsed()
                         << " n=" << best_n << " tag=" << win_tag << endl;
                    target_n = best_n + 1;
                    fill(gls_weight.begin(), gls_weight.end(), 1.0);
                }
            }
        }
    }

    if (improved) write_output(out_path, prob, best_pls);

    double total_ms = elapsed() * 1000.0;
    double wa = (double)prob.L * prob.W - best_n * prob.set_area;
    double util = (best_n * prob.set_area) / ((double)prob.L * prob.W) * 100.0;
    cout << "IMPROVED=" << (improved ? 1 : 0)
         << " | n=" << best_n << "/" << n_upper
         << " | WA=" << fixed << setprecision(2) << wa
         << " | Util=" << setprecision(2) << util << "%"
         << " | iters=" << iter
         << " | total=" << setprecision(1) << total_ms << "ms"
         << " [" << win_tag << "]\n";
    return 0;
}
