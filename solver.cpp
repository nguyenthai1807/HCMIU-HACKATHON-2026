#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <unordered_set>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <mutex>
#include <atomic>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

static constexpr double PI = 3.14159265358979323846;
static constexpr double KERF = 1.0;
static constexpr double SAFE_KERF = 1.0015;

struct Pt {
    double x = 0, y = 0;
};

struct EdgeChunk {
    int start = 0, end = 0;
    double minx = 0, miny = 0, maxx = 0, maxy = 0;
};

struct PolyGeom {
    vector<Pt> verts;
    vector<EdgeChunk> chunks;
    vector<Pt> witness; // boundary + interior witness points for smooth penetration depth!
    double minx = 0, miny = 0, maxx = 0, maxy = 0;

    void build() {
        int n = (int)verts.size();
        minx = 1e18; miny = 1e18; maxx = -1e18; maxy = -1e18;
        double cx = 0.0, cy = 0.0;
        for (const auto& p : verts) {
            minx = min(minx, p.x); maxx = max(maxx, p.x);
            miny = min(miny, p.y); maxy = max(maxy, p.y);
            cx += p.x; cy += p.y;
        }
        if (n > 0) { cx /= n; cy /= n; }
        chunks.clear();
        const int CS = 8;
        for (int i = 0; i < n; i += CS) {
            EdgeChunk ch;
            ch.start = i;
            ch.end = min(n, i + CS);
            ch.minx = 1e18; ch.miny = 1e18; ch.maxx = -1e18; ch.maxy = -1e18;
            for (int k = ch.start; k < ch.end; ++k) {
                const Pt& a = verts[k];
                const Pt& b = verts[(k + 1 == n) ? 0 : (k + 1)];
                ch.minx = min({ch.minx, a.x, b.x});
                ch.maxx = max({ch.maxx, a.x, b.x});
                ch.miny = min({ch.miny, a.y, b.y});
                ch.maxy = max({ch.maxy, a.y, b.y});
            }
            chunks.push_back(ch);
        }
        // Build ~16 witness points (8 boundary + 8 shrunk interior points)
        witness.clear();
        if (n > 0) {
            int step_v = max(1, n / 8);
            for (int i = 0; i < n && (int)witness.size() < 8; i += step_v) {
                witness.push_back(verts[i]);
            }
            for (size_t k = 0, lim = witness.size(); k < lim; ++k) {
                Pt mid{0.65 * witness[k].x + 0.35 * cx, 0.65 * witness[k].y + 0.35 * cy};
                witness.push_back(mid);
            }
            witness.push_back({cx, cy});
        }
    }
};

struct PieceDef {
    string id;
    int quantity = 1;
    bool is_circle = false;
    double radius = 0.0;
    vector<Pt> vertices;
    double area = 0.0;
    double max_dim = 0.0;
    double aspect = 1.0;
    double mbr_angle_deg = 0.0;
    double mbr_fill = 1.0;
};

struct Problem {
    double L = 6000.0;
    double W = 1500.0;
    vector<PieceDef> pieces;
    double set_area = 0.0;
};

// ---------------- Minimal JSON Parser ----------------
struct JsonParser {
    const string& s;
    size_t i = 0;
    JsonParser(const string& str) : s(str) {}

    void skip() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) i++;
    }
    bool match(char c) {
        skip();
        if (i < s.size() && s[i] == c) { i++; return true; }
        return false;
    }
    void expect(char c) {
        skip();
        if (i >= s.size() || s[i] != c) {
            cerr << "JSON parse error: expected '" << c << "' at pos " << i << "\n";
            exit(1);
        }
        i++;
    }
    string parse_string() {
        expect('"');
        string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) { i++; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        expect('"');
        return out;
    }
    double parse_number() {
        skip();
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) i++;
        while (i < s.size() && (isdigit((unsigned char)s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '-' || s[i] == '+')) {
            if ((s[i] == '-' || s[i] == '+') && i > start && s[i-1] != 'e' && s[i-1] != 'E') break;
            i++;
        }
        return stod(s.substr(start, i - start));
    }
    void skip_value() {
        skip();
        if (i >= s.size()) return;
        if (s[i] == '"') { parse_string(); }
        else if (s[i] == '{') {
            i++;
            if (!match('}')) {
                do { parse_string(); expect(':'); skip_value(); } while (match(','));
                expect('}');
            }
        } else if (s[i] == '[') {
            i++;
            if (!match(']')) {
                do { skip_value(); } while (match(','));
                expect(']');
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && !isspace((unsigned char)s[i])) i++;
        }
    }
};

double poly_area(const vector<Pt>& pts) {
    double s = 0.0;
    size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const Pt& a = pts[i];
        const Pt& b = pts[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    return 0.5 * fabs(s);
}

struct MbrInfo {
    double angle_deg = 0.0;
    double area = 0.0;
    double aspect = 1.0;
    double w = 0.0, h = 0.0;
};

MbrInfo find_mbr_info(const vector<Pt>& pts) {
    MbrInfo best;
    best.area = 1e30;
    for (int d = 0; d < 180; d += 1) {
        double rad = d * PI / 180.0;
        double c = cos(rad), s = sin(rad);
        double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
        for (const auto& p : pts) {
            double rx = c * p.x - s * p.y;
            double ry = s * p.x + c * p.y;
            minx = min(minx, rx); maxx = max(maxx, rx);
            miny = min(miny, ry); maxy = max(maxy, ry);
        }
        double w = maxx - minx, h = maxy - miny;
        double a = w * h;
        if (a < best.area) {
            best.area = a;
            if (w >= h) {
                best.angle_deg = (double)d;
                best.w = w; best.h = h;
            } else {
                best.angle_deg = fmod(d + 90.0, 180.0);
                best.w = h; best.h = w;
            }
            best.aspect = best.w / max(1e-6, best.h);
        }
    }
    return best;
}

Problem load_problem(const string& path) {
    ifstream f(path);
    if (!f) { cerr << "Cannot open " << path << "\n"; exit(1); }
    stringstream ss; ss << f.rdbuf();
    string content = ss.str();
    JsonParser p(content);
    Problem prob;
    p.expect('{');
    if (!p.match('}')) {
        do {
            string key = p.parse_string();
            p.expect(':');
            if (key == "L") prob.L = p.parse_number();
            else if (key == "W") prob.W = p.parse_number();
            else if (key == "pieces") {
                p.expect('[');
                if (!p.match(']')) {
                    do {
                        PieceDef pd;
                        p.expect('{');
                        if (!p.match('}')) {
                            do {
                                string pk = p.parse_string();
                                p.expect(':');
                                if (pk == "id") pd.id = p.parse_string();
                                else if (pk == "quantity") pd.quantity = (int)llround(p.parse_number());
                                else if (pk == "radius") { pd.is_circle = true; pd.radius = p.parse_number(); }
                                else if (pk == "vertices") {
                                    p.expect('[');
                                    if (!p.match(']')) {
                                        do {
                                            p.expect('[');
                                            double x = p.parse_number();
                                            p.expect(',');
                                            double y = p.parse_number();
                                            p.expect(']');
                                            pd.vertices.push_back({x, y});
                                        } while (p.match(','));
                                        p.expect(']');
                                    }
                                } else p.skip_value();
                            } while (p.match(','));
                            p.expect('}');
                        }
                        if (pd.is_circle) {
                            pd.area = PI * pd.radius * pd.radius;
                            pd.max_dim = 2.0 * pd.radius;
                            pd.mbr_angle_deg = 0.0;
                            pd.aspect = 1.0;
                            pd.mbr_fill = PI / 4.0;
                        } else {
                            pd.area = poly_area(pd.vertices);
                            double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
                            for (auto& v : pd.vertices) {
                                minx = min(minx, v.x); maxx = max(maxx, v.x);
                                miny = min(miny, v.y); maxy = max(maxy, v.y);
                            }
                            pd.max_dim = max(maxx - minx, maxy - miny);
                            auto info = find_mbr_info(pd.vertices);
                            pd.mbr_angle_deg = info.angle_deg;
                            pd.aspect = info.aspect;
                            pd.mbr_fill = pd.area / max(1.0, info.area);
                        }
                        prob.set_area += pd.area * pd.quantity;
                        prob.pieces.push_back(move(pd));
                    } while (p.match(','));
                    p.expect(']');
                }
            } else p.skip_value();
        } while (p.match(','));
        p.expect('}');
    }
    return prob;
}

// ---------------- Ultra-Fast Exact Vector Geometry ----------------
inline double point_seg_dist_sq(double px, double py, double ax, double ay, double bx, double by) {
    double vx = bx - ax, vy = by - ay;
    double wx = px - ax, wy = py - ay;
    double c1 = vx * wx + vy * wy;
    if (c1 <= 0.0) return wx * wx + wy * wy;
    double c2 = vx * vx + vy * vy;
    if (c2 <= c1) { double dx = px - bx, dy = py - by; return dx * dx + dy * dy; }
    double t = c1 / c2;
    double dx = px - (ax + t * vx), dy = py - (ay + t * vy);
    return dx * dx + dy * dy;
}

inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

inline bool on_seg(double ax, double ay, double bx, double by, double cx, double cy) {
    return bx >= min(ax, cx) - 1e-12 && bx <= max(ax, cx) + 1e-12 &&
           by >= min(ay, cy) - 1e-12 && by <= max(ay, cy) + 1e-12;
}

inline bool seg_intersect(double ax, double ay, double bx, double by,
                          double cx, double cy, double dx, double dy) {
    double o1 = orient2d(ax, ay, bx, by, cx, cy);
    double o2 = orient2d(ax, ay, bx, by, dx, dy);
    double o3 = orient2d(cx, cy, dx, dy, ax, ay);
    double o4 = orient2d(cx, cy, dx, dy, bx, by);
    if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
        ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) return true;
    if (fabs(o1) <= 1e-12 && on_seg(ax, ay, cx, cy, bx, by)) return true;
    if (fabs(o2) <= 1e-12 && on_seg(ax, ay, dx, dy, bx, by)) return true;
    if (fabs(o3) <= 1e-12 && on_seg(cx, cy, ax, ay, dx, dy)) return true;
    if (fabs(o4) <= 1e-12 && on_seg(cx, cy, bx, by, dx, dy)) return true;
    return false;
}

inline bool point_in_poly(double px, double py, const vector<Pt>& poly) {
    bool inside = false;
    size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        double xi = poly[i].x, yi = poly[i].y;
        double xj = poly[j].x, yj = poly[j].y;
        if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
            inside = !inside;
    }
    return inside;
}

bool polys_too_close(const PolyGeom& g1, double dx1, double dy1,
                     const PolyGeom& g2, double dx2, double dy2, double min_gap) {
    double ox = dx2 - dx1, oy = dy2 - dy1;
    if (g2.maxx + ox + min_gap <= g1.minx || g1.maxx + min_gap <= g2.minx + ox ||
        g2.maxy + oy + min_gap <= g1.miny || g1.maxy + min_gap <= g2.miny + oy)
        return false;

    double gap2 = min_gap * min_gap;
    const auto& p1 = g1.verts;
    const auto& p2 = g2.verts;
    int n1 = (int)p1.size(), n2 = (int)p2.size();

    for (const auto& c1 : g1.chunks) {
        double c1_minx = c1.minx - min_gap, c1_maxx = c1.maxx + min_gap;
        double c1_miny = c1.miny - min_gap, c1_maxy = c1.maxy + min_gap;
        for (const auto& c2 : g2.chunks) {
            if (c2.maxx + ox < c1_minx || c2.minx + ox > c1_maxx ||
                c2.maxy + oy < c1_miny || c2.miny + oy > c1_maxy) continue;

            for (int i = c1.start; i < c1.end; ++i) {
                double ax = p1[i].x, ay = p1[i].y;
                int ni = (i + 1 == n1 ? 0 : i + 1);
                double bx = p1[ni].x, by = p1[ni].y;
                double eminx = min(ax, bx) - min_gap, emaxx = max(ax, bx) + min_gap;
                double eminy = min(ay, by) - min_gap, emaxy = max(ay, by) + min_gap;

                for (int j = c2.start; j < c2.end; ++j) {
                    double cx = p2[j].x + ox, cy = p2[j].y + oy;
                    int nj = (j + 1 == n2 ? 0 : j + 1);
                    double dx = p2[nj].x + ox, dy = p2[nj].y + oy;
                    if (max(cx, dx) < eminx || min(cx, dx) > emaxx ||
                        max(cy, dy) < eminy || min(cy, dy) > emaxy) continue;

                    if (seg_intersect(ax, ay, bx, by, cx, cy, dx, dy)) return true;
                    if (point_seg_dist_sq(ax, ay, cx, cy, dx, dy) < gap2) return true;
                    if (point_seg_dist_sq(cx, cy, ax, ay, bx, by) < gap2) return true;
                }
            }
        }
    }
    double p1x = p1[0].x - ox, p1y = p1[0].y - oy;
    if (p1x >= g2.minx && p1x <= g2.maxx && p1y >= g2.miny && p1y <= g2.maxy) {
        if (point_in_poly(p1x, p1y, p2)) return true;
    }
    double p2x = p2[0].x + ox, p2y = p2[0].y + oy;
    if (p2x >= g1.minx && p2x <= g1.maxx && p2y >= g1.miny && p2y <= g1.maxy) {
        if (point_in_poly(p2x, p2y, p1)) return true;
    }
    return false;
}

bool poly_circle_too_close(const PolyGeom& g, double dx, double dy,
                           double cx, double cy, double r, double min_gap) {
    double lx = cx - dx, ly = cy - dy;
    double thresh = r + min_gap;
    if (lx + thresh < g.minx || lx - thresh > g.maxx || ly + thresh < g.miny || ly - thresh > g.maxy)
        return false;
    if (lx >= g.minx && lx <= g.maxx && ly >= g.miny && ly <= g.maxy && point_in_poly(lx, ly, g.verts))
        return true;
    double thresh2 = thresh * thresh;
    int n = (int)g.verts.size();
    for (const auto& ch : g.chunks) {
        if (lx + thresh < ch.minx || lx - thresh > ch.maxx || ly + thresh < ch.miny || ly - thresh > ch.maxy)
            continue;
        for (int i = ch.start; i < ch.end; ++i) {
            const Pt& a = g.verts[i];
            const Pt& b = g.verts[(i + 1 == n) ? 0 : (i + 1)];
            if (point_seg_dist_sq(lx, ly, a.x, a.y, b.x, b.y) < thresh2) return true;
        }
    }
    return false;
}

// ---------------- Variant & Bitmask ----------------
struct SubPiece {
    int piece_idx = 0;
    bool is_circle = false;
    double radius = 0.0;
    PolyGeom geom;
    double ox = 0.0, oy = 0.0;
    double minx = 0, miny = 0, maxx = 0, maxy = 0;
};

struct Variant {
    int t1 = 0, t2 = -1;
    int count = 1;
    double total_area = 0.0;
    double mbr_fill = 0.0;
    double col_eff = 0.0; // harmonic efficiency across W = 1500
    double angle_deg = 0.0;
    bool is_ortho_or_mbr = false;
    vector<SubPiece> subs;
    double w = 0.0, h = 0.0;

    int gw = 0, gh = 0;
    int words_per_row = 0;
    vector<uint64_t> mask;
    struct MaskRun { int y; int widx; uint64_t bits; };
    vector<MaskRun> runs;
    vector<pair<int, int>> halo_cells;
    int n_anchors = 0;
    int ax[3] = {0, 0, 0};
    int ay[3] = {0, 0, 0};
};

struct PlacedSub {
    int piece_idx = 0;
    bool is_circle = false;
    double radius = 0.0;
    const PolyGeom* geom_ptr = nullptr;
    double dx = 0.0, dy = 0.0;
    double minx = 0.0, miny = 0.0, maxx = 0.0, maxy = 0.0;
    double w = 0.0, h = 0.0;
};

// Global, append-only store for free-rotation geometries created at runtime (continuous angles).
// std::deque keeps element addresses stable, so PlacedSub::geom_ptr stays valid until exit.
struct GeomArena {
    std::mutex mtx;
    std::deque<PolyGeom> store;
    const PolyGeom* add(const PolyGeom& g) {
        std::lock_guard<std::mutex> lk(mtx);
        store.push_back(g);
        return &store.back();
    }
};
static GeomArena g_geom_arena;
static std::atomic<double> g_sp_min_gap(1e18);
static std::atomic<long long> g_sp_shrink_sum(0); // total mm*10 of collision-free shrinking achieved by Sparrow
static bool g_no_cont_rot = false;                 // --no-cont-rot disables continuous free-rotation refinement

// Rotate the ORIGINAL piece vertices by an absolute angle (radians) and normalise the bbox to (0,0).
// Rotating from the original (never from an already-rotated copy) keeps the transform exactly rigid,
// so the checker's rigid-fit error stays at ~1e-12 regardless of how many rotations were tried.
// Returns false if the rotated piece does not fit into max_w x max_h.
inline bool make_rotated_geom(const vector<Pt>& orig, double ang_rad, double max_w, double max_h,
                              PolyGeom& out, double& w, double& h) {
    double c = cos(ang_rad), s = sin(ang_rad);
    double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
    out.verts.resize(orig.size());
    for (size_t k = 0; k < orig.size(); ++k) {
        double rx = c * orig[k].x - s * orig[k].y;
        double ry = s * orig[k].x + c * orig[k].y;
        out.verts[k] = {rx, ry};
        minx = min(minx, rx); maxx = max(maxx, rx);
        miny = min(miny, ry); maxy = max(maxy, ry);
    }
    w = maxx - minx; h = maxy - miny;
    if (w > max_w || h > max_h) return false;
    for (auto& p : out.verts) { p.x -= minx; p.y -= miny; }
    out.build();
    return true;
}

// Absolute rotation angle of a placed geometry relative to the original piece (vertex order is preserved).
inline double geom_abs_angle(const vector<Pt>& orig, const vector<Pt>& gv) {
    if (orig.size() < 2 || gv.size() != orig.size()) return 0.0;
    // use the longest original edge for a numerically robust angle estimate
    size_t n = orig.size(), best_k = 0;
    double best_l = -1.0;
    for (size_t k = 0; k < n; ++k) {
        size_t k2 = (k + 1 == n) ? 0 : k + 1;
        double l = hypot(orig[k2].x - orig[k].x, orig[k2].y - orig[k].y);
        if (l > best_l) { best_l = l; best_k = k; }
    }
    size_t k2 = (best_k + 1 == n) ? 0 : best_k + 1;
    return atan2(gv[k2].y - gv[best_k].y, gv[k2].x - gv[best_k].x)
         - atan2(orig[k2].y - orig[best_k].y, orig[k2].x - orig[best_k].x);
}

inline double compute_col_eff(double fill, double h, double W) {
    if (h > W) return 0.0;
    int k = max(1, (int)floor((W + 1.0) / (h + 1.0)));
    double h_ratio = min(1.0, (k * h) / W);
    // Blend raw fill with column harmonic fit (if k >= 7, small pieces fill remainder easily)
    double weight = (k <= 6) ? 0.55 : 0.20;
    return fill * ((1.0 - weight) + weight * h_ratio);
}

void rasterize_variant(Variant& v, double step, double W) {
    v.col_eff = compute_col_eff(v.mbr_fill, v.h, W);
    v.gw = max(1, (int)ceil(v.w / step));
    v.gh = max(1, (int)ceil(v.h / step));
    v.words_per_row = (v.gw + 63) / 64;
    v.mask.assign((size_t)v.gh * v.words_per_row, 0ULL);

    vector<uint8_t> grid((size_t)v.gh * v.gw, 0);
    for (int gy = 0; gy < v.gh; ++gy) {
        double py = (gy + 0.5) * step;
        for (int gx = 0; gx < v.gw; ++gx) {
            double px = (gx + 0.5) * step;
            bool inside = false;
            for (const auto& sp : v.subs) {
                if (px < sp.minx || px > sp.maxx || py < sp.miny || py > sp.maxy) continue;
                if (sp.is_circle) {
                    double dx = px - (sp.ox + sp.radius), dy = py - (sp.oy + sp.radius);
                    if (dx * dx + dy * dy <= sp.radius * sp.radius) { inside = true; break; }
                } else {
                    if (point_in_poly(px, py, sp.geom.verts)) { inside = true; break; }
                }
            }
            if (inside) {
                grid[(size_t)gy * v.gw + gx] = 1;
                v.mask[(size_t)gy * v.words_per_row + (gx >> 6)] |= (1ULL << (gx & 63));
            }
        }
    }
    v.runs.clear();
    vector<pair<int, int>> interior_pts;
    for (int gy = 0; gy < v.gh; ++gy) {
        for (int w = 0; w < v.words_per_row; ++w) {
            uint64_t b = v.mask[(size_t)gy * v.words_per_row + w];
            if (b) v.runs.push_back({gy, w, b});
        }
        for (int gx = 0; gx < v.gw; ++gx) {
            if (grid[(size_t)gy * v.gw + gx]) interior_pts.push_back({gx, gy});
        }
    }
    v.n_anchors = 0;
    if (!interior_pts.empty()) {
        // Pick leftmost, median, and rightmost interior cells as 3 exact bitscan anchors
        auto by_x = interior_pts;
        sort(by_x.begin(), by_x.end());
        size_t idxs[3] = {0, by_x.size() / 2, by_x.size() - 1};
        for (int k = 0; k < 3; ++k) {
            int cx = by_x[idxs[k]].first, cy = by_x[idxs[k]].second;
            bool dup = false;
            for (int j = 0; j < v.n_anchors; ++j) if (v.ax[j] == cx && v.ay[j] == cy) dup = true;
            if (!dup) { v.ax[v.n_anchors] = cx; v.ay[v.n_anchors] = cy; v.n_anchors++; }
        }
    }
    vector<pair<int, int>> all_halo;
    const int ddx[4] = {-1, 1, 0, 0};
    const int ddy[4] = {0, 0, -1, 1};
    for (int gy = 0; gy < v.gh; ++gy) {
        for (int gx = 0; gx < v.gw; ++gx) {
            if (!grid[(size_t)gy * v.gw + gx]) continue;
            for (int d = 0; d < 4; ++d) {
                int nx = gx + ddx[d], ny = gy + ddy[d];
                if (nx < 0 || nx >= v.gw || ny < 0 || ny >= v.gh || !grid[(size_t)ny * v.gw + nx]) {
                    all_halo.push_back({nx, ny});
                }
            }
        }
    }
    v.halo_cells.clear();
    if (all_halo.size() > 56) {
        int stride = max(1, (int)all_halo.size() / 56);
        for (size_t k = 0; k < all_halo.size(); k += stride) v.halo_cells.push_back(all_halo[k]);
    } else {
        v.halo_cells = move(all_halo);
    }
}

Variant make_single_variant(const PieceDef& pd, int piece_idx, double deg, bool ortho_mbr, double step, double W) {
    Variant v;
    v.t1 = piece_idx;
    v.t2 = -1;
    v.count = 1;
    v.total_area = pd.area;
    v.angle_deg = deg;
    v.is_ortho_or_mbr = ortho_mbr;
    double rad = deg * PI / 180.0;
    SubPiece sp;
    sp.piece_idx = piece_idx;
    sp.is_circle = pd.is_circle;
    sp.radius = pd.radius;
    if (pd.is_circle) {
        v.w = 2.0 * pd.radius;
        v.h = 2.0 * pd.radius;
        sp.ox = 0; sp.oy = 0;
        sp.minx = 0; sp.miny = 0; sp.maxx = v.w; sp.maxy = v.h;
    } else {
        double c = cos(rad), s = sin(rad);
        double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
        sp.geom.verts.resize(pd.vertices.size());
        for (size_t i = 0; i < pd.vertices.size(); ++i) {
            double rx = c * pd.vertices[i].x - s * pd.vertices[i].y;
            double ry = s * pd.vertices[i].x + c * pd.vertices[i].y;
            sp.geom.verts[i] = {rx, ry};
            minx = min(minx, rx); maxx = max(maxx, rx);
            miny = min(miny, ry); maxy = max(maxy, ry);
        }
        for (auto& pt : sp.geom.verts) { pt.x -= minx; pt.y -= miny; }
        sp.geom.build();
        v.w = maxx - minx;
        v.h = maxy - miny;
        sp.minx = 0; sp.miny = 0; sp.maxx = v.w; sp.maxy = v.h;
    }
    v.mbr_fill = pd.area / max(1.0, v.w * v.h);
    v.subs.push_back(move(sp));
    rasterize_variant(v, step, W);
    return v;
}

// ---------------- O(1) 5-Angle Rotated-MBR Exhaustive Pair Builder ----------------
struct Proj5 {
    double c[5], s[5];
    Proj5() {
        for (int k = 0; k < 5; ++k) {
            double rad = (k * 18.0) * PI / 180.0;
            c[k] = cos(rad);
            s[k] = sin(rad);
        }
    }
};
static const Proj5 PROJ5;

struct PolyProj {
    double umin[5], umax[5], vmin[5], vmax[5];
    void compute(const vector<Pt>& pts) {
        for (int k = 0; k < 5; ++k) {
            umin[k] = 1e18; umax[k] = -1e18;
            vmin[k] = 1e18; vmax[k] = -1e18;
            double ck = PROJ5.c[k], sk = PROJ5.s[k];
            for (const auto& p : pts) {
                double u = ck * p.x + sk * p.y;
                double v = -sk * p.x + ck * p.y;
                umin[k] = min(umin[k], u); umax[k] = max(umax[k], u);
                vmin[k] = min(vmin[k], v); vmax[k] = max(vmax[k], v);
            }
        }
    }
};

inline double fast_mbr_area_5(const PolyProj& a, const PolyProj& b, double ox, double oy) {
    double best = 1e30;
    for (int k = 0; k < 5; ++k) {
        double du = PROJ5.c[k] * ox + PROJ5.s[k] * oy;
        double dv = -PROJ5.s[k] * ox + PROJ5.c[k] * oy;
        double uw = max(a.umax[k], b.umax[k] + du) - min(a.umin[k], b.umin[k] + du);
        double vh = max(a.vmax[k], b.vmax[k] + dv) - min(a.vmin[k], b.vmin[k] + dv);
        double area = uw * vh;
        if (area < best) best = area;
    }
    return best;
}

vector<Variant> build_general_pairs(const PieceDef& pd1, int idx1,
                                    const PieceDef& pd2, int idx2,
                                    double step, double L, double W) {
    vector<Variant> out;
    if (pd1.is_circle || pd2.is_circle) return out;
    double comb_area = pd1.area + pd2.area;
    if (comb_area < 3500.0) return out;
    double base_single_fill = (pd1.area * pd1.mbr_fill + pd2.area * pd2.mbr_fill) / comb_area;
    if (base_single_fill > 0.94) return out;

    auto rot_geom = [](const PieceDef& pd, double deg) {
        double rad = deg * PI / 180.0;
        double c = cos(rad), s = sin(rad);
        PolyGeom g;
        g.verts.resize(pd.vertices.size());
        double minx = 1e18, miny = 1e18;
        for (size_t i = 0; i < pd.vertices.size(); ++i) {
            g.verts[i] = {c * pd.vertices[i].x - s * pd.vertices[i].y,
                          s * pd.vertices[i].x + c * pd.vertices[i].y};
            minx = min(minx, g.verts[i].x);
            miny = min(miny, g.verts[i].y);
        }
        for (auto& pt : g.verts) { pt.x -= minx; pt.y -= miny; }
        g.build();
        return g;
    };

    PolyGeom g1 = rot_geom(pd1, pd1.mbr_angle_deg);
    PolyProj pr1; pr1.compute(g1.verts);
    double w1 = g1.maxx, h1 = g1.maxy;

    double sstep = max(3.5, min(7.0, max(pd1.max_dim, pd2.max_dim) / 55.0));
    int gw1 = max(1, (int)ceil(w1 / sstep));
    int gh1 = max(1, (int)ceil(h1 / sstep));
    vector<uint8_t> m1((size_t)gh1 * gw1, 0);
    for (int y = 0; y < gh1; ++y)
        for (int x = 0; x < gw1; ++x)
            if (point_in_poly((x + 0.5) * sstep, (y + 0.5) * sstep, g1.verts))
                m1[(size_t)y * gw1 + x] = 1;

    struct Cand {
        double fill = 0.0;
        double deg2 = 0.0;
        double ox = 0.0, oy = 0.0;
    };
    vector<Cand> cands;

    vector<double> rel_degs = (idx1 == idx2)
        ? vector<double>{180.0, 0.0, 90.0, 270.0, 173.0, 187.0, 165.0, 195.0, 7.0, 353.0}
        : vector<double>{0.0, 180.0, 90.0, 270.0, 12.0, 168.0, 192.0, 348.0, 84.0, 96.0};

    for (double rel : rel_degs) {
        double deg2 = pd2.mbr_angle_deg + rel;
        PolyGeom g2 = rot_geom(pd2, deg2);
        PolyProj pr2; pr2.compute(g2.verts);
        double w2 = g2.maxx, h2 = g2.maxy;
        int gw2 = max(1, (int)ceil(w2 / sstep));
        int gh2 = max(1, (int)ceil(h2 / sstep));
        vector<pair<int, int>> occ2;
        for (int y = 0; y < gh2; ++y)
            for (int x = 0; x < gw2; ++x)
                if (point_in_poly((x + 0.5) * sstep, (y + 0.5) * sstep, g2.verts))
                    occ2.push_back({x, y});

        // Keep BOTH best compact (low aspect) AND best elongated (high aspect) for this angle!
        Cand best_compact, best_elong;
        for (int sy = -gh2; sy <= gh1; ++sy) {
            double oy = sy * sstep;
            for (int sx = -gw2; sx <= gw1; ++sx) {
                double ox = sx * sstep;
                double est_area = fast_mbr_area_5(pr1, pr2, ox, oy);
                double est_fill = comb_area / max(1.0, est_area);
                double bw = max(w1, ox + w2) - min(0.0, ox);
                double bh = max(h1, oy + h2) - min(0.0, oy);
                bool is_elong = (max(bw, bh) / max(1.0, min(bw, bh)) > 2.3);
                Cand& slot = is_elong ? best_elong : best_compact;
                if (est_fill <= slot.fill * 0.985) continue;

                bool hit = false;
                if (max(0, sx) < min(gw1, sx + gw2) && max(0, sy) < min(gh1, sy + gh2)) {
                    for (const auto& cell : occ2) {
                        int tx = sx + cell.first, ty = sy + cell.second;
                        if (tx >= 0 && tx < gw1 && ty >= 0 && ty < gh1 && m1[(size_t)ty * gw1 + tx]) {
                            hit = true; break;
                        }
                    }
                }
                if (hit) continue;
                if (polys_too_close(g1, 0.0, 0.0, g2, ox, oy, SAFE_KERF)) continue;
                slot = {est_fill, deg2, ox, oy};
            }
        }
        if (best_compact.fill > 0.0) cands.push_back(best_compact);
        if (best_elong.fill > 0.0) cands.push_back(best_elong);
    }

    struct FinalPair {
        double fill = 0.0;
        double harm = 0.0; // W=1500 harmonic column efficiency
        double aspect = 1.0;
        double mbr_deg = 0.0;
        vector<Pt> p1, p2;
    };
    vector<FinalPair> finals;

    for (auto& c : cands) {
        PolyGeom g2 = rot_geom(pd2, c.deg2);
        PolyProj pr2; pr2.compute(g2.verts);
        double ox = c.ox, oy = c.oy;
        double cur_area = fast_mbr_area_5(pr1, pr2, ox, oy);
        const double dirs[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{0.7071,0.7071},{0.7071,-0.7071},{-0.7071,0.7071},{-0.7071,-0.7071}};
        for (double st = sstep; st >= 0.2; st *= 0.5) {
            bool moved = true;
            for (int iter = 0; iter < 12 && moved; ++iter) {
                moved = false;
                for (int d = 0; d < 8; ++d) {
                    double nox = ox + dirs[d][0] * st, noy = oy + dirs[d][1] * st;
                    double narea = fast_mbr_area_5(pr1, pr2, nox, noy);
                    if (narea < cur_area - 1.0 && !polys_too_close(g1, 0.0, 0.0, g2, nox, noy, SAFE_KERF)) {
                        ox = nox; oy = noy; cur_area = narea; moved = true;
                    }
                }
            }
        }
        vector<Pt> comb = g1.verts;
        vector<Pt> p2_pts;
        for (const auto& pt : g2.verts) {
            Pt q{pt.x + ox, pt.y + oy};
            comb.push_back(q);
            p2_pts.push_back(q);
        }
        MbrInfo mbr = find_mbr_info(comb);
        double fill = comb_area / max(1.0, mbr.area);
        double harm = max(compute_col_eff(fill, mbr.h, W), compute_col_eff(fill, mbr.w, W));
        double min_gain = (idx1 == idx2) ? 0.012 : 0.030;
        if (fill >= base_single_fill + min_gain || (idx1 == idx2 && fill >= 0.78)) {
            finals.push_back({fill, harm, mbr.aspect, mbr.angle_deg, g1.verts, move(p2_pts)});
        }
    }

    if (finals.empty()) return out;

    // Select up to 2 best distinct pairs: #1 by W=1500 harmonic efficiency, #2 by distinct aspect/fill!
    sort(finals.begin(), finals.end(), [](const FinalPair& a, const FinalPair& b) {
        return a.harm > b.harm;
    });
    vector<FinalPair> chosen;
    chosen.push_back(finals[0]);
    for (size_t i = 1; i < finals.size() && chosen.size() < (idx1 == idx2 ? 3u : 2u); ++i) {
        bool distinct = true;
        for (const auto& ex : chosen) {
            if (fabs(finals[i].aspect - ex.aspect) <= 0.22 && fabs(finals[i].fill - ex.fill) <= 0.018) {
                distinct = false; break;
            }
        }
        if (distinct && finals[i].fill >= chosen[0].fill - 0.06) {
            chosen.push_back(finals[i]);
        }
    }

    for (size_t ci = 0; ci < chosen.size(); ++ci) {
        const auto& fp = chosen[ci];
        vector<double> out_degs;
        for (int k = 0; k < 4; ++k) out_degs.push_back(fp.mbr_deg + k * 90.0);
        if (ci == 0 && idx1 == idx2) {
            double rem90 = fabs(fmod(fabs(fp.mbr_deg), 90.0));
            if (min(rem90, 90.0 - rem90) > 2.5) {
                out_degs.push_back(0.0);
                out_degs.push_back(90.0);
            }
        }
        for (double deg : out_degs) {
            double rad = deg * PI / 180.0;
            double cs = cos(rad), sn = sin(rad);
            double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
            auto apply = [&](const vector<Pt>& src) {
                vector<Pt> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) {
                    double rx = cs * src[i].x - sn * src[i].y;
                    double ry = sn * src[i].x + cs * src[i].y;
                    dst[i] = {rx, ry};
                    minx = min(minx, rx); maxx = max(maxx, rx);
                    miny = min(miny, ry); maxy = max(maxy, ry);
                }
                return dst;
            };
            vector<Pt> r1 = apply(fp.p1);
            vector<Pt> r2 = apply(fp.p2);
            Variant v;
            v.t1 = idx1;
            v.t2 = idx2;
            v.count = 2;
            v.total_area = comb_area;
            v.mbr_fill = fp.fill;
            v.angle_deg = deg;
            v.is_ortho_or_mbr = true;
            v.w = maxx - minx;
            v.h = maxy - miny;
            if (v.w > L || v.h > W) continue;

            int ids[2] = {idx1, idx2};
            vector<Pt>* vecs[2] = {&r1, &r2};
            for (int s = 0; s < 2; ++s) {
                SubPiece sp;
                sp.piece_idx = ids[s];
                sp.is_circle = false;
                for (auto& pt : *vecs[s]) { pt.x -= minx; pt.y -= miny; }
                sp.geom.verts = move(*vecs[s]);
                sp.geom.build();
                sp.minx = sp.geom.minx; sp.maxx = sp.geom.maxx;
                sp.miny = sp.geom.miny; sp.maxy = sp.geom.maxy;
                v.subs.push_back(move(sp));
            }
            rasterize_variant(v, step, W);
            out.push_back(move(v));
        }
    }
    return out;
}

vector<vector<Variant>> build_column_strips(const PieceDef& pd, int idx, double step, double L, double W) {
    vector<vector<Variant>> out;
    if (pd.is_circle || pd.area < 1800.0) return out;

    auto rot_geom = [](const PieceDef& p, double rad) {
        double c = cos(rad), s = sin(rad);
        PolyGeom g;
        g.verts.resize(p.vertices.size());
        double minx = 1e18, miny = 1e18;
        for (size_t i = 0; i < p.vertices.size(); ++i) {
            g.verts[i] = {c * p.vertices[i].x - s * p.vertices[i].y,
                          s * p.vertices[i].x + c * p.vertices[i].y};
            minx = min(minx, g.verts[i].x);
            miny = min(miny, g.verts[i].y);
        }
        for (auto& pt : g.verts) { pt.x -= minx; pt.y -= miny; }
        g.build();
        return g;
    };

    vector<double> cand_angs;
    auto add_ang = [&](double rad) {
        double norm = fmod(rad, 2.0 * PI);
        if (norm < 0) norm += 2.0 * PI;
        for (double ex : cand_angs) {
            double d = fabs(ex - norm);
            d = min(d, 2.0 * PI - d);
            if (d < 1e-3) return;
        }
        cand_angs.push_back(norm);
    };
    {
        double mbr_rad = pd.mbr_angle_deg * PI / 180.0;
        add_ang(mbr_rad);
        add_ang(mbr_rad + 0.5 * PI);
        add_ang(mbr_rad + PI);
        add_ang(mbr_rad + 1.5 * PI);
        add_ang(0.0);
        add_ang(0.5 * PI);
    }

    struct PlacedStripPiece {
        bool flipped = false;
        double dx = 0.0, dy = 0.0;
    };
    struct BestStripCand {
        double eff = 0.0;
        int k = 0;
        double ang = 0.0;
        double tot_w = 0.0, tot_h = 0.0;
        PolyGeom g0, g180;
        vector<PlacedStripPiece> stack;
    };
    BestStripCand best_horiz, best_vert;

    // Minimum required fill: allow deep-nesting low-fill arches (mbr_fill=0.31 -> 0.55+!) AND tight high-fill pieces!
    double min_req_fill = (pd.mbr_fill < 0.58) ? (pd.mbr_fill * 1.38) : min(0.88, pd.mbr_fill + 0.025);

    for (double ang : cand_angs) {
        PolyGeom g0 = rot_geom(pd, ang);
        PolyGeom g180 = rot_geom(pd, ang + PI);
        double w0 = g0.maxx, h0 = g0.maxy;
        double w1 = g180.maxx, h1 = g180.maxy;
        if (max(w0, w1) > L) continue;
        BestStripCand& target_slot = (w0 >= h0) ? best_horiz : best_vert;

        // MODE A: Alternating 0 / 180 interlocking stack
        if (h0 + h1 <= W * 1.45) {
            // Slide ONLY down to smallest colliding y, never teleporting through thin polygons!
            auto slide_dy_pair = [&](double dx) -> pair<double, double> {
                double y1 = h0 + SAFE_KERF + 0.5;
                double min_y1 = -0.55 * h1;
                for (double st : {2.0, 0.4, 0.1}) {
                    while (y1 - st >= min_y1 && !polys_too_close(g0, 0.0, 0.0, g180, dx, y1 - st, SAFE_KERF)) {
                        y1 -= st;
                    }
                }
                double y2 = max(h0, y1 + h1) + SAFE_KERF + 0.5;
                double min_y2 = max(0.15 * h0, y1 + 0.15 * h1);
                for (double st : {2.0, 0.4, 0.1}) {
                    while (y2 - st >= min_y2 &&
                           !polys_too_close(g0, 0.0, 0.0, g0, 0.0, y2 - st, SAFE_KERF) &&
                           !polys_too_close(g180, dx, y1, g0, 0.0, y2 - st, SAFE_KERF)) {
                        y2 -= st;
                    }
                }
                return {y1, y2};
            };

            int max_ix = max(54, min(180, (int)(0.40 * w0)));
            int step_ix = max(6, max_ix / 10);
            double best_pair_dx = 0.0;
            double best_y1 = h0 + SAFE_KERF + 0.5;
            double best_pair_density = -1.0;
            for (int ix = -max_ix; ix <= max_ix; ix += step_ix) {
                double dx = (double)ix;
                double pw = max(w0, dx + w1) - min(0.0, dx);
                if (pw > L) continue;
                auto yy = slide_dy_pair(dx);
                double pitch = max(1.0, yy.second);
                double dens = (2.0 * pd.area) / (pitch * pw);
                if (dens > best_pair_density) {
                    best_pair_density = dens;
                    best_pair_dx = dx;
                    best_y1 = yy.first;
                }
            }
            double center_dx = best_pair_dx;
            for (double dx = max((double)-max_ix, center_dx - step_ix); dx <= min((double)max_ix, center_dx + step_ix) + 1e-6; dx += 1.5) {
                double pw = max(w0, dx + w1) - min(0.0, dx);
                if (pw > L) continue;
                auto yy = slide_dy_pair(dx);
                double pitch = max(1.0, yy.second);
                double dens = (2.0 * pd.area) / (pitch * pw);
                if (dens > best_pair_density + 1e-12) {
                    best_pair_density = dens;
                    best_pair_dx = dx;
                    best_y1 = yy.first;
                }
            }
            if (best_pair_density > 0.0 && !polys_too_close(g0, 0.0, 0.0, g180, best_pair_dx, best_y1, SAFE_KERF)) {
                double dx = best_pair_dx;
                vector<PlacedStripPiece> stack;
                stack.push_back({false, 0.0, 0.0});
                double cur_miny = 0.0, cur_maxy = h0;
                if (max(cur_maxy, best_y1 + h1) - min(cur_miny, best_y1) <= W) {
                    stack.push_back({true, dx, best_y1});
                    cur_miny = min(cur_miny, best_y1);
                    cur_maxy = max(cur_maxy, best_y1 + h1);
                }
                while ((int)stack.size() < 28) {
                    int i = (int)stack.size();
                    bool flip = (i % 2 != 0);
                    const PolyGeom& gi = flip ? g180 : g0;
                    double xi = flip ? dx : 0.0;
                    double hi = flip ? h1 : h0;
                    double yi = cur_maxy + SAFE_KERF + 0.5;
                    double min_yi = cur_miny;
                    auto collides_stack = [&](double try_y) {
                        for (int j = (int)stack.size() - 1; j >= 0; --j) {
                            const auto& pj = stack[j];
                            const PolyGeom& gj = pj.flipped ? g180 : g0;
                            if (try_y >= pj.dy + gj.maxy + SAFE_KERF) continue;
                            if (polys_too_close(gj, pj.dx, pj.dy, gi, xi, try_y, SAFE_KERF)) return true;
                        }
                        return false;
                    };
                    for (double st : {4.0, 0.8, 0.15}) {
                        while (yi - st >= min_yi && !collides_stack(yi - st)) yi -= st;
                    }
                    double nminy = min(cur_miny, yi), nmaxy = max(cur_maxy, yi + hi);
                    if (nmaxy - nminy > W) break;
                    stack.push_back({flip, xi, yi});
                    cur_miny = nminy; cur_maxy = nmaxy;
                }
                int k = (int)stack.size();
                bool stack_valid = (k >= 3);
                for (int a = 0; a < k && stack_valid; ++a) {
                    const PolyGeom& ga = stack[a].flipped ? g180 : g0;
                    for (int b = a + 1; b < k && stack_valid; ++b) {
                        const PolyGeom& gb = stack[b].flipped ? g180 : g0;
                        if (polys_too_close(ga, stack[a].dx, stack[a].dy, gb, stack[b].dx, stack[b].dy, SAFE_KERF))
                            stack_valid = false;
                    }
                }
                if (stack_valid) {
                    double minx = min(0.0, dx), maxx = max(w0, dx + w1);
                    double tot_w = maxx - minx, tot_h = cur_maxy - cur_miny;
                    double strip_fill = (k * pd.area) / max(1.0, tot_w * tot_h);
                    if (tot_w <= L && tot_h <= W && strip_fill >= min_req_fill) {
                        double col_ratio = (tot_h > W * 0.72) ? ((k * pd.area) / (tot_w * W)) : (strip_fill * 0.92);
                        double eff_score = 0.60 * col_ratio + 0.40 * strip_fill;
                        if (eff_score > target_slot.eff) {
                            target_slot = {eff_score, k, ang * 180.0 / PI, tot_w, tot_h, g0, g180, move(stack)};
                        }
                    }
                }
            }
        }

        // MODE B: Same-orientation progressive nesting stack (0 / 0 / 0 / 0...) for arches, chevrons, crescents!
        if (pd.mbr_fill < 0.76 && h0 <= W * 0.75) {
            double best_s_dx = 0.0, best_s_dy = h0 + SAFE_KERF, best_s_dens = -1.0;
            for (int ix = -36; ix <= 36; ix += 6) {
                double dx = (double)ix;
                double dy = h0 + SAFE_KERF + 0.5;
                for (double st : {4.0, 0.8, 0.15}) {
                    while (dy - st >= 2.0 && !polys_too_close(g0, 0.0, 0.0, g0, dx, dy - st, SAFE_KERF)) dy -= st;
                }
                int est_k = min(28, 1 + (int)floor((W - h0) / max(1.0, dy)));
                if (est_k < 3) continue;
                double tw = w0 + fabs(dx) * (est_k - 1);
                double th = h0 + dy * (est_k - 1);
                double dens = (est_k * pd.area) / max(1.0, tw * th);
                if (dens > best_s_dens) { best_s_dens = dens; best_s_dx = dx; best_s_dy = dy; }
            }
            for (double dx = best_s_dx - 4.5; dx <= best_s_dx + 4.5 + 1e-6; dx += 1.5) {
                double dy = h0 + SAFE_KERF + 0.5;
                for (double st : {4.0, 0.8, 0.15}) {
                    while (dy - st >= 2.0 && !polys_too_close(g0, 0.0, 0.0, g0, dx, dy - st, SAFE_KERF)) dy -= st;
                }
                int est_k = min(28, 1 + (int)floor((W - h0) / max(1.0, dy)));
                if (est_k < 3) continue;
                double tw = w0 + fabs(dx) * (est_k - 1);
                double th = h0 + dy * (est_k - 1);
                double dens = (est_k * pd.area) / max(1.0, tw * th);
                if (dens > best_s_dens) { best_s_dens = dens; best_s_dx = dx; best_s_dy = dy; }
            }
            if (best_s_dens > 0.0) {
                vector<PlacedStripPiece> stack;
                stack.push_back({false, 0.0, 0.0});
                double cur_miny = 0.0, cur_maxy = h0;
                while ((int)stack.size() < 28) {
                    int i = (int)stack.size();
                    double xi = i * best_s_dx;
                    double yi = stack.back().dy + best_s_dy;
                    auto collides_same = [&](double try_y) {
                        for (int j = (int)stack.size() - 1; j >= 0; --j) {
                            if (try_y >= stack[j].dy + h0 + SAFE_KERF) continue;
                            if (polys_too_close(g0, stack[j].dx, stack[j].dy, g0, xi, try_y, SAFE_KERF)) return true;
                        }
                        return false;
                    };
                    while (collides_same(yi) && yi <= W) yi += 0.2;
                    for (double st : {0.8, 0.15}) {
                        while (yi - st >= stack.back().dy + 1.5 && !collides_same(yi - st)) yi -= st;
                    }
                    double nmaxy = max(cur_maxy, yi + h0);
                    if (nmaxy - cur_miny > W) break;
                    stack.push_back({false, xi, yi});
                    cur_maxy = nmaxy;
                }
                int k = (int)stack.size();
                bool stack_valid = (k >= 3);
                for (int a = 0; a < k && stack_valid; ++a) {
                    for (int b = a + 1; b < k && stack_valid; ++b) {
                        if (polys_too_close(g0, stack[a].dx, stack[a].dy, g0, stack[b].dx, stack[b].dy, SAFE_KERF))
                            stack_valid = false;
                    }
                }
                if (stack_valid) {
                    double minx = min(0.0, stack.back().dx), maxx = max(w0, stack.back().dx + w0);
                    double tot_w = maxx - minx, tot_h = cur_maxy - cur_miny;
                    double strip_fill = (k * pd.area) / max(1.0, tot_w * tot_h);
                    if (tot_w <= L && tot_h <= W && strip_fill >= min_req_fill) {
                        double col_ratio = (tot_h > W * 0.72) ? ((k * pd.area) / (tot_w * W)) : (strip_fill * 0.94);
                        double eff_score = 0.55 * col_ratio + 0.45 * strip_fill;
                        if (eff_score > target_slot.eff) {
                            target_slot = {eff_score, k, ang * 180.0 / PI, tot_w, tot_h, g0, g180, move(stack)};
                        }
                    }
                }
            }
        }
    }

    vector<BestStripCand> winners;
    if (best_horiz.k >= 3) winners.push_back(move(best_horiz));
    if (best_vert.k >= 3) {
        if (winners.empty() || fabs(best_vert.tot_w - winners[0].tot_w) > 15.0 || best_vert.k != winners[0].k)
            winners.push_back(move(best_vert));
    }
    if (winners.empty()) return out;

    double min_sub_fill = (pd.mbr_fill < 0.58) ? (pd.mbr_fill * 1.32) : min(0.86, pd.mbr_fill + 0.020);
    for (size_t wi = 0; wi < winners.size(); ++wi) {
        const auto& win = winners[wi];
        vector<int> k_list;
        k_list.push_back(win.k);
        if (wi == 0) {
            for (int sub_k = win.k - 1; sub_k >= 3; --sub_k) {
                if (sub_k >= win.k - 2 || sub_k == 3 || (sub_k % 2 == 0)) k_list.push_back(sub_k);
            }
        } else {
            if (win.k - 1 >= 3) k_list.push_back(win.k - 1);
            if (win.k / 2 >= 3 && win.k / 2 != win.k - 1) k_list.push_back(win.k / 2);
        }

        for (int sub_k : k_list) {
            double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
            for (int i = 0; i < sub_k; ++i) {
                const auto& p = win.stack[i];
                const PolyGeom& src = p.flipped ? win.g180 : win.g0;
                minx = min(minx, p.dx + src.minx);
                maxx = max(maxx, p.dx + src.maxx);
                miny = min(miny, p.dy + src.miny);
                maxy = max(maxy, p.dy + src.maxy);
            }
            double sw = maxx - minx, sh = maxy - miny;
            if (sw > L && sh > L) continue;
            double sfill = (sub_k * pd.area) / max(1.0, sw * sh);
            if (sfill < min_sub_fill) continue;

            vector<Variant> vars_k;
            for (int rot90 = 0; rot90 < 4; ++rot90) {
                double vw = (rot90 & 1) ? sh : sw;
                double vh = (rot90 & 1) ? sw : sh;
                if (vw > L || vh > W) continue;
                Variant v;
                v.t1 = idx;
                v.t2 = idx;
                v.count = sub_k;
                v.total_area = sub_k * pd.area;
                v.w = vw;
                v.h = vh;
                v.mbr_fill = sfill;
                v.angle_deg = win.ang + rot90 * 90.0;
                v.is_ortho_or_mbr = true;
                v.subs.reserve(sub_k);
                for (int i = 0; i < sub_k; ++i) {
                    const auto& p = win.stack[i];
                    const PolyGeom& src = p.flipped ? win.g180 : win.g0;
                    SubPiece sp;
                    sp.piece_idx = idx;
                    sp.is_circle = false;
                    sp.geom.verts.resize(src.verts.size());
                    for (size_t j = 0; j < src.verts.size(); ++j) {
                        double lx = src.verts[j].x + p.dx - minx;
                        double ly = src.verts[j].y + p.dy - miny;
                        if (rot90 == 0)      sp.geom.verts[j] = {lx, ly};
                        else if (rot90 == 1) sp.geom.verts[j] = {sh - ly, lx};
                        else if (rot90 == 2) sp.geom.verts[j] = {sw - lx, sh - ly};
                        else                 sp.geom.verts[j] = {ly, sw - lx};
                    }
                    sp.geom.build();
                    sp.minx = sp.geom.minx; sp.maxx = sp.geom.maxx;
                    sp.miny = sp.geom.miny; sp.maxy = sp.geom.maxy;
                    v.subs.push_back(move(sp));
                }
                rasterize_variant(v, step, W);
                vars_k.push_back(move(v));
            }
            if (!vars_k.empty()) out.push_back(move(vars_k));
        }
    }

    // 2D MULTI-ROW INTERLOCKED BRICKS (2x2 = 4, 2x3 = 6, 2x4 = 8):
    // Slide two identical sub-strips horizontally into each other's concave notches so adjacent columns interlock!
    if (!winners.empty() && winners[0].k >= 3 && pd.mbr_fill < 0.78) {
        const auto& win = winners[0];
        for (int row_k : {2, 3, 4}) {
            if (row_k > win.k) continue;
            vector<PlacedStripPiece> col1(win.stack.begin(), win.stack.begin() + row_k);
            double minx1 = 1e18, maxx1 = -1e18, miny1 = 1e18, maxy1 = -1e18;
            for (const auto& p : col1) {
                const PolyGeom& src = p.flipped ? win.g180 : win.g0;
                minx1 = min(minx1, p.dx + src.minx); maxx1 = max(maxx1, p.dx + src.maxx);
                miny1 = min(miny1, p.dy + src.miny); maxy1 = max(maxy1, p.dy + src.maxy);
            }
            for (auto& p : col1) { p.dx -= minx1; p.dy -= miny1; }
            double w1 = maxx1 - minx1, h1 = maxy1 - miny1;
            if (h1 > W) continue;

            // Try vertical shear dy2 in [-0.5*pitch, +0.5*pitch] and slide col2 leftward into col1!
            double pitch_est = h1 / row_k;
            double best_b_area = 1e30, best_dx2 = w1 + SAFE_KERF, best_dy2 = 0.0;
            bool found_brick = false;
            for (int s_it = -4; s_it <= 4; ++s_it) {
                double dy2 = s_it * (0.14 * pitch_est);
                double tot_h = max(h1, dy2 + h1) - min(0.0, dy2);
                if (tot_h > W) continue;
                double dx2 = w1 + SAFE_KERF + 0.5;
                auto col_hit = [&](double try_dx) {
                    for (const auto& a : col1) {
                        const PolyGeom& ga = a.flipped ? win.g180 : win.g0;
                        for (const auto& b : col1) {
                            const PolyGeom& gb = b.flipped ? win.g180 : win.g0;
                            if (polys_too_close(ga, a.dx, a.dy, gb, b.dx + try_dx, b.dy + dy2, SAFE_KERF)) return true;
                        }
                    }
                    return false;
                };
                for (double st : {8.0, 2.0, 0.4}) {
                    while (dx2 - st >= 0.35 * w1 && !col_hit(dx2 - st)) dx2 -= st;
                }
                if (col_hit(dx2)) continue;
                double tot_w = max(w1, dx2 + w1);
                if (tot_w <= L && tot_w * tot_h < best_b_area) {
                    best_b_area = tot_w * tot_h;
                    best_dx2 = dx2;
                    best_dy2 = dy2;
                    found_brick = true;
                }
            }
            double col1_fill = (row_k * pd.area) / max(1.0, w1 * h1);
            double brick_fill = (2 * row_k * pd.area) / max(1.0, best_b_area);
            // Only emit 2D brick if horizontal column-to-column nesting saves >= 2.2% over single column!
            if (found_brick && brick_fill >= col1_fill + 0.022) {
                vector<PlacedStripPiece> brick = col1;
                for (auto p : col1) { p.dx += best_dx2; p.dy += best_dy2; brick.push_back(p); }
                double bminx = 1e18, bmaxx = -1e18, bminy = 1e18, bmaxy = -1e18;
                for (const auto& p : brick) {
                    const PolyGeom& src = p.flipped ? win.g180 : win.g0;
                    bminx = min(bminx, p.dx + src.minx); bmaxx = max(bmaxx, p.dx + src.maxx);
                    bminy = min(bminy, p.dy + src.miny); bmaxy = max(bmaxy, p.dy + src.maxy);
                }
                double bw = bmaxx - bminx, bh = bmaxy - bminy;
                vector<Variant> bvars;
                for (int rot90 = 0; rot90 < 4; ++rot90) {
                    double vw = (rot90 & 1) ? bh : bw;
                    double vh = (rot90 & 1) ? bw : bh;
                    if (vw > L || vh > W) continue;
                    Variant v;
                    v.t1 = idx; v.t2 = idx; v.count = 2 * row_k;
                    v.total_area = v.count * pd.area;
                    v.w = vw; v.h = vh; v.mbr_fill = (v.total_area) / max(1.0, bw * bh);
                    v.angle_deg = win.ang + rot90 * 90.0;
                    v.is_ortho_or_mbr = true;
                    v.subs.reserve(v.count);
                    for (const auto& p : brick) {
                        const PolyGeom& src = p.flipped ? win.g180 : win.g0;
                        SubPiece sp;
                        sp.piece_idx = idx; sp.is_circle = false;
                        sp.geom.verts.resize(src.verts.size());
                        for (size_t j = 0; j < src.verts.size(); ++j) {
                            double lx = src.verts[j].x + p.dx - bminx;
                            double ly = src.verts[j].y + p.dy - bminy;
                            if (rot90 == 0)      sp.geom.verts[j] = {lx, ly};
                            else if (rot90 == 1) sp.geom.verts[j] = {bh - ly, lx};
                            else if (rot90 == 2) sp.geom.verts[j] = {bw - lx, bh - ly};
                            else                 sp.geom.verts[j] = {ly, bw - lx};
                        }
                        sp.geom.build();
                        sp.minx = sp.geom.minx; sp.maxx = sp.geom.maxx;
                        sp.miny = sp.geom.miny; sp.maxy = sp.geom.maxy;
                        v.subs.push_back(move(sp));
                    }
                    rasterize_variant(v, step, W);
                    bvars.push_back(move(v));
                }
                if (!bvars.empty()) out.push_back(move(bvars));
            }
        }
    }
    return out;
}

vector<Variant> build_hetero_strip(const PieceDef& pd1, int idx1,
                                   const PieceDef& pd2, int idx2,
                                   double step, double L, double W) {
    vector<Variant> out;
    if (pd1.is_circle || pd2.is_circle || pd1.area < 4500.0 || pd2.area < 4500.0) return out;
    double ratio = max(pd1.area, pd2.area) / min(pd1.area, pd2.area);
    if (ratio > 1.85) return out;

    auto rot_geom = [](const PieceDef& p, double rad) {
        double c = cos(rad), s = sin(rad);
        PolyGeom g;
        g.verts.resize(p.vertices.size());
        double minx = 1e18, miny = 1e18;
        for (size_t i = 0; i < p.vertices.size(); ++i) {
            g.verts[i] = {c * p.vertices[i].x - s * p.vertices[i].y,
                          s * p.vertices[i].x + c * p.vertices[i].y};
            minx = min(minx, g.verts[i].x);
            miny = min(miny, g.verts[i].y);
        }
        for (auto& pt : g.verts) { pt.x -= minx; pt.y -= miny; }
        g.build();
        return g;
    };

    double ang1 = pd1.mbr_angle_deg * PI / 180.0;
    PolyGeom gA = rot_geom(pd1, ang1);
    if (gA.maxx < gA.maxy) { ang1 += 0.5 * PI; gA = rot_geom(pd1, ang1); }

    double ang2_base = pd2.mbr_angle_deg * PI / 180.0;
    PolyGeom gB_test = rot_geom(pd2, ang2_base);
    if (gB_test.maxx < gB_test.maxy) ang2_base += 0.5 * PI;

    struct HPiece { bool isB = false; double dx = 0.0, dy = 0.0; };
    double best_score = 0.0;
    int best_pairs = 0;
    PolyGeom best_gB;
    vector<HPiece> best_stack;

    for (int flipB = 0; flipB < 2; ++flipB) {
        PolyGeom gB = rot_geom(pd2, ang2_base + (flipB ? PI : 0.0));
        double wA = gA.maxx, hA = gA.maxy;
        double wB = gB.maxx, hB = gB.maxy;
        if (max(wA, wB) > L || hA + hB > W * 1.2) continue;

        double best_dx = 0.0, best_y1 = 0.0, best_dens = -1.0;
        for (int ix = -48; ix <= 48; ix += 8) {
            double dx = (double)ix;
            double pw = max(wA, dx + wB) - min(0.0, dx);
            if (pw > L) continue;
            double y1 = hA + SAFE_KERF + 0.5;
            double min_y1 = -0.25 * hB;
            for (double st : {4.0, 0.8, 0.2}) {
                while (y1 - st >= min_y1 && !polys_too_close(gA, 0.0, 0.0, gB, dx, y1 - st, SAFE_KERF)) y1 -= st;
            }
            double y2 = max(hA, y1 + hB) + SAFE_KERF + 0.5;
            double min_y2 = max(0.25 * hA, y1 + 0.2 * hB);
            for (double st : {4.0, 0.8, 0.2}) {
                while (y2 - st >= min_y2 &&
                       !polys_too_close(gA, 0.0, 0.0, gA, 0.0, y2 - st, SAFE_KERF) &&
                       !polys_too_close(gB, dx, y1, gA, 0.0, y2 - st, SAFE_KERF)) y2 -= st;
            }
            double dens = (pd1.area + pd2.area) / (max(1.0, y2) * pw);
            if (dens > best_dens) { best_dens = dens; best_dx = dx; best_y1 = y1; }
        }
        if (best_dens <= 0.0) continue;

        double dx = best_dx;
        vector<HPiece> stack;
        stack.push_back({false, 0.0, 0.0});
        double cur_miny = 0.0, cur_maxy = hA;
        if (max(cur_maxy, best_y1 + hB) - min(cur_miny, best_y1) <= W) {
            stack.push_back({true, dx, best_y1});
            cur_miny = min(cur_miny, best_y1);
            cur_maxy = max(cur_maxy, best_y1 + hB);
        }
        while ((int)stack.size() < 20) {
            int i = (int)stack.size();
            bool isB = (i % 2 != 0);
            const PolyGeom& gi = isB ? gB : gA;
            double xi = isB ? dx : 0.0;
            double hi = isB ? hB : hA;
            double yi = cur_maxy + SAFE_KERF + 0.5;
            auto col_st = [&](double try_y) {
                for (int j = (int)stack.size() - 1; j >= 0; --j) {
                    const auto& pj = stack[j];
                    const PolyGeom& gj = pj.isB ? gB : gA;
                    if (try_y >= pj.dy + gj.maxy + SAFE_KERF) continue;
                    if (polys_too_close(gj, pj.dx, pj.dy, gi, xi, try_y, SAFE_KERF)) return true;
                }
                return false;
            };
            for (double st : {4.0, 0.8, 0.2}) {
                while (yi - st >= cur_miny && !col_st(yi - st)) yi -= st;
            }
            double nminy = min(cur_miny, yi), nmaxy = max(cur_maxy, yi + hi);
            if (nmaxy - nminy > W) break;
            stack.push_back({isB, xi, yi});
            cur_miny = nminy; cur_maxy = nmaxy;
        }
        // Keep even count (pairs of A + B)
        if (stack.size() % 2 != 0) stack.pop_back();
        int pairs_k = (int)stack.size() / 2;
        if (pairs_k < 2) continue;

        double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
        for (const auto& p : stack) {
            const PolyGeom& src = p.isB ? gB : gA;
            minx = min(minx, p.dx + src.minx); maxx = max(maxx, p.dx + src.maxx);
            miny = min(miny, p.dy + src.miny); maxy = max(maxy, p.dy + src.maxy);
        }
        double tot_w = maxx - minx, tot_h = maxy - miny;
        if (tot_w > L || tot_h > W) continue;
        double tot_area = pairs_k * (pd1.area + pd2.area);
        double avg_fill = (pd1.area * pd1.mbr_fill + pd2.area * pd2.mbr_fill) / (pd1.area + pd2.area);
        double hfill = tot_area / max(1.0, tot_w * tot_h);
        double min_h_fill = (avg_fill < 0.58) ? (avg_fill * 1.35) : max(0.74, avg_fill + 0.030);
        if (hfill < min_h_fill) continue;
        double sc = 0.6 * (tot_area / (tot_w * W)) + 0.4 * hfill;
        if (sc > best_score) {
            best_score = sc;
            best_pairs = pairs_k;
            best_gB = gB;
            best_stack = move(stack);
        }
    }

    if (best_pairs < 2) return out;
    double minx = 1e18, maxx = -1e18, miny = 1e18, maxy = -1e18;
    for (const auto& p : best_stack) {
        const PolyGeom& src = p.isB ? best_gB : gA;
        minx = min(minx, p.dx + src.minx); maxx = max(maxx, p.dx + src.maxx);
        miny = min(miny, p.dy + src.miny); maxy = max(maxy, p.dy + src.maxy);
    }
    double sw = maxx - minx, sh = maxy - miny;
    double tot_area = best_pairs * (pd1.area + pd2.area);

    for (int rot90 = 0; rot90 < 4; ++rot90) {
        double vw = (rot90 & 1) ? sh : sw;
        double vh = (rot90 & 1) ? sw : sh;
        if (vw > L || vh > W) continue;
        Variant v;
        v.t1 = idx1; v.t2 = idx2;
        v.count = best_pairs * 2;
        v.total_area = tot_area;
        v.w = vw; v.h = vh;
        v.mbr_fill = tot_area / max(1.0, sw * sh);
        v.angle_deg = rot90 * 90.0;
        v.is_ortho_or_mbr = true;
        v.subs.reserve(v.count);
        for (const auto& p : best_stack) {
            const PolyGeom& src = p.isB ? best_gB : gA;
            SubPiece sp;
            sp.piece_idx = p.isB ? idx2 : idx1;
            sp.is_circle = false;
            sp.geom.verts.resize(src.verts.size());
            for (size_t j = 0; j < src.verts.size(); ++j) {
                double lx = src.verts[j].x + p.dx - minx;
                double ly = src.verts[j].y + p.dy - miny;
                if (rot90 == 0)      sp.geom.verts[j] = {lx, ly};
                else if (rot90 == 1) sp.geom.verts[j] = {sh - ly, lx};
                else if (rot90 == 2) sp.geom.verts[j] = {sw - lx, sh - ly};
                else                 sp.geom.verts[j] = {ly, sw - lx};
            }
            sp.geom.build();
            sp.minx = sp.geom.minx; sp.maxx = sp.geom.maxx;
            sp.miny = sp.geom.miny; sp.maxy = sp.geom.maxy;
            v.subs.push_back(move(sp));
        }
        rasterize_variant(v, step, W);
        out.push_back(move(v));
    }
    return out;
}

// ---------------- Sheet Bitset ----------------
struct SheetBitset {
    int GW = 0, GH = 0, WPR = 0;
    double step = 2.0;
    vector<uint64_t> bits;
    vector<int> row_max_gx; // tracks rightmost occupied cell per row for instant O(1) frontier jump!

    void init(double L, double W, double st) {
        step = st;
        GW = (int)ceil(L / step) + 2;
        GH = (int)ceil(W / step) + 2;
        WPR = (GW + 63) / 64;
        bits.assign((size_t)GH * WPR, 0ULL);
        row_max_gx.assign(GH, -1);
    }

    inline bool get_bit(int gx, int gy) const {
        if (gx < 0 || gx >= GW || gy < 0 || gy >= GH) return true;
        return (bits[(size_t)gy * WPR + (gx >> 6)] >> (gx & 63)) & 1ULL;
    }

    // Exact 64-bit 3-anchor bitscan: jumps over solid regions in O(1) CPU instructions with ZERO false skips!
    inline int next_anchor_free_gx(const Variant& v, int gx, int cutoff_gx, int gy) const {
        if (v.n_anchors == 0) return gx;
        while (gx <= cutoff_gx) {
            uint64_t occ = 0ULL;
            int valid_bits = 64;
            for (int k = 0; k < v.n_anchors; ++k) {
                int tx = gx + v.ax[k];
                int ty = gy + v.ay[k];
                int b = tx & 63;
                occ |= (bits[(size_t)ty * WPR + (tx >> 6)] >> b);
                if (64 - b < valid_bits) valid_bits = 64 - b;
            }
            uint64_t mask = (valid_bits == 64) ? ~0ULL : ((1ULL << valid_bits) - 1ULL);
            uint64_t free_bits = (~occ) & mask;
            if (free_bits == 0ULL) {
                gx += valid_bits;
            } else {
                gx += __builtin_ctzll(free_bits);
                return gx;
            }
        }
        return gx;
    }

    inline int prev_anchor_free_gx(const Variant& v, int gx, int cutoff_gx, int gy) const {
        if (v.n_anchors == 0) return gx;
        while (gx >= cutoff_gx) {
            uint64_t occ = 0ULL;
            int valid_bits = 64;
            for (int k = 0; k < v.n_anchors; ++k) {
                int tx = gx + v.ax[k];
                int ty = gy + v.ay[k];
                int b = tx & 63;
                // Align bit `b` to MSB (bit 63) so __builtin_clzll scans leftward!
                occ |= (bits[(size_t)ty * WPR + (tx >> 6)] << (63 - b));
                if (b + 1 < valid_bits) valid_bits = b + 1;
            }
            uint64_t mask = (valid_bits == 64) ? ~0ULL : (((1ULL << valid_bits) - 1ULL) << (64 - valid_bits));
            uint64_t free_bits = (~occ) & mask;
            if (free_bits == 0ULL) {
                gx -= valid_bits;
            } else {
                gx -= __builtin_clzll(free_bits);
                return gx;
            }
        }
        return gx;
    }

    inline bool collides(const Variant& v, int gx, int gy) const {
        int word_shift = gx >> 6;
        int bit_shift = gx & 63;
        if (bit_shift == 0) {
            for (const auto& r : v.runs) {
                const uint64_t* row = &bits[(size_t)(gy + r.y) * WPR];
                if (row[word_shift + r.widx] & r.bits) return true;
            }
        } else {
            int inv_shift = 64 - bit_shift;
            for (const auto& r : v.runs) {
                const uint64_t* row = &bits[(size_t)(gy + r.y) * WPR];
                int idx = word_shift + r.widx;
                if (row[idx] & (r.bits << bit_shift)) return true;
                uint64_t hi = r.bits >> inv_shift;
                if (hi && (idx + 1 < WPR) && (row[idx + 1] & hi)) return true;
            }
        }
        return false;
    }

    void stamp(const Variant& v, int gx, int gy) {
        int word_shift = gx >> 6;
        int bit_shift = gx & 63;
        for (const auto& r : v.runs) {
            int y = gy + r.y;
            if (y < 0 || y >= GH) continue;
            int idx = word_shift + r.widx;
            if (bit_shift == 0) {
                if (idx >= 0 && idx < WPR) bits[(size_t)y * WPR + idx] |= r.bits;
            } else {
                int inv_shift = 64 - bit_shift;
                if (idx >= 0 && idx < WPR) bits[(size_t)y * WPR + idx] |= (r.bits << bit_shift);
                uint64_t hi = r.bits >> inv_shift;
                if (hi && idx + 1 >= 0 && idx + 1 < WPR) bits[(size_t)y * WPR + idx + 1] |= hi;
            }
            int msb = 63 - __builtin_clzll(r.bits);
            int rx = gx + (r.widx << 6) + msb;
            if (rx > row_max_gx[y]) row_max_gx[y] = rx;
        }
    }

    void stamp_placed_sub(const PlacedSub& ps) {
        int gx0 = max(0, (int)floor(ps.minx / step));
        int gx1 = min(GW - 1, (int)ceil(ps.maxx / step));
        int gy0 = max(0, (int)floor(ps.miny / step));
        int gy1 = min(GH - 1, (int)ceil(ps.maxy / step));
        for (int gy = gy0; gy <= gy1; ++gy) {
            double py = (gy + 0.5) * step;
            for (int gx = gx0; gx <= gx1; ++gx) {
                double px = (gx + 0.5) * step;
                bool in = false;
                if (ps.is_circle) {
                    double dx = px - (ps.dx + ps.radius), dy = py - (ps.dy + ps.radius);
                    in = (dx * dx + dy * dy <= ps.radius * ps.radius);
                } else {
                    in = point_in_poly(px - ps.dx, py - ps.dy, ps.geom_ptr->verts);
                }
                if (in) {
                    bits[(size_t)gy * WPR + (gx >> 6)] |= (1ULL << (gx & 63));
                    if (gx > row_max_gx[gy]) row_max_gx[gy] = gx;
                }
            }
        }
    }

    int contact_score(const Variant& v, int gx, int gy) const {
        int c = 0;
        for (const auto& hc : v.halo_cells) {
            if (get_bit(gx + hc.first, gy + hc.second)) c++;
        }
        return c;
    }
};

// ---------------- Spatial Grid for Exact Vector Checking ----------------
struct SpatialChecker {
    double L, W;
    double cell_size = 150.0;
    int nx, ny;
    vector<vector<int>> buckets;
    vector<PlacedSub> placed;

    SpatialChecker(double L_, double W_) : L(L_), W(W_) {
        nx = (int)ceil(L / cell_size) + 1;
        ny = (int)ceil(W / cell_size) + 1;
        buckets.resize((size_t)nx * ny);
    }

    void clear_and_rebuild(const vector<PlacedSub>& items) {
        for (auto& b : buckets) b.clear();
        placed.clear();
        placed.reserve(items.size());
        for (const auto& ps : items) add_sub(ps);
    }

    void add_sub(const PlacedSub& ps) {
        int id = (int)placed.size();
        placed.push_back(ps);
        int x0 = max(0, (int)floor((ps.minx - SAFE_KERF) / cell_size));
        int x1 = min(this->nx - 1, (int)floor((ps.maxx + SAFE_KERF) / cell_size));
        int y0 = max(0, (int)floor((ps.miny - SAFE_KERF) / cell_size));
        int y1 = min(this->ny - 1, (int)floor((ps.maxy + SAFE_KERF) / cell_size));
        for (int by = y0; by <= y1; ++by)
            for (int bx = x0; bx <= x1; ++bx)
                buckets[(size_t)by * this->nx + bx].push_back(id);
    }

    void add_variant(const Variant& v, double x, double y) {
        for (const auto& sp : v.subs) {
            PlacedSub ps;
            ps.piece_idx = sp.piece_idx;
            ps.is_circle = sp.is_circle;
            ps.radius = sp.radius;
            ps.geom_ptr = &sp.geom;
            ps.dx = x + (sp.is_circle ? sp.ox : 0.0);
            ps.dy = y + (sp.is_circle ? sp.oy : 0.0);
            ps.minx = x + sp.minx;
            ps.miny = y + sp.miny;
            ps.maxx = x + sp.maxx;
            ps.maxy = y + sp.maxy;
            ps.w = sp.maxx - sp.minx;
            ps.h = sp.maxy - sp.miny;
            add_sub(ps);
        }
    }

    mutable vector<int> seen;
    mutable int stamp_id = 0;

    bool is_valid(const Variant& v, double x, double y, double min_gap = SAFE_KERF) const {
        if (x < 0.0 || y < 0.0 || x + v.w > L || y + v.h > W) return false;
        if (seen.size() < placed.size()) seen.resize(placed.size(), 0);

        for (const auto& sp : v.subs) {
            double minx = x + sp.minx, miny = y + sp.miny;
            double maxx = x + sp.maxx, maxy = y + sp.maxy;
            stamp_id++;
            int x0 = max(0, (int)floor((minx - min_gap) / cell_size));
            int x1 = min(this->nx - 1, (int)floor((maxx + min_gap) / cell_size));
            int y0 = max(0, (int)floor((miny - min_gap) / cell_size));
            int y1 = min(this->ny - 1, (int)floor((maxy + min_gap) / cell_size));
            for (int by = y0; by <= y1; ++by) {
                for (int bx = x0; bx <= x1; ++bx) {
                    for (int id : buckets[(size_t)by * this->nx + bx]) {
                        if (seen[id] == stamp_id) continue;
                        seen[id] = stamp_id;
                        const PlacedSub& o = placed[id];
                        if (maxx + min_gap <= o.minx || o.maxx + min_gap <= minx ||
                            maxy + min_gap <= o.miny || o.maxy + min_gap <= miny) continue;
                        if (!sp.is_circle && !o.is_circle) {
                            if (polys_too_close(sp.geom, x, y, *o.geom_ptr, o.dx, o.dy, min_gap)) return false;
                        } else if (sp.is_circle && o.is_circle) {
                            double ddx = (x + sp.ox + sp.radius) - (o.dx + o.radius);
                            double ddy = (y + sp.oy + sp.radius) - (o.dy + o.radius);
                            double thr = sp.radius + o.radius + min_gap;
                            if (ddx * ddx + ddy * ddy < thr * thr) return false;
                        } else if (!sp.is_circle && o.is_circle) {
                            if (poly_circle_too_close(sp.geom, x, y, o.dx + o.radius, o.dy + o.radius, o.radius, min_gap)) return false;
                        } else {
                            if (poly_circle_too_close(*o.geom_ptr, o.dx, o.dy, x + sp.ox + sp.radius, y + sp.oy + sp.radius, sp.radius, min_gap)) return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    bool is_sub_valid_ignore(int ignore_id, const PlacedSub& ps, double new_dx, double new_dy, double x_bound) const {
        double ddx = new_dx - ps.dx, ddy = new_dy - ps.dy;
        double minx = ps.minx + ddx, maxx = ps.maxx + ddx;
        double miny = ps.miny + ddy, maxy = ps.maxy + ddy;
        if (minx < 0.0 || maxx > x_bound || miny < 0.0 || maxy > W) return false;
        if (seen.size() < placed.size()) seen.resize(placed.size(), 0);
        stamp_id++;

        int x0 = max(0, (int)floor((minx - SAFE_KERF) / cell_size));
        int x1 = min(this->nx - 1, (int)floor((maxx + SAFE_KERF) / cell_size));
        int y0 = max(0, (int)floor((miny - SAFE_KERF) / cell_size));
        int y1 = min(this->ny - 1, (int)floor((maxy + SAFE_KERF) / cell_size));
        for (int by = y0; by <= y1; ++by) {
            for (int bx = x0; bx <= x1; ++bx) {
                for (int id : buckets[(size_t)by * this->nx + bx]) {
                    if (id == ignore_id || seen[id] == stamp_id) continue;
                    seen[id] = stamp_id;
                    const PlacedSub& o = placed[id];
                    if (maxx + SAFE_KERF <= o.minx || o.maxx + SAFE_KERF <= minx ||
                        maxy + SAFE_KERF <= o.miny || o.maxy + SAFE_KERF <= miny) continue;
                    if (!ps.is_circle && !o.is_circle) {
                        if (polys_too_close(*ps.geom_ptr, new_dx, new_dy, *o.geom_ptr, o.dx, o.dy, SAFE_KERF)) return false;
                    } else if (ps.is_circle && o.is_circle) {
                        double rx = (new_dx + ps.radius) - (o.dx + o.radius);
                        double ry = (new_dy + ps.radius) - (o.dy + o.radius);
                        double thr = ps.radius + o.radius + SAFE_KERF;
                        if (rx * rx + ry * ry < thr * thr) return false;
                    } else if (!ps.is_circle && o.is_circle) {
                        if (poly_circle_too_close(*ps.geom_ptr, new_dx, new_dy, o.dx + o.radius, o.dy + o.radius, o.radius, SAFE_KERF)) return false;
                    } else {
                        if (poly_circle_too_close(*o.geom_ptr, o.dx, o.dy, new_dx + ps.radius, new_dy + ps.radius, ps.radius, SAFE_KERF)) return false;
                    }
                }
            }
        }
        return true;
    }

    void compact(const Variant& v, double& x, double& y, int x_dir, int y_dir) const {
        auto slide = [&](double dx, double dy, double max_dist) -> double {
            if (max_dist <= 0.0) return 0.0;
            double st = min(16.0, max_dist), cur = 0.0;
            while (st >= 0.06) {
                double nxt = cur + st;
                if (nxt <= max_dist && is_valid(v, x + dx * nxt, y + dy * nxt)) cur = nxt;
                else st *= 0.5;
            }
            x += dx * cur;
            y += dy * cur;
            return cur;
        };
        // 3-round staircase + diagonal slide so tapered/concave legs slide deep along angled seams!
        for (int round = 0; round < 3; ++round) {
            double moved = 0.0;
            double x_lim = (x_dir < 0) ? x : (L - v.w - x);
            moved += slide((double)x_dir, 0.0, x_lim);
            double y_lim = (y_dir < 0) ? y : (W - v.h - y);
            moved += slide(0.0, (double)y_dir, y_lim);
            moved += slide(0.70710678 * x_dir, 0.70710678 * y_dir, 24.0);
            if (moved < 0.05) break;
        }
        double x_lim = (x_dir < 0) ? x : (L - v.w - x);
        slide((double)x_dir, 0.0, x_lim);
    }
};

struct UnitGroup {
    int t1 = 0, t2 = -1;
    int count = 1;
    double total_area = 0.0;
    bool is_main = true;
    vector<Variant> vars;
};

double jostle_compact(vector<PlacedSub>& items, double L_virt, double W,
                      chrono::steady_clock::time_point deadline,
                      const vector<UnitGroup>* rot_units = nullptr,
                      const vector<int>* single_of_type = nullptr,
                      const Problem* prob = nullptr) {
    int m = (int)items.size();
    if (m == 0) return 0.0;
    SpatialChecker sp(L_virt, W);

    auto run_sweep = [&](int x_dir, int y_dir, double x_wall, bool try_rot = false) {
        if (chrono::steady_clock::now() >= deadline) return;
        sp.clear_and_rebuild(items);
        vector<int> order(m);
        iota(order.begin(), order.end(), 0);
        if (x_dir < 0) sort(order.begin(), order.end(), [&](int a, int b) { return sp.placed[a].minx < sp.placed[b].minx; });
        else sort(order.begin(), order.end(), [&](int a, int b) { return sp.placed[a].maxx > sp.placed[b].maxx; });

        for (int k = 0; k < m; ++k) {
            if ((k & 15) == 0 && chrono::steady_clock::now() >= deadline) break;
            int idx = order[k];
            // Micro-Rotation Unsticking during Jostle: let pieces rotate +-2.5 / +-5 / 180 deg to unlock tight cavities!
            if (try_rot && rot_units && single_of_type && !sp.placed[idx].is_circle && x_dir < 0) {
                int u_s = (*single_of_type)[sp.placed[idx].piece_idx];
                const auto& svars = (*rot_units)[u_s].vars;
                double cx = 0.5 * (sp.placed[idx].minx + sp.placed[idx].maxx);
                double cy = 0.5 * (sp.placed[idx].miny + sp.placed[idx].maxy);
                PlacedSub best_r = sp.placed[idx];
                bool rot_imp = false;
                for (size_t vi = 0; vi < svars.size(); ++vi) {
                    const auto& sub = svars[vi].subs[0];
                    if (&sub.geom == sp.placed[idx].geom_ptr) continue;
                    double nw = sub.maxx - sub.minx, nh = sub.maxy - sub.miny;
                    if (nw >= best_r.w - 0.8 && vi < 8) continue; // only test narrower or micro-tilted poses!
                    double nx = max(0.0, min(x_wall - nw, cx - 0.5 * nw - 1.5));
                    double ny = max(0.0, min(W - nh, cy - 0.5 * nh));
                    if (nx + nw >= best_r.maxx - 0.4) continue;
                    PlacedSub cand = sp.placed[idx];
                    cand.geom_ptr = &sub.geom;
                    cand.w = nw; cand.h = nh;
                    cand.dx = nx; cand.dy = ny;
                    cand.minx = nx; cand.maxx = nx + nw;
                    cand.miny = ny; cand.maxy = ny + nh;
                    if (sp.is_sub_valid_ignore(idx, cand, nx, ny, x_wall)) {
                        best_r = cand;
                        rot_imp = true;
                    }
                }
                if (rot_imp) sp.placed[idx] = best_r;
            }
            auto slide_one = [&](double vx, double vy, double max_step) {
                double st = max_step;
                for (int it = 0; it < 16 && st >= 0.2; ++it) {
                    double nx = sp.placed[idx].dx + vx * st;
                    double ny = sp.placed[idx].dy + vy * st;
                    if (sp.is_sub_valid_ignore(idx, sp.placed[idx], nx, ny, x_wall)) {
                        double ddx = nx - sp.placed[idx].dx, ddy = ny - sp.placed[idx].dy;
                        sp.placed[idx].dx = nx; sp.placed[idx].dy = ny;
                        sp.placed[idx].minx += ddx; sp.placed[idx].maxx += ddx;
                        sp.placed[idx].miny += ddy; sp.placed[idx].maxy += ddy;
                    } else st *= 0.5;
                }
            };
            double old_minx = sp.placed[idx].minx, old_miny = sp.placed[idx].miny;
            slide_one((double)x_dir, 0.0, 64.0);
            int yd = (y_dir == 0) ? ((sp.placed[idx].miny < W - sp.placed[idx].maxy) ? -1 : 1) : y_dir;
            slide_one(0.0, (double)yd, 32.0);
            slide_one(0.70710678 * x_dir, 0.70710678 * yd, 24.0);
            slide_one(0.70710678 * x_dir, -0.70710678 * yd, 16.0);
            slide_one((double)x_dir, 0.0, 20.0);

            if (fabs(sp.placed[idx].minx - old_minx) > 1e-4 || fabs(sp.placed[idx].miny - old_miny) > 1e-4) {
                const auto& ps = sp.placed[idx];
                int x0 = max(0, (int)floor((ps.minx - SAFE_KERF) / sp.cell_size));
                int x1 = min(sp.nx - 1, (int)floor((ps.maxx + SAFE_KERF) / sp.cell_size));
                int y0 = max(0, (int)floor((ps.miny - SAFE_KERF) / sp.cell_size));
                int y1 = min(sp.ny - 1, (int)floor((ps.maxy + SAFE_KERF) / sp.cell_size));
                for (int by = y0; by <= y1; ++by)
                    for (int bx = x0; bx <= x1; ++bx)
                        sp.buckets[(size_t)by * sp.nx + bx].push_back(idx);
            }
        }
        items = sp.placed;
    };

    double best_max_x = 1e18;
    vector<PlacedSub> best_items = items;
    auto normalize_and_track = [&]() {
        double gmin = 1e18, gmax = 0.0;
        for (const auto& p : items) { gmin = min(gmin, p.minx); gmax = max(gmax, p.maxx); }
        if (gmin > 1e-4) {
            for (auto& p : items) { p.dx -= gmin; p.minx -= gmin; p.maxx -= gmin; }
            gmax -= gmin;
        }
        if (gmax < best_max_x) { best_max_x = gmax; best_items = items; }
    };

    run_sweep(-1, -1, L_virt);
    normalize_and_track();

    int max_cycles = (best_max_x <= 6065.0) ? 2 : 1;
    for (int cycle = 0; cycle < max_cycles; ++cycle) {
        if (best_max_x <= 6000.0 || chrono::steady_clock::now() >= deadline) break;
        run_sweep(+1, +1, best_max_x);
        run_sweep(-1, +1, L_virt);
        normalize_and_track();
        if (best_max_x <= 6000.0 || chrono::steady_clock::now() >= deadline) break;
        if (cycle == 0) {
            run_sweep(-1, 0, L_virt, true);
            normalize_and_track();
        } else {
            run_sweep(+1, -1, best_max_x, false);
            run_sweep(-1, -1, L_virt, true);
            normalize_and_track();
        }
    }
    // Continuous Free-Rotation Frontier Compaction (only on ultra-tight layouts 6000 < max_x <= 6028mm):
    // Zero overhead on normal pack runs so evolutionary throughput stays at 100%, while unlocking near-misses!
    if (best_max_x > 6000.0 && best_max_x <= 6028.0 && prob && !g_no_cont_rot &&
        chrono::steady_clock::now() < deadline) {
        items = best_items;
        sp.clear_and_rebuild(items);
        vector<int> frontier;
        for (int i = 0; i < m; ++i) {
            if (!sp.placed[i].is_circle && sp.placed[i].maxx >= best_max_x - 450.0)
                frontier.push_back(i);
        }
        sort(frontier.begin(), frontier.end(), [&](int a, int b) {
            return sp.placed[a].maxx > sp.placed[b].maxx;
        });
        const double cont_d[4] = {-3.5, -1.2, 1.2, 3.5};
        PolyGeom tmp_g, win_g;
        bool any_cont = false;
        for (size_t fi = 0; fi < frontier.size() && fi < 24; ++fi) {
            if ((fi & 7) == 0 && chrono::steady_clock::now() >= deadline) break;
            int idx = frontier[fi];
            const auto& pv = prob->pieces[sp.placed[idx].piece_idx].vertices;
            if (!sp.placed[idx].geom_ptr || pv.size() < 3 || sp.placed[idx].geom_ptr->verts.size() != pv.size()) continue;
            double th0 = geom_abs_angle(pv, sp.placed[idx].geom_ptr->verts);
            double cx = 0.5 * (sp.placed[idx].minx + sp.placed[idx].maxx);
            double cy = 0.5 * (sp.placed[idx].miny + sp.placed[idx].maxy);
            PlacedSub best_r = sp.placed[idx];
            bool rot_imp = false;
            for (double dd : cont_d) {
                double nw = 0, nh = 0;
                if (!make_rotated_geom(pv, th0 + dd * PI / 180.0, L_virt, W, tmp_g, nw, nh)) continue;
                PlacedSub cand = sp.placed[idx];
                cand.geom_ptr = &tmp_g;
                cand.w = nw; cand.h = nh;
                bool ok = false;
                for (double dy_try : {0.0, -4.0, 4.0}) {
                    double nx = max(0.0, min(L_virt - nw, cx - 0.5 * nw));
                    double ny = max(0.0, min(W - nh, cy - 0.5 * nh + dy_try));
                    cand.dx = nx; cand.dy = ny;
                    cand.minx = nx; cand.maxx = nx + nw;
                    cand.miny = ny; cand.maxy = ny + nh;
                    if (sp.is_sub_valid_ignore(idx, cand, nx, ny, L_virt)) { ok = true; break; }
                }
                if (!ok) continue;
                // Binary slide left and diagonally to compact rotated pose
                auto slide_c = [&](double vx, double vy, double max_s) {
                    double st = max_s;
                    for (int it = 0; it < 12 && st >= 0.2; ++it) {
                        double nx = cand.dx + vx * st, ny = cand.dy + vy * st;
                        if (sp.is_sub_valid_ignore(idx, cand, nx, ny, L_virt)) {
                            double ddx = nx - cand.dx, ddy = ny - cand.dy;
                            cand.dx = nx; cand.dy = ny;
                            cand.minx += ddx; cand.maxx += ddx;
                            cand.miny += ddy; cand.maxy += ddy;
                        } else st *= 0.5;
                    }
                };
                slide_c(-1.0, 0.0, 48.0);
                int yd = (cand.miny < W - cand.maxy) ? -1 : 1;
                slide_c(-0.70710678, 0.70710678 * yd, 16.0);
                slide_c(-1.0, 0.0, 16.0);
                if (cand.maxx < best_r.maxx - 0.15) {
                    win_g = tmp_g;
                    best_r = cand;
                    rot_imp = true;
                }
            }
            if (rot_imp) {
                best_r.geom_ptr = g_geom_arena.add(win_g);
                sp.placed[idx] = best_r;
                any_cont = true;
                int x0 = max(0, (int)floor((best_r.minx - SAFE_KERF) / sp.cell_size));
                int x1 = min(sp.nx - 1, (int)floor((best_r.maxx + SAFE_KERF) / sp.cell_size));
                int y0 = max(0, (int)floor((best_r.miny - SAFE_KERF) / sp.cell_size));
                int y1 = min(sp.ny - 1, (int)floor((best_r.maxy + SAFE_KERF) / sp.cell_size));
                for (int by = y0; by <= y1; ++by)
                    for (int bx = x0; bx <= x1; ++bx)
                        sp.buckets[(size_t)by * sp.nx + bx].push_back(idx);
            }
        }
        if (any_cont) {
            items = sp.placed;
            run_sweep(-1, 0, L_virt, false);
            normalize_and_track();
        }
    }
    items = move(best_items);
    return best_max_x;
}

// ---------------- Sparrow-Style Guided Local Search Overlap-Separation Engine ----------------
// Compresses a slightly-too-long layout (max_x > L) into [0, L] x [0, W] and resolves ALL overlaps
// via multi-angle rotation, multi-scale local search, cavity teleportation, and GLS pair weights!
bool sparrow_separate(const Problem& prob,
                      const vector<UnitGroup>& units,
                      double coarse_step,
                      const vector<UnitGroup>& fine_units,
                      double fine_step,
                      const vector<int>& single_unit_of_type,
                      vector<PlacedSub>& items,
                      mt19937& rng,
                      chrono::steady_clock::time_point deadline,
                      const std::atomic<int>& shared_best,
                      int target_n,
                      const std::atomic<bool>* stop_flag = nullptr,
                      double* out_best_x = nullptr) {
    int m = (int)items.size();
    if (m == 0) return true;
    double cur_max_x = 0.0;
    for (const auto& p : items) cur_max_x = max(cur_max_x, p.maxx);
    if (cur_max_x <= prob.L) return true;

    // 1. Gradual Strip-Shrinking Sparrow: shrink L_cur down to prob.L in ~18mm stages
    // so each stage only introduces 3-10 collisions instead of 150 at once!
    double L_cur = cur_max_x;
    double sp_start_x = cur_max_x;
    const double cell = 150.0;
    int bnx = (int)ceil(max(L_cur, prob.L) / cell) + 1;
    int bny = (int)ceil(prob.W / cell) + 1;
    vector<vector<int>> buckets((size_t)bnx * bny);

    auto rebuild_buckets = [&]() {
        for (auto& b : buckets) b.clear();
        for (int i = 0; i < m; ++i) {
            int x0 = max(0, (int)floor((items[i].minx - SAFE_KERF) / cell));
            int x1 = min(bnx - 1, (int)floor((items[i].maxx + SAFE_KERF) / cell));
            int y0 = max(0, (int)floor((items[i].miny - SAFE_KERF) / cell));
            int y1 = min(bny - 1, (int)floor((items[i].maxy + SAFE_KERF) / cell));
            for (int by = y0; by <= y1; ++by)
                for (int bx = x0; bx <= x1; ++bx)
                    buckets[(size_t)by * bnx + bx].push_back(i);
        }
    };
    rebuild_buckets();

    auto pair_penetration = [&](int i, const PlacedSub& a, int j, const PlacedSub& b) -> double {
        if (a.maxx + SAFE_KERF <= b.minx || b.maxx + SAFE_KERF <= a.minx ||
            a.maxy + SAFE_KERF <= b.miny || b.maxy + SAFE_KERF <= a.miny) return 0.0;
        if (!a.is_circle && !b.is_circle) {
            if (!polys_too_close(*a.geom_ptr, a.dx, a.dy, *b.geom_ptr, b.dx, b.dy, SAFE_KERF)) return 0.0;
            double ox = min(a.maxx + SAFE_KERF, b.maxx + SAFE_KERF) - max(a.minx, b.minx);
            double oy = min(a.maxy + SAFE_KERF, b.maxy + SAFE_KERF) - max(a.miny, b.miny);
            double box_pen = min(ox, oy) * (0.25 * (ox + oy));
            int hits = 0;
            for (const auto& wp : a.geom_ptr->witness) {
                double wx = wp.x + a.dx, wy = wp.y + a.dy;
                if (wx >= b.minx && wx <= b.maxx && wy >= b.miny && wy <= b.maxy &&
                    point_in_poly(wx - b.dx, wy - b.dy, b.geom_ptr->verts)) hits++;
            }
            for (const auto& wp : b.geom_ptr->witness) {
                double wx = wp.x + b.dx, wy = wp.y + b.dy;
                if (wx >= a.minx && wx <= a.maxx && wy >= a.miny && wy <= a.maxy &&
                    point_in_poly(wx - a.dx, wy - a.dy, a.geom_ptr->verts)) hits++;
            }
            return max(1.0, box_pen * (0.15 + 0.25 * hits));
        } else if (a.is_circle && b.is_circle) {
            double rx = (a.dx + a.radius) - (b.dx + b.radius);
            double ry = (a.dy + a.radius) - (b.dy + b.radius);
            double thr = a.radius + b.radius + SAFE_KERF;
            double d = hypot(rx, ry);
            if (d >= thr) return 0.0;
            return max(1.0, (thr - d) * (thr - d));
        } else {
            const PlacedSub& poly = a.is_circle ? b : a;
            const PlacedSub& circ = a.is_circle ? a : b;
            if (!poly_circle_too_close(*poly.geom_ptr, poly.dx, poly.dy, circ.dx + circ.radius, circ.dy + circ.radius, circ.radius, SAFE_KERF))
                return 0.0;
            double ox = min(a.maxx + SAFE_KERF, b.maxx + SAFE_KERF) - max(a.minx, b.minx);
            double oy = min(a.maxy + SAFE_KERF, b.maxy + SAFE_KERF) - max(a.miny, b.miny);
            return max(1.0, ox * oy);
        }
    };

    bool use_gls = (m <= 600);
    vector<float> gls_w;
    if (use_gls) gls_w.assign((size_t)m * m, 1.0f);
    auto get_w = [&](int i, int j) -> double { return use_gls ? (double)gls_w[(size_t)i * m + j] : 1.0; };

    vector<int> seen(m, 0);
    int stamp = 0;

    // Local pool for continuous-rotation geometries (garbage-collected against the live items & checkpoint).
    double best_valid_x = cur_max_x;
    vector<PlacedSub> best_valid_items;
    std::deque<PolyGeom> lpool;
    vector<PolyGeom*> lfree;
    auto alloc_geom = [&](const PolyGeom& g) -> const PolyGeom* {
        if (lfree.empty() && lpool.size() >= (size_t)(3 * m + 32)) {
            std::unordered_set<const PolyGeom*> live;
            live.reserve((size_t)m * 3);
            for (const auto& it : items) live.insert(it.geom_ptr);
            for (const auto& it : best_valid_items) live.insert(it.geom_ptr);
            for (auto& pg : lpool) if (!live.count(&pg)) lfree.push_back(&pg);
        }
        if (!lfree.empty()) {
            PolyGeom* p = lfree.back();
            lfree.pop_back();
            *p = g;
            return p;
        }
        lpool.push_back(g);
        return &lpool.back();
    };
    PolyGeom cont_geom, best_geom;
    uniform_real_distribution<double> u01(0.0, 1.0);

    auto eval_cand_overlap = [&](int i, const PlacedSub& cand, double& raw_pen_out,
                                 double& push_x_out, double& push_y_out, int& col_cnt_out) -> double {
        if (cand.minx < 0.0 || cand.maxx > L_cur || cand.miny < 0.0 || cand.maxy > prob.W) return 1e18;
        stamp++;
        int x0 = max(0, (int)floor((cand.minx - SAFE_KERF) / cell));
        int x1 = min(bnx - 1, (int)floor((cand.maxx + SAFE_KERF) / cell));
        int y0 = max(0, (int)floor((cand.miny - SAFE_KERF) / cell));
        int y1 = min(bny - 1, (int)floor((cand.maxy + SAFE_KERF) / cell));
        double w_sum = 0.0, r_sum = 0.0, px = 0.0, py = 0.0;
        int cnt = 0;
        double c_cx = 0.5 * (cand.minx + cand.maxx), c_cy = 0.5 * (cand.miny + cand.maxy);
        for (int by = y0; by <= y1; ++by) {
            for (int bx = x0; bx <= x1; ++bx) {
                for (int j : buckets[(size_t)by * bnx + bx]) {
                    if (j == i || seen[j] == stamp) continue;
                    seen[j] = stamp;
                    double pen = pair_penetration(i, cand, j, items[j]);
                    if (pen > 0.0) {
                        double w = get_w(i, j);
                        w_sum += w * pen;
                        r_sum += pen;
                        cnt++;
                        double j_cx = 0.5 * (items[j].minx + items[j].maxx);
                        double j_cy = 0.5 * (items[j].miny + items[j].maxy);
                        double vx = c_cx - j_cx, vy = c_cy - j_cy;
                        double d = hypot(vx, vy);
                        if (d > 1e-3) { px += (vx / d) * pen; py += (vy / d) * pen; }
                    }
                }
            }
        }
        raw_pen_out = r_sum;
        push_x_out = px;
        push_y_out = py;
        col_cnt_out = cnt;
        return w_sum;
    };

    vector<double> piece_pen(m, 0.0);
    vector<int> colliding_list;
    int total_colliding_pieces = 0;
    auto recompute_all_colliding = [&]() {
        colliding_list.clear();
        for (int i = 0; i < m; ++i) {
            double rpen = 0, px = 0, py = 0; int cnt = 0;
            eval_cand_overlap(i, items[i], rpen, px, py, cnt);
            piece_pen[i] = rpen;
            if (cnt > 0) colliding_list.push_back(i);
        }
        total_colliding_pieces = (int)colliding_list.size();
    };

    const double radii[6] = {0.15, 0.45, 1.2, 3.2, 9.0, 24.0};
    const double dirs[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{0.7071,0.7071},{0.7071,-0.7071},{-0.7071,0.7071},{-0.7071,-0.7071}};

    auto record_valid_stage = [&]() {
        double smax = 0.0;
        for (const auto& p : items) {
            if (p.minx < 0.0 || p.miny < 0.0 || p.maxy > prob.W) return;
            smax = max(smax, p.maxx);
        }
        if (smax < L_cur) L_cur = smax;
        if (smax < best_valid_x - 0.5) {
            best_valid_x = smax;
            best_valid_items = items;
        }
    };
    auto export_checkpoint = [&]() -> bool {
        if (!best_valid_items.empty() && best_valid_x < cur_max_x - 1.0) {
            if (!lpool.empty()) {
                std::unordered_set<const PolyGeom*> local_addr;
                local_addr.reserve(lpool.size() * 2);
                for (auto& pg : lpool) local_addr.insert(&pg);
                for (auto& it : best_valid_items) {
                    if (it.geom_ptr && local_addr.count(it.geom_ptr))
                        it.geom_ptr = g_geom_arena.add(*it.geom_ptr);
                }
            }
            items = move(best_valid_items);
            if (out_best_x) *out_best_x = best_valid_x;
        }
        return false;
    };

    while (L_cur > prob.L) {
        if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n) return export_checkpoint();
        // Micro-step shrink when within 25mm of 6000mm so ultra-close layouts (6007mm!) melt smoothly without jamming!
        double gap_L = L_cur - prob.L;
        {   // diagnostics: smallest collision-free strip excess reached by any Sparrow run
            double cur = g_sp_min_gap.load(std::memory_order_relaxed);
            while (gap_L < cur && !g_sp_min_gap.compare_exchange_weak(cur, gap_L)) {}
            g_sp_shrink_sum.fetch_add((long long)llround(10.0 * max(0.0, sp_start_x - L_cur)), std::memory_order_relaxed);
            sp_start_x = L_cur;
        }
        double cap_sh = (m > 200) ? 4.5 : ((m > 120) ? 7.0 : 14.0);
        double step_shrink = (gap_L <= 15.0) ? max(1.5, gap_L * 0.35)
                           : ((gap_L <= 45.0) ? max(2.0, min(cap_sh, gap_L * 0.20)) : max(3.5, min(cap_sh, gap_L / 6.0)));
        double L_prev = L_cur;
        L_cur = max(prob.L, L_cur - step_shrink);
        // Localized right-tail squeeze in endgame (gap_L <= 22mm) so closing the last few mm
        // doesn't disturb 200+ already-interlocked pieces across the left 5000mm of the sheet!
        double anchor_x = 0.0;
        if (gap_L <= 22.0) {
            unsigned rmode = rng() % 4;
            if (rmode <= 1) anchor_x = max(0.0, L_cur - 950.0);
            else if (rmode == 2) anchor_x = max(0.0, L_cur - 50.0);
            else anchor_x = 0.0;
        } else {
            anchor_x = (rng() % 3 == 0) ? max(0.0, L_cur * 0.20) : 0.0;
        }
        double old_span = max(1.0, L_prev - anchor_x);
        double new_span = max(1.0, (L_cur - 0.15) - anchor_x);
        double sc = new_span / old_span;
        for (auto& p : items) {
            if (p.minx > anchor_x) {
                double nx = max(0.0, min(L_cur - p.w, anchor_x + (p.minx - anchor_x) * sc));
                double ddx = nx - p.minx;
                p.dx += ddx; p.minx += ddx; p.maxx += ddx;
            } else if (p.maxx > L_cur) {
                double ddx = max(-p.minx, (L_cur - p.w) - p.minx);
                p.dx += ddx; p.minx += ddx; p.maxx += ddx;
            }
        }
        if (use_gls) fill(gls_w.begin(), gls_w.end(), 1.0f);
        rebuild_buckets();
        recompute_all_colliding();
        if (total_colliding_pieces == 0) { record_valid_stage(); continue; }

        // Simultaneous Multi-Body Force-Directed Relaxation scaled smoothly to shrink step!
        double mag_hi = min(3.0, max(0.6, step_shrink * 0.18));
        for (int f_it = 0; f_it < 28 && total_colliding_pieces > 4; ++f_it) {
            if ((f_it & 7) == 0 && (chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n)) return export_checkpoint();
            double mag = mag_hi - (mag_hi - 0.25) * (f_it / 28.0);
            vector<pair<int, pair<double, double>>> deltas;
            deltas.reserve(colliding_list.size());
            for (int ci : colliding_list) {
                double rp = 0, px = 0, py = 0; int cnt = 0;
                eval_cand_overlap(ci, items[ci], rp, px, py, cnt);
                double pl = hypot(px, py);
                if (pl > 1e-4) {
                    deltas.push_back({ci, {(px / pl) * mag, (py / pl) * mag}});
                }
            }
            for (const auto& d : deltas) {
                PlacedSub& p = items[d.first];
                double nx = max(0.0, min(L_cur - p.w, p.minx + d.second.first));
                double ny = max(0.0, min(prob.W - p.h, p.miny + d.second.second));
                double ddx = nx - p.minx, ddy = ny - p.miny;
                p.dx += ddx; p.minx += ddx; p.maxx += ddx;
                p.dy += ddy; p.miny += ddy; p.maxy += ddy;
            }
            if ((f_it & 3) == 3) {
                rebuild_buckets();
                recompute_all_colliding();
            }
        }
        rebuild_buckets();
        recompute_all_colliding();
        if (total_colliding_pieces == 0) { record_valid_stage(); continue; }

        bool stage_ok = false;
        for (int step_it = 0; step_it < 3600; ++step_it) {
            if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n) return export_checkpoint();
            if ((step_it & 7) == 0) {
                recompute_all_colliding();
                if (total_colliding_pieces == 0) { stage_ok = true; break; }
                // Exact Fine-Grid + Free-Rotation Bitset Cavity Rescue with Minimal Conflict Victim Selection!
                if (total_colliding_pieces <= 28 && step_it >= 16 && (step_it == 16 || step_it % 480 == 0)) {
                    // Build conflict edges among colliding_list and extract a minimal victim set (prefer smaller area)
                    // so only <=1 piece per colliding pair is ripped out instead of both!
                    int nc = (int)colliding_list.size();
                    vector<pair<int, int>> c_edges;
                    vector<int> deg(nc, 0);
                    for (int a = 0; a < nc; ++a) {
                        for (int b = a + 1; b < nc; ++b) {
                            if (pair_penetration(colliding_list[a], items[colliding_list[a]],
                                                 colliding_list[b], items[colliding_list[b]]) > 0.0) {
                                c_edges.push_back({a, b});
                                deg[a]++; deg[b]++;
                            }
                        }
                    }
                    vector<uint8_t> is_col(m, 0), rem_c(nc, 0);
                    while (true) {
                        int pick = -1;
                        for (int a = 0; a < nc; ++a) {
                            if (rem_c[a] || deg[a] <= 0) continue;
                            if (pick == -1 || deg[a] > deg[pick] ||
                                (deg[a] == deg[pick] &&
                                 prob.pieces[items[colliding_list[a]].piece_idx].area <
                                 prob.pieces[items[colliding_list[pick]].piece_idx].area)) {
                                pick = a;
                            }
                        }
                        if (pick == -1) break;
                        rem_c[pick] = 1;
                        is_col[colliding_list[pick]] = 1;
                        for (const auto& e : c_edges) {
                            if (e.first == pick && !rem_c[e.second]) deg[e.second]--;
                            else if (e.second == pick && !rem_c[e.first]) deg[e.first]--;
                        }
                    }
                    const auto& rescue_units = fine_units.empty() ? units : fine_units;
                    double rstep = fine_units.empty() ? coarse_step : fine_step;
                    vector<PlacedSub> kept, rescued;
                    for (int k = 0; k < m; ++k) {
                        if (!is_col[k]) kept.push_back(items[k]);
                        else rescued.push_back(items[k]);
                    }
                    jostle_compact(kept, L_cur, prob.W, deadline);
                    SheetBitset rsheet; rsheet.init(L_cur, prob.W, rstep);
                    SpatialChecker rck(L_cur, prob.W);
                    for (const auto& kp : kept) { rck.add_sub(kp); rsheet.stamp_placed_sub(kp); }
                    SheetBitset csheet;
                    bool csheet_ready = false;
                    sort(rescued.begin(), rescued.end(), [&](const PlacedSub& a, const PlacedSub& b) {
                        return prob.pieces[a.piece_idx].area > prob.pieces[b.piece_idx].area;
                    });
                    bool all_fit = true;
                    for (const auto& rp : rescued) {
                        if (chrono::steady_clock::now() >= deadline) { all_fit = false; break; }
                        int u_s = single_unit_of_type[rp.piece_idx];
                        const auto& svars = rescue_units[u_s].vars;
                        bool placed_one = false;
                        for (int vi = 0; vi < (int)svars.size() && !placed_one; ++vi) {
                            if ((vi & 3) == 0 && chrono::steady_clock::now() >= deadline) break;
                            const Variant& v = svars[vi];
                            if (v.w > L_cur || v.h > prob.W) continue;
                            int mgx = (int)floor((L_cur - v.w) / rstep);
                            int mgy = (int)floor((prob.W - v.h) / rstep);
                            int rstride = (rstep < 2.0) ? 2 : 1;
                            for (int gy = 0; gy <= mgy && !placed_one; gy += rstride) {
                                int gx = rsheet.next_anchor_free_gx(v, 0, mgx, gy);
                                while (gx <= mgx) {
                                    if (!rsheet.collides(v, gx, gy)) {
                                        double rx = gx * rstep, ry = gy * rstep;
                                        if (rck.is_valid(v, rx, ry)) {
                                            rck.compact(v, rx, ry, -1, (ry < prob.W - v.h - ry) ? -1 : 1);
                                            rck.add_variant(v, rx, ry);
                                            rsheet.stamp(v, (int)llround(rx / rstep), (int)llround(ry / rstep));
                                            if (csheet_ready) csheet.stamp_placed_sub(rck.placed.back());
                                            placed_one = true;
                                            break;
                                        }
                                    }
                                    gx = rsheet.next_anchor_free_gx(v, gx + 1, mgx, gy);
                                }
                            }
                        }
                        // Fallback to ALL free-rotation & micro-rotation angles in coarse `units`!
                        if (!placed_one && !fine_units.empty()) {
                            if (!csheet_ready) {
                                csheet.init(L_cur, prob.W, coarse_step);
                                for (const auto& kp : rck.placed) csheet.stamp_placed_sub(kp);
                                csheet_ready = true;
                            }
                            const auto& fvars = units[u_s].vars;
                            for (int vi = 0; vi < (int)fvars.size() && !placed_one; ++vi) {
                                if ((vi & 3) == 0 && chrono::steady_clock::now() >= deadline) break;
                                const Variant& v = fvars[vi];
                                if (v.is_ortho_or_mbr || v.w > L_cur || v.h > prob.W) continue;
                                int mgx = (int)floor((L_cur - v.w) / coarse_step);
                                int mgy = (int)floor((prob.W - v.h) / coarse_step);
                                for (int gy = 0; gy <= mgy && !placed_one; ++gy) {
                                    int gx = csheet.next_anchor_free_gx(v, 0, mgx, gy);
                                    while (gx <= mgx) {
                                        if (!csheet.collides(v, gx, gy)) {
                                            double rx = gx * coarse_step, ry = gy * coarse_step;
                                            if (rck.is_valid(v, rx, ry)) {
                                                rck.compact(v, rx, ry, -1, (ry < prob.W - v.h - ry) ? -1 : 1);
                                                rck.add_variant(v, rx, ry);
                                                rsheet.stamp_placed_sub(rck.placed.back());
                                                csheet.stamp(v, (int)llround(rx / coarse_step), (int)llround(ry / coarse_step));
                                                placed_one = true;
                                                break;
                                            }
                                        }
                                        gx = csheet.next_anchor_free_gx(v, gx + 1, mgx, gy);
                                    }
                                }
                            }
                        }
                        if (!placed_one) { all_fit = false; break; }
                    }
                    if (all_fit && (int)rck.placed.size() == m) {
                        items = move(rck.placed);
                        rebuild_buckets();
                        stage_ok = true;
                        break;
                    }
                }
            }
            if (colliding_list.empty()) { stage_ok = true; break; }

            int i = colliding_list[rng() % colliding_list.size()];
            double cur_rpen = 0, push_x = 0, push_y = 0; int cur_cnt = 0;
            double cur_wpen = eval_cand_overlap(i, items[i], cur_rpen, push_x, push_y, cur_cnt);
            if (cur_cnt == 0) continue;

            PlacedSub best_cand = items[i];
            double best_wpen = cur_wpen;
            bool improved = false;

            int u_s = single_unit_of_type[items[i].piece_idx];
            const auto& svars = units[u_s].vars;
            vector<int> rot_choices;
            rot_choices.push_back(-1);
            int max_rot_try = (total_colliding_pieces <= 16) ? min(10, (int)svars.size()) : min(6, (int)svars.size());
            for (int k = 0; k < max_rot_try; ++k) {
                int vi = (k < 4) ? k : (int)(rng() % svars.size());
                if (vi < (int)svars.size() && svars[vi].w <= L_cur && svars[vi].h <= prob.W)
                    rot_choices.push_back(vi);
            }

            double cur_cx = 0.5 * (items[i].minx + items[i].maxx);
            double cur_cy = 0.5 * (items[i].miny + items[i].maxy);

            auto try_pose = [&](const PlacedSub& cand) {
                double rp = 0, px = 0, py = 0; int cnt = 0;
                double wp = eval_cand_overlap(i, cand, rp, px, py, cnt);
                if (wp + (cnt == 0 ? -1e-6 : 0.0) < best_wpen - 1e-6) {
                    best_wpen = wp;
                    best_cand = cand;
                    improved = true;
                }
            };

            for (int rc : rot_choices) {
                PlacedSub base = items[i];
                if (rc >= 0) {
                    const auto& sp = svars[rc].subs[0];
                    base.geom_ptr = &sp.geom;
                    base.w = sp.maxx - sp.minx;
                    base.h = sp.maxy - sp.miny;
                    double nx = max(0.0, min(L_cur - base.w, cur_cx - 0.5 * base.w));
                    double ny = max(0.0, min(prob.W - base.h, cur_cy - 0.5 * base.h));
                    base.dx = nx; base.dy = ny;
                    base.minx = nx; base.miny = ny;
                    base.maxx = nx + base.w; base.maxy = ny + base.h;
                    try_pose(base);
                    if (best_wpen == 0.0) break;
                }
                double plen = hypot(push_x, push_y);
                if (plen > 1e-3 && rc == -1) {
                    double ux = push_x / plen, uy = push_y / plen;
                    for (double dist : {1.5, 4.5, 12.0, 30.0, 70.0}) {
                        PlacedSub c = base;
                        double nx = max(0.0, min(L_cur - c.w, base.minx + ux * dist));
                        double ny = max(0.0, min(prob.W - c.h, base.miny + uy * dist));
                        c.dx += (nx - c.minx); c.maxx += (nx - c.minx); c.minx = nx;
                        c.dy += (ny - c.miny); c.maxy += (ny - c.miny); c.miny = ny;
                        try_pose(c);
                    }
                }
                int max_r = (rc == -1) ? 6 : 3;
                for (int ri = 0; ri < max_r && best_wpen > 0.0; ++ri) {
                    double rad = radii[ri];
                    for (int d = 0; d < 8; ++d) {
                        PlacedSub c = base;
                        double nx = max(0.0, min(L_cur - c.w, base.minx + dirs[d][0] * rad));
                        double ny = max(0.0, min(prob.W - c.h, base.miny + dirs[d][1] * rad));
                        c.dx += (nx - c.minx); c.maxx += (nx - c.minx); c.minx = nx;
                        c.dy += (ny - c.miny); c.maxy += (ny - c.miny); c.miny = ny;
                        try_pose(c);
                        if (best_wpen == 0.0) break;
                    }
                }
                if (best_wpen == 0.0) break;
            }

            // Selective Continuous Free-Rotation Refinement (Martinez-Sykora et al. 2017 free rotations,
            // Leao et al. 2020 continuous-theta Phi-function models): triggered when discrete moves
            // stall (!improved) or in the endgame (<=10 collisions) so hot iterations stay fast.
            if (best_wpen > 0.0 && !items[i].is_circle && items[i].geom_ptr && !g_no_cont_rot &&
                (!improved || (total_colliding_pieces <= 10 && (step_it & 3) == 0))) {
                const auto& pv = prob.pieces[items[i].piece_idx].vertices;
                const auto& gv = items[i].geom_ptr->verts;
                if (pv.size() >= 3 && gv.size() == pv.size()) {
                    double th0 = geom_abs_angle(pv, gv);
                    double plen = hypot(push_x, push_y);
                    double ux = (plen > 1e-3) ? push_x / plen : 0.0;
                    double uy = (plen > 1e-3) ? push_y / plen : 0.0;
                    double deltas[5];
                    int nd = 0;
                    double jit = 0.65 + 0.7 * u01(rng);
                    deltas[nd++] = 1.0 * jit;
                    deltas[nd++] = -1.0 * jit;
                    deltas[nd++] = 3.0 * jit;
                    deltas[nd++] = -3.0 * jit;
                    if (!improved) deltas[nd++] = (u01(rng) * 2.0 - 1.0) * 14.0;
                    for (int di = 0; di < nd && best_wpen > 0.0; ++di) {
                        double cw = 0, ch = 0;
                        if (!make_rotated_geom(pv, th0 + deltas[di] * PI / 180.0, L_cur, prob.W, cont_geom, cw, ch)) continue;
                        for (double dist : {0.0, 2.0}) {
                            if (dist > 0.0 && plen <= 1e-3) break;
                            PlacedSub c = items[i];
                            c.geom_ptr = &cont_geom;
                            c.w = cw; c.h = ch;
                            double nx = max(0.0, min(L_cur - cw, cur_cx - 0.5 * cw + ux * dist));
                            double ny = max(0.0, min(prob.W - ch, cur_cy - 0.5 * ch + uy * dist));
                            c.dx = nx; c.dy = ny;
                            c.minx = nx; c.miny = ny; c.maxx = nx + cw; c.maxy = ny + ch;
                            double rp = 0, px = 0, py = 0; int cnt = 0;
                            double wp = eval_cand_overlap(i, c, rp, px, py, cnt);
                            if (wp + (cnt == 0 ? -1e-6 : 0.0) < best_wpen - 1e-6) {
                                best_geom = cont_geom;
                                best_cand = c;
                                best_cand.geom_ptr = &best_geom;
                                best_wpen = wp;
                                improved = true;
                                if (best_wpen == 0.0) break;
                            }
                        }
                    }
                }
            }

            if (best_wpen > 0.0 && (step_it % 3 == 0)) {
                // Smart Cavity Teleportation: try low-density x-zones AND full random poses with all rotations!
                for (int s = 0; s < 28 && best_wpen > 0.0; ++s) {
                    int vi = (int)(rng() % svars.size());
                    if (svars[vi].w > L_cur || svars[vi].h > prob.W) continue;
                    const auto& sp = svars[vi].subs[0];
                    PlacedSub c = items[i];
                    c.geom_ptr = &sp.geom;
                    c.w = sp.maxx - sp.minx; c.h = sp.maxy - sp.miny;
                    double nx = uniform_real_distribution<double>(0.0, L_cur - c.w)(rng);
                    double ny = (s < 8) ? ((s & 1) ? 0.0 : (prob.W - c.h)) : uniform_real_distribution<double>(0.0, prob.W - c.h)(rng);
                    c.dx = nx; c.dy = ny; c.minx = nx; c.miny = ny; c.maxx = nx + c.w; c.maxy = ny + c.h;
                    try_pose(c);
                }
            }
            // Pairwise Swap Escape: if a large colliding piece is trapped, swap centers with a smaller non-colliding piece!
            if (!improved && best_wpen > 0.0 && (step_it % 19 == 0) && m > 4) {
                double my_area = prob.pieces[items[i].piece_idx].area;
                for (int att = 0; att < 10 && !improved; ++att) {
                    int j = (int)(rng() % m);
                    if (j == i || piece_pen[j] > 0.0) continue;
                    double j_area = prob.pieces[items[j].piece_idx].area;
                    if (fabs(my_area - j_area) > 0.45 * max(my_area, j_area)) continue;
                    double j_cx = 0.5 * (items[j].minx + items[j].maxx), j_cy = 0.5 * (items[j].miny + items[j].maxy);
                    PlacedSub ci = items[i], cj = items[j];
                    double nix = max(0.0, min(L_cur - ci.w, j_cx - 0.5 * ci.w));
                    double niy = max(0.0, min(prob.W - ci.h, j_cy - 0.5 * ci.h));
                    double njx = max(0.0, min(L_cur - cj.w, cur_cx - 0.5 * cj.w));
                    double njy = max(0.0, min(prob.W - cj.h, cur_cy - 0.5 * cj.h));
                    ci.dx += (nix - ci.minx); ci.maxx += (nix - ci.minx); ci.minx = nix;
                    ci.dy += (niy - ci.miny); ci.maxy += (niy - ci.miny); ci.miny = niy;
                    cj.dx += (njx - cj.minx); cj.maxx += (njx - cj.minx); cj.minx = njx;
                    cj.dy += (njy - cj.miny); cj.maxy += (njy - cj.miny); cj.miny = njy;
                    PlacedSub saved_j = items[j];
                    items[j] = cj;
                    double rpi = 0, pxi = 0, pyi = 0; int cnti = 0;
                    double wpi = eval_cand_overlap(i, ci, rpi, pxi, pyi, cnti);
                    PlacedSub saved_i = items[i];
                    items[i] = ci;
                    double rpj = 0, pxj = 0, pyj = 0; int cntj = 0;
                    double wpj = eval_cand_overlap(j, cj, rpj, pxj, pyj, cntj);
                    if (wpi + wpj < cur_wpen * 0.75) {
                        rebuild_buckets();
                        improved = true;
                        best_cand = ci;
                        best_wpen = wpi;
                        break;
                    } else {
                        items[i] = saved_i;
                        items[j] = saved_j;
                    }
                }
            }

            if (improved) {
                if (best_cand.geom_ptr == &best_geom) best_cand.geom_ptr = alloc_geom(best_geom);
                items[i] = best_cand;
                int x0 = max(0, (int)floor((items[i].minx - SAFE_KERF) / cell));
                int x1 = min(bnx - 1, (int)floor((items[i].maxx + SAFE_KERF) / cell));
                int y0 = max(0, (int)floor((items[i].miny - SAFE_KERF) / cell));
                int y1 = min(bny - 1, (int)floor((items[i].maxy + SAFE_KERF) / cell));
                for (int by = y0; by <= y1; ++by)
                    for (int bx = x0; bx <= x1; ++bx)
                        buckets[(size_t)by * bnx + bx].push_back(i);
            } else if (best_wpen > 0.0) {
                // Free-Space Ripple Push: nudge an adjacent blocker piece j into neighboring empty space!
                vector<int> nbrs;
                stamp++;
                int x0 = max(0, (int)floor((items[i].minx - 30.0) / cell));
                int x1 = min(bnx - 1, (int)floor((items[i].maxx + 30.0) / cell));
                int y0 = max(0, (int)floor((items[i].miny - 30.0) / cell));
                int y1 = min(bny - 1, (int)floor((items[i].maxy + 30.0) / cell));
                for (int by = y0; by <= y1; ++by)
                    for (int bx = x0; bx <= x1; ++bx)
                        for (int j : buckets[(size_t)by * bnx + bx]) {
                            if (j == i || seen[j] == stamp) continue;
                            seen[j] = stamp;
                            if (pair_penetration(i, items[i], j, items[j]) > 0.0) nbrs.push_back(j);
                        }
                bool rippled = false;
                for (size_t ni = 0; ni < nbrs.size() && ni < 3 && !rippled; ++ni) {
                    int j = nbrs[ni];
                    double j_rp = 0, j_px = 0, j_py = 0; int j_cnt = 0;
                    double j_wp = eval_cand_overlap(j, items[j], j_rp, j_px, j_py, j_cnt);
                    double vx = (items[j].minx + items[j].maxx) - (items[i].minx + items[i].maxx);
                    double vy = (items[j].miny + items[j].maxy) - (items[i].miny + items[i].maxy);
                    double vd = hypot(vx, vy);
                    if (vd < 1e-3) continue;
                    vx /= vd; vy /= vd;
                    for (double dist : {4.0, 12.0, 24.0}) {
                        PlacedSub cj = items[j];
                        double nx = max(0.0, min(L_cur - cj.w, cj.minx + vx * dist));
                        double ny = max(0.0, min(prob.W - cj.h, cj.miny + vy * dist));
                        cj.dx += (nx - cj.minx); cj.maxx += (nx - cj.minx); cj.minx = nx;
                        cj.dy += (ny - cj.miny); cj.maxy += (ny - cj.miny); cj.miny = ny;
                        double r2 = 0, px2 = 0, py2 = 0; int c2 = 0;
                        double wp2 = eval_cand_overlap(j, cj, r2, px2, py2, c2);
                        if (wp2 <= j_wp * 0.85 && (c2 <= j_cnt)) {
                            items[j] = cj;
                            int jx0 = max(0, (int)floor((cj.minx - SAFE_KERF) / cell));
                            int jx1 = min(bnx - 1, (int)floor((cj.maxx + SAFE_KERF) / cell));
                            int jy0 = max(0, (int)floor((cj.miny - SAFE_KERF) / cell));
                            int jy1 = min(bny - 1, (int)floor((cj.maxy + SAFE_KERF) / cell));
                            for (int by = jy0; by <= jy1; ++by)
                                for (int bx = jx0; bx <= jx1; ++bx)
                                    buckets[(size_t)by * bnx + bx].push_back(j);
                            rippled = true;
                            break;
                        }
                    }
                }
            }

            if (step_it % 10 == 9) {
                rebuild_buckets();
                if (use_gls) {
                    for (int ci : colliding_list) {
                        stamp++;
                        int x0 = max(0, (int)floor((items[ci].minx - SAFE_KERF) / cell));
                        int x1 = min(bnx - 1, (int)floor((items[ci].maxx + SAFE_KERF) / cell));
                        int y0 = max(0, (int)floor((items[ci].miny - SAFE_KERF) / cell));
                        int y1 = min(bny - 1, (int)floor((items[ci].maxy + SAFE_KERF) / cell));
                        for (int by = y0; by <= y1; ++by) {
                            for (int bx = x0; bx <= x1; ++bx) {
                                for (int j : buckets[(size_t)by * bnx + bx]) {
                                    if (j <= ci || seen[j] == stamp) continue;
                                    seen[j] = stamp;
                                    if (pair_penetration(ci, items[ci], j, items[j]) > 0.0) {
                                        gls_w[(size_t)ci * m + j] += 2.5f;
                                        gls_w[(size_t)j * m + ci] += 2.5f;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!stage_ok) {
            recompute_all_colliding();
            if (total_colliding_pieces > 0) return export_checkpoint();
        }
        // Gomes & Oliveira (2006) Alternating Separation + Compaction in the endgame (gap <= 30mm):
        // After Separation resolves all overlaps at L_cur, run Jostle + Continuous-Rotation Compaction
        // to harvest newly opened slack for free before the next squeeze stage!
        if (L_cur > prob.L && L_cur - prob.L <= 30.0 && chrono::steady_clock::now() < deadline) {
            double jc_x = jostle_compact(items, L_cur, prob.W, deadline, &units, &single_unit_of_type, &prob);
            if (jc_x < L_cur) L_cur = jc_x;
            rebuild_buckets();
        }
        record_valid_stage();
    }

    // Final exact verification with SpatialChecker!
    SpatialChecker ver(prob.L, prob.W);
    for (int i = 0; i < m; ++i) {
        if (items[i].minx < 0.0 || items[i].maxx > prob.L || items[i].miny < 0.0 || items[i].maxy > prob.W)
            return false;
    }
    rebuild_buckets();
    for (int i = 0; i < m; ++i) {
        double rp = 0, px = 0, py = 0; int cnt = 0;
        eval_cand_overlap(i, items[i], rp, px, py, cnt);
        if (cnt > 0) return false;
    }
    // Move continuous-rotation geometries out of the local pool into the global arena (pool dies on return).
    if (!lpool.empty()) {
        std::unordered_set<const PolyGeom*> local_addr;
        local_addr.reserve(lpool.size() * 2);
        for (auto& pg : lpool) local_addr.insert(&pg);
        for (auto& it : items) {
            if (it.geom_ptr && local_addr.count(it.geom_ptr)) it.geom_ptr = g_geom_arena.add(*it.geom_ptr);
        }
    }
    return true;
}

// ---------------- 100x Faster Per-Row NFP-Contour Placement Evaluator ----------------
struct Strategy {
    string name;
    int arch;           // 0: Unified Skyline, 1: Grouped Pair+Single, 2: Chunked Wave, 3: Two-Wall Sandwich, 4: Periodic Block Tiling!
    int chunk_sets;
    bool allow_pairs;
    bool allow_cross;
    bool ortho_only;
    int orient_mode;    // 0: any, 1: prefer horizontal (w >= h) for large pieces, 2: prefer vertical (h >= w)
    double w_env;
    double w_xmax;
    double w_xmin;
    double w_y;
    double w_contact;
    double pair_bonus;
    int y_mode;
    int y_stride;
    vector<int> type_order;
    double col_slack = 18.0;
    vector<uint8_t> type_pair;   // per-type: 1=allow pair, 0=single only
    vector<uint8_t> type_orient; // per-type: 0=any, 1=horiz, 2=vert
};

struct CandEval {
    bool valid = false;
    int var_idx = -1;
    double x = 0, y = 0;
    int xdir = -1, ydir = -1;
    double score = 1e18;
    double maxx = 1e18;
    double minx_box = 0, miny_box = 0, maxx_box = 0, maxy_box = 0;
};

// Left-to-Right NFP-Contour scanner: for EACH row `gy`, finds ONLY the single leftmost valid `gx`!
// Skips floating mid-air cells, giving a ~100x speedup with ZERO loss of NFP corners!
CandEval find_best_for_unit(const Problem& prob,
                            const vector<Variant>& vars,
                            vector<int>& hints,
                            const SheetBitset& sheet,
                            const SpatialChecker& checker,
                            const Strategy& strat,
                            double step,
                            double L_cap,
                            double cur_max_x,
                            int step_parity,
                            mt19937& rng,
                            bool jitter,
                            bool update_hints = true) {
    CandEval best;
    uniform_real_distribution<double> noise(-2.0, 2.0);
    int y_dir_pref = (strat.y_mode == 1) ? 1 : (strat.y_mode == 3 ? ((step_parity & 1) ? 1 : -1) : -1);

    for (int pass_orient = 0; pass_orient < 2 && !best.valid; ++pass_orient) {
    for (int vi = 0; vi < (int)vars.size(); ++vi) {
        const Variant& v = vars[vi];
        if (strat.ortho_only && !v.is_ortho_or_mbr) continue;
        int om = (!strat.type_orient.empty() && v.t1 < (int)strat.type_orient.size())
                 ? (int)strat.type_orient[v.t1] : strat.orient_mode;
        if (pass_orient == 0 && om != 0 && v.total_area >= 4000.0 && v.count <= 2) {
            if (om == 1 && v.w < v.h) continue;
            if (om == 2 && v.h < v.w) continue;
        }
        if (v.w > L_cap || v.h > prob.W) continue;
        int max_gx = (int)floor((L_cap - v.w) / step);
        int max_gy = (int)floor((prob.W - v.h) / step);
        if (max_gx < 0 || max_gy < 0) continue;

        int start_gx = hints[vi];
        if (start_gx > max_gx) continue;
        double lb_x = start_gx * step;
        double lb_delta = max(0.0, (lb_x + v.w) - cur_max_x);
        double p_bonus_lb = (v.count >= 3) ? (strat.pair_bonus * (1.15 + 0.04 * min(v.count, 10))) : ((v.count >= 2) ? strat.pair_bonus : 0.0);
        double lb_sc = strat.w_env * (lb_delta / v.count) + strat.w_xmax * (lb_x + v.w / v.count) + strat.w_xmin * lb_x
                     - strat.w_contact * 150.0 - 30.0 - p_bonus_lb;
        if (best.valid && lb_sc > best.score + 15.0) continue;

        int min_found_gx = max_gx + 1;
        int cutoff_gx = max_gx;
        int stride = strat.y_stride;

        auto test_row = [&](int gy) {
            int gx = sheet.next_anchor_free_gx(v, start_gx, cutoff_gx, gy);
            while (gx <= cutoff_gx && sheet.collides(v, gx, gy)) {
                gx = sheet.next_anchor_free_gx(v, gx + 1, cutoff_gx, gy);
            }
            if (gx > cutoff_gx) return;

            // Mid-air pruning: if resting at gx == 0 (or didn't touch obstacle on left), only keep if touching top/bottom wall
            // or adjacent vertically to an obstacle!
            if (gx == 0 && gy > 0 && gy < max_gy) {
                bool touch_below = sheet.collides(v, 0, max(0, gy - stride));
                bool touch_above = sheet.collides(v, 0, min(max_gy, gy + stride));
                if (!touch_below && !touch_above) return;
            }

            // Now find exact vector-valid gx (at most +0..+3 cells from bitmask boundary!)
            double rx = gx * step, ry = gy * step;
            int tries = 0;
            while (gx <= cutoff_gx && tries < 4 && (sheet.collides(v, gx, gy) || !checker.is_valid(v, rx, ry))) {
                gx++;
                rx = gx * step;
                tries++;
            }
            if (gx > cutoff_gx || tries >= 4) return;

            if (gx < min_found_gx) {
                min_found_gx = gx;
                cutoff_gx = min(max_gx, min_found_gx + max(10, min(28, v.gw / 2)));
            }

            int ydir = -1;
            double y_pen = 0.0;
            if (strat.y_mode == 0) { y_pen = ry; ydir = -1; }
            else if (strat.y_mode == 1) { y_pen = (prob.W - v.h - ry); ydir = 1; }
            else if (strat.y_mode == 2) {
                double db = ry, dt = prob.W - v.h - ry;
                if (db <= dt) { y_pen = db; ydir = -1; }
                else { y_pen = dt; ydir = 1; }
            } else {
                y_pen = (y_dir_pref < 0) ? ry : (prob.W - v.h - ry);
                ydir = y_dir_pref;
            }

            int contact = (strat.w_contact > 0.0) ? sheet.contact_score(v, gx, gy) : 0;
            double wall_slack = min(ry, prob.W - (ry + v.h));
            double flush_bonus = (wall_slack < 6.0) ? 8.0 : 0.0;
            double col_bonus = 45.0 * (v.col_eff - 0.65);
            double delta_env = max(0.0, (rx + v.w) - cur_max_x);

            double eff_bonus = (v.count >= 3) ? max(v.col_eff, v.mbr_fill * 0.92) : v.col_eff;
            double p_bonus_sc = (v.count >= 3) ? (strat.pair_bonus * (1.15 + 0.04 * min(v.count, 10)) * eff_bonus)
                              : ((v.count >= 2) ? (strat.pair_bonus * v.col_eff) : 0.0);
            double sc = strat.w_env * (delta_env / v.count)
                      + strat.w_xmax * (rx + v.w / v.count)
                      + strat.w_xmin * rx
                      + strat.w_y * y_pen
                      - (strat.w_contact * contact) / v.count
                      - flush_bonus
                      - col_bonus
                      - p_bonus_sc;
            if (jitter) sc += noise(rng);

            if (sc < best.score) {
                best.valid = true;
                best.score = sc;
                best.var_idx = vi;
                best.x = rx;
                best.y = ry;
                best.xdir = -1;
                best.ydir = ydir;
                best.maxx = rx + v.w;
                best.minx_box = rx;
                best.miny_box = ry;
                best.maxx_box = rx + v.w;
                best.maxy_box = ry + v.h;
            }
        };

        // Always test the two extreme walls (0 and max_gy) FIRST so cutoff_gx tightens immediately!
        test_row(0);
        if (max_gy > 0) test_row(max_gy);
        for (int gy_i = stride; gy_i < max_gy; gy_i += stride) {
            int gy = (y_dir_pref > 0) ? (max_gy - gy_i) : gy_i;
            test_row(gy);
        }

        if (update_hints && min_found_gx <= max_gx && min_found_gx > hints[vi]) {
            hints[vi] = max(0, min_found_gx - 2);
        }
    }
    if (strat.orient_mode == 0 && strat.type_orient.empty()) break;
    }
    return best;
}

// Right-to-Left NFP-Contour scanner for Two-Wall Sandwich Packing (packs flush against x = L = 6000!)
CandEval find_best_for_unit_right(const Problem& prob,
                                  const vector<Variant>& vars,
                                  vector<int>& rhints,
                                  const SheetBitset& sheet,
                                  const SpatialChecker& checker,
                                  const Strategy& strat,
                                  double step,
                                  double min_rx_cap,
                                  double cur_min_rx,
                                  int step_parity,
                                  mt19937& rng,
                                  bool jitter,
                                  bool update_hints = true) {
    CandEval best;
    uniform_real_distribution<double> noise(-2.0, 2.0);
    int y_dir_pref = (strat.y_mode == 1) ? 1 : (strat.y_mode == 3 ? ((step_parity & 1) ? 1 : -1) : -1);

    for (int pass_orient = 0; pass_orient < 2 && !best.valid; ++pass_orient) {
    for (int vi = 0; vi < (int)vars.size(); ++vi) {
        const Variant& v = vars[vi];
        if (strat.ortho_only && !v.is_ortho_or_mbr) continue;
        int om = (!strat.type_orient.empty() && v.t1 < (int)strat.type_orient.size())
                 ? (int)strat.type_orient[v.t1] : strat.orient_mode;
        if (pass_orient == 0 && om != 0 && v.total_area >= 4000.0 && v.count <= 2) {
            if (om == 1 && v.w < v.h) continue;
            if (om == 2 && v.h < v.w) continue;
        }
        if (v.w > prob.L - min_rx_cap || v.h > prob.W) continue;
        int max_gx = (int)floor((prob.L - v.w) / step);
        int min_allowed_gx = max(0, (int)ceil(min_rx_cap / step));
        int max_gy = (int)floor((prob.W - v.h) / step);
        if (max_gx < min_allowed_gx || max_gy < 0) continue;

        int start_gx = min(max_gx, rhints[vi]);
        if (start_gx < min_allowed_gx) continue;
        int max_found_gx = -1;
        int cutoff_gx = min_allowed_gx;
        int stride = strat.y_stride;

        auto test_row_r = [&](int gy) {
            int gx = sheet.prev_anchor_free_gx(v, start_gx, cutoff_gx, gy);
            while (gx >= cutoff_gx && sheet.collides(v, gx, gy)) {
                gx = sheet.prev_anchor_free_gx(v, gx - 1, cutoff_gx, gy);
            }
            if (gx < cutoff_gx) return;

            if (gx == max_gx && gy > 0 && gy < max_gy) {
                bool touch_below = sheet.collides(v, max_gx, max(0, gy - stride));
                bool touch_above = sheet.collides(v, max_gx, min(max_gy, gy + stride));
                if (!touch_below && !touch_above) return;
            }

            double rx = (gx == max_gx) ? (prob.L - v.w) : (gx * step);
            double ry = (gy == max_gy) ? (prob.W - v.h) : (gy * step);
            int tries = 0;
            while (gx >= cutoff_gx && tries < 4 && (sheet.collides(v, gx, gy) || !checker.is_valid(v, rx, ry))) {
                gx--;
                rx = gx * step;
                tries++;
            }
            if (gx < cutoff_gx || tries >= 4) return;

            if (gx > max_found_gx) {
                max_found_gx = gx;
                cutoff_gx = max(0, max_found_gx - max(10, min(28, v.gw / 2)));
            }

            int ydir = (strat.y_mode == 0) ? -1 : ((strat.y_mode == 1) ? 1 : ((ry <= prob.W - v.h - ry) ? -1 : 1));
            double y_pen = (strat.y_mode == 0) ? ry : ((strat.y_mode == 1) ? (prob.W - v.h - ry) : min(ry, prob.W - v.h - ry));
            int contact = (strat.w_contact > 0.0) ? sheet.contact_score(v, gx, gy) : 0;
            double wall_slack = min(ry, prob.W - (ry + v.h));
            double flush_bonus = (wall_slack < 6.0) ? 8.0 : 0.0;

            double dist_from_right = prob.L - (rx + v.w);
            double delta_env = max(0.0, cur_min_rx - rx);
            double col_bonus = 45.0 * (v.col_eff - 0.65);
            double eff_bonus = (v.count >= 3) ? max(v.col_eff, v.mbr_fill * 0.92) : v.col_eff;
            double p_bonus_sc = (v.count >= 3) ? (strat.pair_bonus * (1.15 + 0.04 * min(v.count, 10)) * eff_bonus)
                              : ((v.count >= 2) ? (strat.pair_bonus * v.col_eff) : 0.0);
            double sc = strat.w_env * (delta_env / v.count)
                      + strat.w_xmax * (dist_from_right + v.w / v.count)
                      + strat.w_xmin * dist_from_right
                      + strat.w_y * y_pen
                      - (strat.w_contact * contact) / v.count
                      - flush_bonus
                      - col_bonus
                      - p_bonus_sc;
            if (jitter) sc += noise(rng);

            if (sc < best.score) {
                best.valid = true;
                best.score = sc;
                best.var_idx = vi;
                best.x = rx;
                best.y = ry;
                best.xdir = +1;
                best.ydir = ydir;
                best.maxx = rx + v.w;
                best.minx_box = rx;
                best.miny_box = ry;
                best.maxx_box = rx + v.w;
                best.maxy_box = ry + v.h;
            }
        };

        test_row_r(0);
        if (max_gy > 0) test_row_r(max_gy);
        for (int gy_i = stride; gy_i < max_gy; gy_i += stride) {
            int gy = (y_dir_pref > 0) ? (max_gy - gy_i) : gy_i;
            test_row_r(gy);
        }
        if (update_hints && max_found_gx >= 0 && max_found_gx < rhints[vi]) {
            rhints[vi] = min(max_gx, max_found_gx + 2);
        }
    }
    if (strat.orient_mode == 0 && strat.type_orient.empty()) break;
    }
    return best;
}

struct PackResult {
    bool success = false;
    double max_x = 1e18;
    vector<PlacedSub> placed;
};

PackResult run_pack(const Problem& prob,
                    const vector<UnitGroup>& units,
                    const vector<int>& single_unit_of_type,
                    const vector<int>& selfpair_unit_of_type,
                    const vector<vector<int>>& strips_of_type,
                    int target_n,
                    const Strategy& strat,
                    double step,
                    double L_virt,
                    bool allow_jostle,
                    mt19937& rng,
                    bool jitter,
                    chrono::steady_clock::time_point deadline,
                    const std::atomic<bool>* stop_flag = nullptr) {
    PackResult res;
    auto expired = [&]() -> bool {
        return (stop_flag && stop_flag->load(std::memory_order_relaxed)) || chrono::steady_clock::now() >= deadline;
    };
    double active_L = (strat.arch == 3) ? prob.L : L_virt;
    SheetBitset sheet;
    sheet.init(active_L, prob.W, step);
    SpatialChecker checker(active_L, prob.W);

    int T = (int)prob.pieces.size();
    int U = (int)units.size();
    vector<vector<int>> hints(U), rhints(U);
    for (int u = 0; u < U; ++u) {
        hints[u].assign(units[u].vars.size(), 0);
        rhints[u].assign(units[u].vars.size(), (int)ceil(prob.L / step) + 2);
    }

    double cur_max_x = 0.0;
    double cur_min_rx = prob.L;
    int step_num = 0;

    auto can_use_unit = [&](int u, const vector<int>& rem) -> bool {
        const auto& ug = units[u];
        if (ug.count == 1) return rem[ug.t1] >= 1;
        if (!strat.allow_pairs) return false;
        if (ug.t2 == -1 || ug.t1 == ug.t2) {
            if (!strat.type_pair.empty() && ug.t1 < (int)strat.type_pair.size() && strat.type_pair[ug.t1] == 0) return false;
            return rem[ug.t1] >= ug.count;
        }
        if (!strat.allow_cross) return false;
        int each = ug.count / 2;
        return rem[ug.t1] >= each && rem[ug.t2] >= each;
    };

    auto pick_strip_cands = [&](int t, int rem_t, int& u_big, int& u_mid) {
        u_big = -1; u_mid = -1;
        const auto& slist = strips_of_type[t];
        if (slist.empty() || rem_t < 3) return;
        for (int u : slist) {
            if (units[u].count <= rem_t) { u_big = u; break; }
        }
        if (u_big != -1) {
            double w0 = units[u_big].vars.empty() ? 0.0 : units[u_big].vars[0].w;
            for (int u : slist) {
                if (u != u_big && units[u].count <= rem_t && !units[u].vars.empty() && fabs(units[u].vars[0].w - w0) > 20.0) {
                    u_mid = u; break;
                }
            }
            if (u_mid == -1 && units[u_big].count >= 5) {
                int target_mid = max(3, units[u_big].count / 2);
                for (int u : slist) {
                    if (u != u_big && units[u].count <= target_mid) { u_mid = u; break; }
                }
            }
        }
    };

    auto commit_unit = [&](int u, CandEval& ce, vector<int>& rem, vector<CandEval>& cache, vector<uint8_t>& dirty) {
        const Variant& bv = units[u].vars[ce.var_idx];
        double pre_minx = min(ce.minx_box, ce.x), pre_miny = min(ce.miny_box, ce.y);
        double pre_maxx = max(ce.maxx_box, ce.x + bv.w), pre_maxy = max(ce.maxy_box, ce.y + bv.h);
        checker.compact(bv, ce.x, ce.y, ce.xdir, ce.ydir);
        checker.add_variant(bv, ce.x, ce.y);
        sheet.stamp(bv, (int)llround(ce.x / step), (int)llround(ce.y / step));
        double margin = SAFE_KERF + step * 2.0;
        double px0 = min(pre_minx, ce.x) - margin, py0 = min(pre_miny, ce.y) - margin;
        double px1 = max(pre_maxx, ce.x + bv.w) + margin, py1 = max(pre_maxy, ce.y + bv.h) + margin;
        double old_max_x = cur_max_x;
        if (ce.xdir < 0) cur_max_x = max(cur_max_x, ce.x + bv.w);
        else cur_min_rx = min(cur_min_rx, ce.x);
        bool frontier_grew = (ce.xdir < 0 && cur_max_x > old_max_x + 1e-4);

        if (units[u].t2 == -1 || units[u].t1 == units[u].t2) rem[units[u].t1] -= units[u].count;
        else { int each = units[u].count / 2; rem[units[u].t1] -= each; rem[units[u].t2] -= each; }

        dirty[u] = 1;
        for (int k = 0; k < U; ++k) {
            if (dirty[k] || !cache[k].valid) { dirty[k] = 1; continue; }
            if (frontier_grew && cache[k].maxx > old_max_x - 1e-4) {
                dirty[k] = 1;
                continue;
            }
            if (!(cache[k].maxx_box < px0 || px1 < cache[k].minx_box ||
                  cache[k].maxy_box < py0 || py1 < cache[k].miny_box)) {
                dirty[k] = 1;
            }
        }
        step_num++;
    };

    if (strat.arch == 0) {
        vector<int> rem(T);
        int total_rem = 0;
        for (int t = 0; t < T; ++t) { rem[t] = target_n * prob.pieces[t].quantity; total_rem += rem[t]; }

        vector<CandEval> cache(U);
        vector<uint8_t> dirty(U, 1);

        for (int phase = 0; phase < 2; ++phase) {
            bool want_main = (phase == 0);
            while (total_rem > 0) {
                if ((step_num & 7) == 0 && expired()) return res;
                bool any_in_phase = false;
                for (int t = 0; t < T; ++t) {
                    bool is_m = (prob.pieces[t].area >= 0.04 * prob.set_area || prob.pieces[t].area >= 3500.0 || T <= 4);
                    if (is_m == want_main && rem[t] > 0) { any_in_phase = true; break; }
                }
                if (!any_in_phase) break;

                int best_u = -1;
                double best_global_val = 1e18;

                for (int u = 0; u < U; ++u) {
                    if (units[u].is_main != want_main) continue;
                    if (!can_use_unit(u, rem)) continue;
                    if (dirty[u]) {
                        cache[u] = find_best_for_unit(prob, units[u].vars, hints[u], sheet, checker, strat,
                                                      step, L_virt, cur_max_x, step_num, rng, jitter);
                        dirty[u] = 0;
                    }
                    if (!cache[u].valid) continue;

                    double val = cache[u].score;
                    if (cache[u].maxx <= cur_max_x + 10.0) {
                        val -= 260.0 + 0.0015 * units[u].total_area;
                    } else {
                        val -= 0.0004 * (units[u].total_area / units[u].count);
                    }
                    if (val < best_global_val) {
                        best_global_val = val;
                        best_u = u;
                    }
                }

                if (best_u == -1) return res;
                const Variant& check_v = units[best_u].vars[cache[best_u].var_idx];
                if (!checker.is_valid(check_v, cache[best_u].x, cache[best_u].y)) {
                    dirty[best_u] = 1;
                    continue;
                }
                int placed_cnt = units[best_u].count;
                commit_unit(best_u, cache[best_u], rem, cache, dirty);
                total_rem -= placed_cnt;
            }
        }
    } else if (strat.arch == 3) {
        // ARCHITECTURE 3: TWO-WALL SANDWICH + OPPORTUNISTIC MULTI-TYPE FLUSH-1500 COLUMN TOP-OFF!
        vector<int> types(T);
        iota(types.begin(), types.end(), 0);
        if (!strat.type_order.empty()) types = strat.type_order;
        else sort(types.begin(), types.end(), [&](int a, int b) { return prob.pieces[a].area > prob.pieces[b].area; });

        vector<CandEval> dummy_cache(U);
        vector<uint8_t> dummy_dirty(U, 1);

        vector<int> main_types, small_types;
        vector<int> rem(T, 0);
        for (int t : types) {
            rem[t] = target_n * prob.pieces[t].quantity;
            if (prob.pieces[t].area >= 3500.0 || T <= 4) main_types.push_back(t);
            else small_types.push_back(t);
        }

        auto eval_type_side = [&](int t, bool right_side, double cap_val, bool upd_h, CandEval& out_ce, int& out_u, const Strategy& est) -> bool {
            int u_s = single_unit_of_type[t];
            int u_p = selfpair_unit_of_type[t];
            int u_c1 = -1, u_c2 = -1;
            bool allow_p = est.allow_pairs && (est.type_pair.empty() || est.type_pair[t] != 0);
            if (allow_p) pick_strip_cands(t, rem[t], u_c1, u_c2);
            int cands_u[4] = {u_s, u_p, u_c1, u_c2};
            CandEval cands_ce[4];
            if (!right_side) {
                cands_ce[0] = find_best_for_unit(prob, units[u_s].vars, hints[u_s], sheet, checker, est,
                                                 step, cap_val, cur_max_x, step_num, rng, jitter, upd_h);
                if (allow_p && u_p != -1 && rem[t] >= 2)
                    cands_ce[1] = find_best_for_unit(prob, units[u_p].vars, hints[u_p], sheet, checker, est,
                                                     step, cap_val, cur_max_x, step_num, rng, jitter, upd_h);
                if (u_c1 != -1)
                    cands_ce[2] = find_best_for_unit(prob, units[u_c1].vars, hints[u_c1], sheet, checker, est,
                                                     step, cap_val, cur_max_x, step_num, rng, jitter, upd_h);
                if (u_c2 != -1)
                    cands_ce[3] = find_best_for_unit(prob, units[u_c2].vars, hints[u_c2], sheet, checker, est,
                                                     step, cap_val, cur_max_x, step_num, rng, jitter, upd_h);
            } else {
                cands_ce[0] = find_best_for_unit_right(prob, units[u_s].vars, rhints[u_s], sheet, checker, est,
                                                       step, cap_val, cur_min_rx, step_num, rng, jitter, upd_h);
                if (allow_p && u_p != -1 && rem[t] >= 2)
                    cands_ce[1] = find_best_for_unit_right(prob, units[u_p].vars, rhints[u_p], sheet, checker, est,
                                                           step, cap_val, cur_min_rx, step_num, rng, jitter, upd_h);
                if (u_c1 != -1)
                    cands_ce[2] = find_best_for_unit_right(prob, units[u_c1].vars, rhints[u_c1], sheet, checker, est,
                                                           step, cap_val, cur_min_rx, step_num, rng, jitter, upd_h);
                if (u_c2 != -1)
                    cands_ce[3] = find_best_for_unit_right(prob, units[u_c2].vars, rhints[u_c2], sheet, checker, est,
                                                           step, cap_val, cur_min_rx, step_num, rng, jitter, upd_h);
            }
            int chosen = -1;
            bool chosen_in = false;
            for (int k = 0; k < 4; ++k) {
                if (!cands_ce[k].valid) continue;
                bool in_col = (!right_side) ? (cands_ce[k].maxx <= cur_max_x + 12.0) : (cands_ce[k].x >= cur_min_rx - 12.0);
                if (chosen == -1 || (in_col && !chosen_in) || (in_col == chosen_in && cands_ce[k].score < cands_ce[chosen].score)) {
                    chosen = k;
                    chosen_in = in_col;
                }
            }
            if (chosen == -1) return false;
            out_ce = cands_ce[chosen];
            out_u = cands_u[chosen];
            return true;
        };

        double last_fail_lx = -1.0, last_fail_rx = 1e18;
        for (int t : main_types) {
            while (rem[t] > 0) {
                if ((step_num & 7) == 0 && expired()) return res;
                bool right_side = (cur_max_x > (prob.L - cur_min_rx));
                double full_cap = (!right_side) ? prob.L : 0.0;
                CandEval ce; int best_u = -1;
                if (!eval_type_side(t, right_side, full_cap, true, ce, best_u, strat)) return res;

                bool opens_new_col = (!right_side)
                    ? (cur_max_x > 50.0 && ce.maxx > cur_max_x + 25.0 && fabs(cur_max_x - last_fail_lx) > 1.0)
                    : (cur_min_rx < prob.L - 50.0 && ce.x < cur_min_rx - 25.0 && fabs(cur_min_rx - last_fail_rx) > 1.0);
                if (opens_new_col) {
                    int top_u = -1;
                    CandEval top_ce;
                    double best_top_area = -1.0;
                    double tight_cap = (!right_side) ? min(prob.L, cur_max_x + 16.0) : max(0.0, cur_min_rx - 16.0);
                    for (int t2 : main_types) {
                        if (t2 == t || rem[t2] <= 0) continue;
                        CandEval ce2; int u2 = -1;
                        if (!eval_type_side(t2, right_side, tight_cap, false, ce2, u2, strat)) continue;
                        if (units[u2].total_area > best_top_area) {
                            best_top_area = units[u2].total_area;
                            top_u = u2;
                            top_ce = ce2;
                        }
                    }
                    if (top_u != -1) {
                        commit_unit(top_u, top_ce, rem, dummy_cache, dummy_dirty);
                        continue;
                    } else {
                        if (!right_side) last_fail_lx = cur_max_x;
                        else last_fail_rx = cur_min_rx;
                    }
                }
                commit_unit(best_u, ce, rem, dummy_cache, dummy_dirty);
            }
        }
        Strategy small_st = strat;
        small_st.y_stride = 1;
        for (int t : small_types) {
            while (rem[t] > 0) {
                if ((step_num & 7) == 0 && expired()) return res;
                bool right_side = ((step_num & 1) != 0);
                CandEval ce; int best_u = -1;
                if (!eval_type_side(t, right_side, (!right_side) ? prob.L : 0.0, true, ce, best_u, small_st)) {
                    if (!eval_type_side(t, !right_side, right_side ? prob.L : 0.0, true, ce, best_u, small_st)) return res;
                }
                commit_unit(best_u, ce, rem, dummy_cache, dummy_dirty);
            }
        }

        res.max_x = prob.L;
        res.success = true;
        res.placed = move(checker.placed);
        return res;
    } else if (strat.arch == 4) {
        // ARCHITECTURE 4: PERIODIC STRIP BLOCK TILING + INTERLOCK PITCH + TAIL FILL!
        int K = max(1, min(target_n, strat.chunk_sets));
        Strategy sub_st = strat;
        sub_st.arch = 1;
        sub_st.chunk_sets = 0;
        double blk_L = min(L_virt, max(1200.0, (K * prob.set_area / (0.45 * prob.W)) + 500.0));
        PackResult blk = run_pack(prob, units, single_unit_of_type, selfpair_unit_of_type, strips_of_type,
                                  K, sub_st, step, blk_L, false, rng, jitter, deadline);
        if (blk.placed.empty()) return res;
        double B_L = jostle_compact(blk.placed, blk_L, prob.W, deadline);
        if (B_L <= 0.0 || B_L > L_virt) return res;

        auto collides_at_dx = [&](double dx) -> bool {
            for (const auto& a : blk.placed) {
                for (const auto& b : blk.placed) {
                    double b_minx = b.minx + dx, b_maxx = b.maxx + dx;
                    if (a.maxx + SAFE_KERF <= b_minx || b_maxx + SAFE_KERF <= a.minx ||
                        a.maxy + SAFE_KERF <= b.miny || b.maxy + SAFE_KERF <= a.miny) continue;
                    if (!a.is_circle && !b.is_circle) {
                        if (polys_too_close(*a.geom_ptr, a.dx, a.dy, *b.geom_ptr, b.dx + dx, b.dy, SAFE_KERF)) return true;
                    } else if (a.is_circle && b.is_circle) {
                        double rx = (a.dx + a.radius) - (b.dx + dx + b.radius);
                        double ry = (a.dy + a.radius) - (b.dy + b.radius);
                        double thr = a.radius + b.radius + SAFE_KERF;
                        if (rx * rx + ry * ry < thr * thr) return true;
                    } else if (!a.is_circle && b.is_circle) {
                        if (poly_circle_too_close(*a.geom_ptr, a.dx, a.dy, b.dx + dx + b.radius, b.dy + b.radius, b.radius, SAFE_KERF)) return true;
                    } else {
                        if (poly_circle_too_close(*b.geom_ptr, b.dx + dx, b.dy, a.dx + a.radius, a.dy + a.radius, a.radius, SAFE_KERF)) return true;
                    }
                }
            }
            return false;
        };

        double lo_p = B_L * 0.55, hi_p = B_L + SAFE_KERF + 0.5;
        for (int it = 0; it < 16; ++it) {
            double mid = 0.5 * (lo_p + hi_p);
            if (collides_at_dx(mid)) lo_p = mid;
            else hi_p = mid;
        }
        double P_L = hi_p;

        int max_copies_fit = (L_virt >= B_L) ? (1 + (int)floor((L_virt - B_L) / P_L)) : 0;
        int M = min(target_n / K, max_copies_fit);
        if (M <= 0) return res;

        for (int c = 0; c < M; ++c) {
            double ox = c * P_L;
            for (auto ps : blk.placed) {
                ps.dx += ox; ps.minx += ox; ps.maxx += ox;
                checker.add_sub(ps);
                sheet.stamp_placed_sub(ps);
                cur_max_x = max(cur_max_x, ps.maxx);
            }
        }

        int rem_sets = target_n - M * K;
        if (rem_sets > 0) {
            vector<int> types(T);
            iota(types.begin(), types.end(), 0);
            sort(types.begin(), types.end(), [&](int a, int b) { return prob.pieces[a].area > prob.pieces[b].area; });
            vector<CandEval> dummy_cache(U);
            vector<uint8_t> dummy_dirty(U, 1);
            vector<int> rem(T, 0);
            for (int t = 0; t < T; ++t) rem[t] = rem_sets * prob.pieces[t].quantity;
            for (int t : types) {
                while (rem[t] > 0) {
                    if ((step_num & 7) == 0 && expired()) return res;
                    int u_s = single_unit_of_type[t];
                    int u_p = selfpair_unit_of_type[t];
                    CandEval cs = find_best_for_unit(prob, units[u_s].vars, hints[u_s], sheet, checker, strat,
                                                     step, L_virt, cur_max_x, step_num, rng, jitter, true);
                    CandEval cp;
                    if (strat.allow_pairs && u_p != -1 && rem[t] >= 2)
                        cp = find_best_for_unit(prob, units[u_p].vars, hints[u_p], sheet, checker, strat,
                                                step, L_virt, cur_max_x, step_num, rng, jitter, true);
                    if (!cs.valid && !cp.valid) return res;
                    bool pick_pair = (cp.valid && (!cs.valid || cp.score <= cs.score));
                    if (pick_pair) commit_unit(u_p, cp, rem, dummy_cache, dummy_dirty);
                    else commit_unit(u_s, cs, rem, dummy_cache, dummy_dirty);
                }
            }
        }
    } else if (strat.arch == 5 || strat.arch == 6) {
        // ARCHITECTURE 5: COLUMN-MATCHED MULTI-TYPE BEST-FIT PACKING + FAST MONOTONIC CACHE
        // ARCHITECTURE 6: PROPORTIONAL-BALANCE & BEST-COLUMN-EFFICIENCY COLUMN-FIT
        vector<int> types(T);
        iota(types.begin(), types.end(), 0);
        if (!strat.type_order.empty()) types = strat.type_order;
        else sort(types.begin(), types.end(), [&](int a, int b) { return prob.pieces[a].area > prob.pieces[b].area; });

        vector<CandEval> dummy_cache(U);
        vector<uint8_t> dummy_dirty(U, 1);
        vector<int> main_types, small_types;
        vector<uint8_t> is_main_t(T, 0);
        vector<int> rem(T, 0), init_rem(T, 1);
        for (int t : types) {
            rem[t] = target_n * prob.pieces[t].quantity;
            init_rem[t] = max(1, rem[t]);
            if (prob.pieces[t].area >= 3500.0 || T <= 4) { main_types.push_back(t); is_main_t[t] = 1; }
            else small_types.push_back(t);
        }

        auto eval_type_col = [&](int t, double cap_L, bool upd_h, CandEval& out_ce, int& out_u, const Strategy& est) -> bool {
            int u_s = single_unit_of_type[t];
            int u_p = selfpair_unit_of_type[t];
            int u_c1 = -1, u_c2 = -1;
            bool allow_p = est.allow_pairs && (est.type_pair.empty() || est.type_pair[t] != 0);
            if (allow_p) pick_strip_cands(t, rem[t], u_c1, u_c2);
            int cands_u[4] = {u_s, u_p, u_c1, u_c2};
            CandEval cands_ce[4];
            cands_ce[0] = find_best_for_unit(prob, units[u_s].vars, hints[u_s], sheet, checker, est,
                                             step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            if (allow_p && u_p != -1 && rem[t] >= 2) {
                cands_ce[1] = find_best_for_unit(prob, units[u_p].vars, hints[u_p], sheet, checker, est,
                                                 step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            }
            if (u_c1 != -1) {
                cands_ce[2] = find_best_for_unit(prob, units[u_c1].vars, hints[u_c1], sheet, checker, est,
                                                 step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            }
            if (u_c2 != -1) {
                cands_ce[3] = find_best_for_unit(prob, units[u_c2].vars, hints[u_c2], sheet, checker, est,
                                                 step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            }
            int chosen = -1;
            for (int k = 0; k < 4; ++k) {
                if (cands_ce[k].valid && (chosen == -1 || cands_ce[k].score < cands_ce[chosen].score)) chosen = k;
            }
            if (chosen == -1) return false;
            out_ce = cands_ce[chosen];
            out_u = cands_u[chosen];
            return true;
        };

        int total_main_rem = 0;
        for (int t : main_types) total_main_rem += rem[t];

        // Monotonic fail-cap & bbox-dirty cache for Step A (3-5x speedup on 12-16 type sheets!)
        vector<double> type_fail_cap(T, -1.0);
        vector<double> unit_fail_cap(U, -1.0);
        vector<CandEval> sa_ce(T);
        vector<int> sa_u(T, -1);
        vector<uint8_t> sa_dirty(T, 1);

        while (total_main_rem > 0) {
            if ((step_num & 7) == 0 && expired()) return res;
            int best_u = -1;
            CandEval best_ce;

            // Step A: Try filling INSIDE current column frontier `cur_max_x + col_slack` across remaining main types!
            if (cur_max_x > 50.0) {
                double best_fill_val = -1e18;
                double tight_cap = min(L_virt, cur_max_x + strat.col_slack);
                double min_rem_dim = 1e18;
                if (strat.arch == 6) {
                    for (int t2 : main_types) {
                        if (rem[t2] <= 0) continue;
                        for (const auto& v : units[single_unit_of_type[t2]].vars) {
                            min_rem_dim = min(min_rem_dim, min(v.w, v.h));
                        }
                    }
                }
                for (int t : main_types) {
                    if (rem[t] <= 0) continue;
                    if (tight_cap <= type_fail_cap[t] + 1e-4) continue;
                    if (!sa_dirty[t]) {
                        int u_c = sa_u[t];
                        if (u_c == -1 || !sa_ce[t].valid || sa_ce[t].maxx > tight_cap ||
                            rem[t] < units[u_c].count ||
                            !checker.is_valid(units[u_c].vars[sa_ce[t].var_idx], sa_ce[t].x, sa_ce[t].y)) {
                            sa_dirty[t] = 1;
                        }
                    }
                    if (sa_dirty[t]) {
                        CandEval ce; int u = -1;
                        if (!eval_type_col(t, tight_cap, false, ce, u, strat)) {
                            type_fail_cap[t] = tight_cap;
                            sa_ce[t] = CandEval(); sa_u[t] = -1; sa_dirty[t] = 0;
                            continue;
                        }
                        sa_ce[t] = ce; sa_u[t] = u; sa_dirty[t] = 0;
                    }
                    const CandEval& ce = sa_ce[t];
                    int u = sa_u[t];
                    double rem_w = (strat.arch == 6) ? (0.8 + 0.4 * ((double)rem[t] / init_rem[t])) : 1.0;
                    double knap_adj = 0.0;
                    if (strat.arch == 6 && strat.y_mode == 0 && min_rem_dim < 1e17) {
                        double top_gap = prob.W - ce.maxy_box;
                        if (top_gap <= 55.0) knap_adj = 22000.0;
                        else if (top_gap < min_rem_dim - 4.0) knap_adj = -32000.0;
                    }
                    double val = units[u].total_area * rem_w + knap_adj - 80.0 * max(0.0, ce.maxx - cur_max_x) - 0.5 * ce.x;
                    if (val > best_fill_val) {
                        best_fill_val = val;
                        best_u = u;
                        best_ce = ce;
                    }
                }
                if (strat.allow_pairs) {
                    for (int u = 0; u < U; ++u) {
                        const auto& ug = units[u];
                        if (ug.count < 2 || ug.t2 == -1 || ug.t1 == ug.t2 || !is_main_t[ug.t1] || !is_main_t[ug.t2]) continue;
                        int each = ug.count / 2;
                        if (rem[ug.t1] < each || rem[ug.t2] < each) continue;
                        bool is_hetero_strip = (ug.count >= 4);
                        bool both_odd = (ug.count == 2 && (rem[ug.t1] & 1) != 0 && (rem[ug.t2] & 1) != 0);
                        if (!strat.allow_cross && !both_odd && !is_hetero_strip) continue;
                        if (tight_cap <= unit_fail_cap[u] + 1e-4) continue;
                        CandEval ce = find_best_for_unit(prob, ug.vars, hints[u], sheet, checker, strat,
                                                         step, tight_cap, cur_max_x, step_num, rng, jitter, false);
                        if (!ce.valid) { unit_fail_cap[u] = tight_cap; continue; }
                        double mult = is_hetero_strip ? 1.18 : (both_odd ? 1.14 : 1.05);
                        double val = ug.total_area * mult - 80.0 * max(0.0, ce.maxx - cur_max_x) - 0.5 * ce.x;
                        if (val > best_fill_val) {
                            best_fill_val = val;
                            best_u = u;
                            best_ce = ce;
                        }
                    }
                }
            }

            // Step B: Open next column
            if (best_u == -1) {
                if (strat.arch == 6) {
                    double best_col_sc = -1e18;
                    int checked = 0;
                    for (int t : main_types) {
                        if (rem[t] <= 0) continue;
                        CandEval ce; int u = -1;
                        if (!eval_type_col(t, L_virt, true, ce, u, strat)) continue;
                        double dx = max(12.0, ce.maxx - cur_max_x);
                        double rem_ratio = (double)rem[t] / init_rem[t];
                        double sc = (units[u].total_area / dx) * (0.70 + 0.45 * rem_ratio);
                        if (sc > best_col_sc) {
                            best_col_sc = sc;
                            best_u = u;
                            best_ce = ce;
                        }
                        if (++checked >= 6) break;
                    }
                    if (strat.allow_pairs) {
                        for (int u = 0; u < U; ++u) {
                            const auto& ug = units[u];
                            if (ug.count < 4 || ug.t2 == -1 || ug.t1 == ug.t2 || !is_main_t[ug.t1] || !is_main_t[ug.t2]) continue;
                            int each = ug.count / 2;
                            if (rem[ug.t1] < each || rem[ug.t2] < each) continue;
                            CandEval ce = find_best_for_unit(prob, ug.vars, hints[u], sheet, checker, strat,
                                                             step, L_virt, cur_max_x, step_num, rng, jitter, true);
                            if (!ce.valid) continue;
                            double dx = max(12.0, ce.maxx - cur_max_x);
                            double rem_ratio = 0.5 * ((double)rem[ug.t1] / init_rem[ug.t1] + (double)rem[ug.t2] / init_rem[ug.t2]);
                            double sc = (ug.total_area / dx) * (0.75 + 0.45 * rem_ratio);
                            if (sc > best_col_sc) {
                                best_col_sc = sc;
                                best_u = u;
                                best_ce = ce;
                            }
                        }
                    }
                    if (best_u == -1) return res;
                } else {
                    for (int t : main_types) {
                        if (rem[t] <= 0) continue;
                        if (!eval_type_col(t, L_virt, true, best_ce, best_u, strat)) return res;
                        break;
                    }
                }
            }
            if (best_u == -1) return res;
            int cnt = units[best_u].count;
            double old_mx = cur_max_x;
            const Variant& bv = units[best_u].vars[best_ce.var_idx];
            double margin = SAFE_KERF + step * 2.0;
            double b0x = best_ce.x - margin, b0y = best_ce.y - margin;
            double b1x = best_ce.x + bv.w + margin, b1y = best_ce.y + bv.h + margin;
            commit_unit(best_u, best_ce, rem, dummy_cache, dummy_dirty);
            total_main_rem -= cnt;
            bool grew = (cur_max_x > old_mx + 1e-4);
            for (int t : main_types) {
                if (grew) sa_dirty[t] = 1;
                else if (!sa_dirty[t] && sa_ce[t].valid) {
                    if (!(sa_ce[t].maxx_box < b0x || b1x < sa_ce[t].minx_box ||
                          sa_ce[t].maxy_box < b0y || b1y < sa_ce[t].miny_box)) {
                        sa_dirty[t] = 1;
                    }
                }
            }
        }

        Strategy small_st = strat;
        small_st.y_stride = 1;
        for (int t : small_types) {
            while (rem[t] > 0) {
                if ((step_num & 7) == 0 && expired()) return res;
                CandEval ce; int best_u = -1;
                if (!eval_type_col(t, L_virt, true, ce, best_u, small_st)) return res;
                commit_unit(best_u, ce, rem, dummy_cache, dummy_dirty);
            }
        }
    } else {
        // ARCHITECTURE 1 (Grouped + Multi-Type Flush-1500 Top-Off!) & ARCHITECTURE 2 (Chunked Wave)
        vector<int> types(T);
        iota(types.begin(), types.end(), 0);
        if (!strat.type_order.empty()) types = strat.type_order;
        else sort(types.begin(), types.end(), [&](int a, int b) { return prob.pieces[a].area > prob.pieces[b].area; });

        int waves = (strat.arch == 2) ? max(1, (target_n + strat.chunk_sets - 1) / strat.chunk_sets) : 1;
        int sets_assigned = 0;

        vector<CandEval> dummy_cache(U);
        vector<uint8_t> dummy_dirty(U, 1);

        vector<int> main_types, small_types;
        for (int t : types) {
            if (prob.pieces[t].area >= 3500.0 || T <= 4) main_types.push_back(t);
            else small_types.push_back(t);
        }

        auto eval_type_left = [&](int t, const vector<int>& rem, double cap_L, bool upd_h, CandEval& out_ce, int& out_u, const Strategy& est) -> bool {
            int u_s = single_unit_of_type[t];
            int u_p = selfpair_unit_of_type[t];
            int u_c1 = -1, u_c2 = -1;
            bool allow_p = est.allow_pairs && (est.type_pair.empty() || est.type_pair[t] != 0);
            if (allow_p) pick_strip_cands(t, rem[t], u_c1, u_c2);
            int cands_u[4] = {u_s, u_p, u_c1, u_c2};
            CandEval cands_ce[4];
            cands_ce[0] = find_best_for_unit(prob, units[u_s].vars, hints[u_s], sheet, checker, est,
                                             step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            if (allow_p && u_p != -1 && rem[t] >= 2) {
                cands_ce[1] = find_best_for_unit(prob, units[u_p].vars, hints[u_p], sheet, checker, est,
                                                 step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            }
            if (u_c1 != -1) {
                cands_ce[2] = find_best_for_unit(prob, units[u_c1].vars, hints[u_c1], sheet, checker, est,
                                                 step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            }
            if (u_c2 != -1) {
                cands_ce[3] = find_best_for_unit(prob, units[u_c2].vars, hints[u_c2], sheet, checker, est,
                                                 step, cap_L, cur_max_x, step_num, rng, jitter, upd_h);
            }
            int chosen = -1;
            bool chosen_in = false;
            for (int k = 0; k < 4; ++k) {
                if (!cands_ce[k].valid) continue;
                bool in_col = (cands_ce[k].maxx <= cur_max_x + 12.0);
                if (chosen == -1 || (in_col && !chosen_in) || (in_col == chosen_in && cands_ce[k].score < cands_ce[chosen].score)) {
                    chosen = k;
                    chosen_in = in_col;
                }
            }
            if (chosen == -1) return false;
            out_ce = cands_ce[chosen];
            out_u = cands_u[chosen];
            return true;
        };

        double last_fail_lx = -1.0;
        for (int w = 0; w < waves; ++w) {
            int wave_sets = (w + 1 == waves) ? (target_n - sets_assigned) : min(strat.chunk_sets, target_n - sets_assigned);
            if (wave_sets <= 0) break;
            sets_assigned += wave_sets;

            vector<int> rem(T, 0);
            for (int t : main_types) rem[t] = wave_sets * prob.pieces[t].quantity;

            for (int t : main_types) {
                while (rem[t] > 0) {
                    if ((step_num & 7) == 0 && expired()) return res;
                    CandEval ce; int best_u = -1;
                    if (!eval_type_left(t, rem, L_virt, true, ce, best_u, strat)) return res;

                    // Fast Bounded Opportunistic Multi-Type Flush-1500 Top-Off!
                    if (cur_max_x > 50.0 && ce.maxx > cur_max_x + 25.0 && fabs(cur_max_x - last_fail_lx) > 1.0) {
                        int top_u = -1;
                        CandEval top_ce;
                        double best_top_area = -1.0;
                        double tight_cap = min(L_virt, cur_max_x + 16.0);
                        for (int t2 : main_types) {
                            if (t2 == t || rem[t2] <= 0) continue;
                            CandEval ce2; int u2 = -1;
                            if (!eval_type_left(t2, rem, tight_cap, false, ce2, u2, strat)) continue;
                            if (units[u2].total_area > best_top_area) {
                                best_top_area = units[u2].total_area;
                                top_u = u2;
                                top_ce = ce2;
                            }
                        }
                        if (top_u != -1) {
                            commit_unit(top_u, top_ce, rem, dummy_cache, dummy_dirty);
                            continue;
                        } else {
                            last_fail_lx = cur_max_x;
                        }
                    }
                    commit_unit(best_u, ce, rem, dummy_cache, dummy_dirty);
                }
            }
        }
        vector<int> srem(T, 0);
        for (int t : small_types) srem[t] = target_n * prob.pieces[t].quantity;
        Strategy small_st = strat;
        small_st.y_stride = 1;
        for (int t : small_types) {
            while (srem[t] > 0) {
                if ((step_num & 7) == 0 && expired()) return res;
                CandEval ce; int best_u = -1;
                if (!eval_type_left(t, srem, L_virt, true, ce, best_u, small_st)) return res;
                commit_unit(best_u, ce, srem, dummy_cache, dummy_dirty);
            }
        }
    }

    if (allow_jostle && cur_max_x > prob.L && cur_max_x <= prob.L + 220.0 && !expired()) {
        cur_max_x = jostle_compact(checker.placed, L_virt, prob.W, deadline, &units, &single_unit_of_type, &prob);
        // Multi-Zone Ruin-and-Recreate LNS + Strip-Aware Tail Repack ONLY when very close to 6000 mm!
        if (cur_max_x > prob.L && cur_max_x <= prob.L + 115.0 && !expired()) {
            int max_tpass = (cur_max_x <= prob.L + 32.0) ? 4 : ((cur_max_x <= prob.L + 68.0) ? 2 : 1);
            double max_p_area = 0.0;
            for (const auto& pc : prob.pieces) max_p_area = max(max_p_area, pc.area);

            for (int tpass = 0; tpass < max_tpass && cur_max_x > prob.L && !expired(); ++tpass) {
                const auto& cur_best = checker.placed;
                int nb = (int)cur_best.size();
                if (nb < 6) break;
                vector<int> ord(nb);
                iota(ord.begin(), ord.end(), 0);
                sort(ord.begin(), ord.end(), [&](int a, int b) { return cur_best[a].maxx > cur_best[b].maxx; });

                vector<uint8_t> is_rem(nb, 0);
                vector<int> trem(T, 0);
                if (tpass == 0) {
                    // Pass 0: Rightmost 18% tail repack with full sub-strips + pairs!
                    int n_rem = max(4, min(nb / 3, (int)(nb * 0.18)));
                    for (int k = 0; k < n_rem; ++k) { is_rem[ord[k]] = 1; trem[cur_best[ord[k]].piece_idx]++; }
                } else if (tpass == 1) {
                    // Pass 1: Rightmost 16% tail + medium/small fillers across [0.22*L, max_x] so backbone collapses!
                    int n_tail = max(4, min(nb / 4, (int)(nb * 0.16)));
                    int cap_tot = max(6, (int)(nb * 0.32));
                    int cnt_rem = 0;
                    for (int k = 0; k < n_tail; ++k) {
                        is_rem[ord[k]] = 1; trem[cur_best[ord[k]].piece_idx]++; cnt_rem++;
                    }
                    for (int k = n_tail; k < nb && cnt_rem < cap_tot; ++k) {
                        int idx = ord[k];
                        if (cur_best[idx].minx > 0.22 * prob.L &&
                            prob.pieces[cur_best[idx].piece_idx].area < 0.35 * max_p_area) {
                            is_rem[idx] = 1; trem[cur_best[idx].piece_idx]++; cnt_rem++;
                        }
                    }
                } else {
                    // Pass 2 & 3: Sparse-Window Ruin-and-Recreate! Find lowest-density 900mm vertical slice + extreme tail!
                    const int NBINS = 10;
                    double bw = cur_max_x / NBINS;
                    vector<double> b_area(NBINS, 0.0);
                    for (int i = 0; i < nb; ++i) {
                        int b = min(NBINS - 1, max(0, (int)(0.5 * (cur_best[i].minx + cur_best[i].maxx) / max(1.0, bw))));
                        b_area[b] += prob.pieces[cur_best[i].piece_idx].area;
                    }
                    int worst_b = 1;
                    double worst_a = 1e30;
                    for (int b = (tpass == 2 ? 1 : 2); b < NBINS - 1; ++b) {
                        if (b_area[b] < worst_a) { worst_a = b_area[b]; worst_b = b; }
                    }
                    double wx0 = worst_b * bw - 120.0, wx1 = (worst_b + 1) * bw + 180.0;
                    int cap_tot = max(8, (int)(nb * 0.36));
                    int cnt_rem = 0;
                    int n_tail = max(3, (int)(nb * 0.10));
                    for (int k = 0; k < n_tail && cnt_rem < cap_tot; ++k) {
                        is_rem[ord[k]] = 1; trem[cur_best[ord[k]].piece_idx]++; cnt_rem++;
                    }
                    for (int i = 0; i < nb && cnt_rem < cap_tot; ++i) {
                        if (is_rem[i]) continue;
                        double cx = 0.5 * (cur_best[i].minx + cur_best[i].maxx);
                        if (cx >= wx0 && cx <= wx1) {
                            is_rem[i] = 1; trem[cur_best[i].piece_idx]++; cnt_rem++;
                        }
                    }
                }
                vector<int> tord;
                for (int t = 0; t < T; ++t) if (trem[t] > 0) tord.push_back(t);
                sort(tord.begin(), tord.end(), [&](int a, int b) { return prob.pieces[a].area > prob.pieces[b].area; });

                vector<PlacedSub> backbone;
                backbone.reserve(nb);
                for (int i = 0; i < nb; ++i) if (!is_rem[i]) backbone.push_back(cur_best[i]);
                if (tpass >= 1 && !backbone.empty()) {
                    jostle_compact(backbone, L_virt, prob.W, deadline);
                }

                SheetBitset sh2; sh2.init(L_virt, prob.W, step);
                SpatialChecker ck2(L_virt, prob.W);
                double pref_max = 0.0;
                for (const auto& bs : backbone) {
                    ck2.add_sub(bs);
                    sh2.stamp_placed_sub(bs);
                    pref_max = max(pref_max, bs.maxx);
                }
                Strategy tail_st = strat;
                tail_st.ortho_only = (tpass != 3);
                tail_st.y_stride = (cur_max_x <= prob.L + 60.0) ? 1 : 2;
                tail_st.w_env = (tpass == 2) ? 2.2 : 1.6;
                tail_st.w_contact = 3.6;
                tail_st.y_mode = (tpass & 1) ? 2 : 0;
                vector<vector<int>> thints(U);
                for (int u = 0; u < U; ++u) thints[u].assign(units[u].vars.size(), 0);
                bool ok = true;
                for (int t : tord) {
                    while (trem[t] > 0) {
                        if (expired()) { ok = false; break; }
                        int u_s = single_unit_of_type[t];
                        int u_p = selfpair_unit_of_type[t];
                        int u_c1 = -1, u_c2 = -1;
                        pick_strip_cands(t, trem[t], u_c1, u_c2);
                        int cu[4] = {u_s, (u_p != -1 && trem[t] >= 2) ? u_p : -1, u_c1, u_c2};
                        int bu = -1;
                        CandEval bce;
                        for (int k = 0; k < 4; ++k) {
                            if (cu[k] == -1) continue;
                            CandEval ce = find_best_for_unit(prob, units[cu[k]].vars, thints[cu[k]], sh2, ck2, tail_st,
                                                             step, L_virt, pref_max, tpass, rng, true, true);
                            if (ce.valid && (bu == -1 || ce.score < bce.score)) {
                                bu = cu[k]; bce = ce;
                            }
                        }
                        if (bu == -1) { ok = false; break; }
                        const Variant& bv = units[bu].vars[bce.var_idx];
                        ck2.compact(bv, bce.x, bce.y, -1, bce.ydir);
                        ck2.add_variant(bv, bce.x, bce.y);
                        sh2.stamp(bv, (int)llround(bce.x / step), (int)llround(bce.y / step));
                        pref_max = max(pref_max, bce.x + bv.w);
                        trem[t] -= units[bu].count;
                    }
                    if (!ok) break;
                }
                if (ok && !expired()) {
                    pref_max = jostle_compact(ck2.placed, L_virt, prob.W, deadline, &units, &single_unit_of_type, &prob);
                    if (pref_max < cur_max_x) {
                        cur_max_x = pref_max;
                        checker.placed = move(ck2.placed);
                    }
                }
            }
        }
    }

    res.max_x = cur_max_x;
    res.success = (cur_max_x <= prob.L);
    res.placed = move(checker.placed);
    return res;
}

void write_output(const string& path, const Problem& prob, const vector<PlacedSub>& placed, int n_sets, bool demo_id_mode) {
    vector<vector<const PlacedSub*>> by_type(prob.pieces.size());
    for (const auto& ps : placed) {
        if (ps.piece_idx >= 0 && (size_t)ps.piece_idx < prob.pieces.size())
            by_type[ps.piece_idx].push_back(&ps);
    }
    int safe_sets = n_sets;
    for (size_t t = 0; t < prob.pieces.size(); ++t) {
        int qty = max(1, prob.pieces[t].quantity);
        safe_sets = min(safe_sets, (int)by_type[t].size() / qty);
    }

    ofstream out(path);
    out << fixed << setprecision(9);
    out << "{\n  \"placements\": [\n";
    bool first = true;
    for (int s = 0; s < safe_sets; ++s) {
        for (size_t t = 0; t < prob.pieces.size(); ++t) {
            int qty = prob.pieces[t].quantity;
            for (int q = 0; q < qty; ++q) {
                const PlacedSub* ps = by_type[t][s * qty + q];
                if (!first) out << ",\n";
                first = false;
                string pid = prob.pieces[t].id;
                if (demo_id_mode) pid += to_string(q + 1);
                out << "    {\"set_id\": " << (s + 1) << ", \"piece_id\": \"" << pid << "\", ";
                if (ps->is_circle) {
                    out << "\"center\": [" << (ps->dx + ps->radius) << ", " << (ps->dy + ps->radius) << "]}";
                } else {
                    out << "\"vertices\": [";
                    const auto& verts = ps->geom_ptr->verts;
                    for (size_t k = 0; k < verts.size(); ++k) {
                        if (k > 0) out << ",";
                        out << "[" << (ps->dx + verts[k].x) << "," << (ps->dy + verts[k].y) << "]";
                    }
                    out << "]}";
                }
            }
        }
    }
    out << "\n  ]\n}\n";
    out.flush();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: solver <input.json> <output.json> [--demo-id] [--strict-ortho] [--time=15] [--angles=36] [--step=2.5]\n";
        return 1;
    }
    string inp_path = argv[1];
    string out_path = argv[2];
    bool demo_id_mode = false;
    bool strict_ortho = false;
    bool debug_mode = false;
    int num_threads = max(1, min(20, (int)std::thread::hardware_concurrency()));
    double time_limit = 100.0;
    int num_angles = 16;
    double step = 3.0;
    bool user_set_step = false;

    for (int i = 3; i < argc; ++i) {
        string a = argv[i];
        if (a == "--demo-id") demo_id_mode = true;
        else if (a == "--strict-ortho") strict_ortho = true;
        else if (a == "--debug") debug_mode = true;
        else if (a == "--no-cont-rot") g_no_cont_rot = true;
        else if (a.rfind("--threads=", 0) == 0) num_threads = max(1, stoi(a.substr(10)));
        else if (a.rfind("--time=", 0) == 0) time_limit = stod(a.substr(7));
        else if (a.rfind("--angles=", 0) == 0) num_angles = stoi(a.substr(9));
        else if (a.rfind("--step=", 0) == 0) { step = stod(a.substr(7)); user_set_step = true; }
    }

    auto t0 = chrono::steady_clock::now();
    auto deadline = t0 + chrono::milliseconds((long long)(time_limit * 1000.0));
    auto elapsed = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };

    Problem prob = load_problem(inp_path);
    int theoretical_max = (prob.set_area > 0) ? (int)floor((prob.L * prob.W) / prob.set_area) : 0;
    int T = (int)prob.pieces.size();
    int set_pcs_cnt = 0;
    for (const auto& pc : prob.pieces) set_pcs_cnt += pc.quantity;
    if (!user_set_step && !strict_ortho && (theoretical_max <= 12 || theoretical_max * set_pcs_cnt <= 260)) {
        step = 2.0;
    }
    cerr << "Loaded " << inp_path << ": types=" << T
         << " set_area=" << fixed << setprecision(0) << prob.set_area
         << " n_upper=" << theoretical_max << " step=" << setprecision(1) << step << "\n";

    vector<UnitGroup> units;
    vector<int> single_unit_of_type(T, -1), selfpair_unit_of_type(T, -1);
    vector<vector<int>> strips_of_type(T);
    int n_self_pairs = 0, n_cross_pairs = 0, n_col_strips = 0, n_hetero_strips = 0;

    vector<UnitGroup> single_ugs(T), selfpair_ugs(T);
    vector<vector<UnitGroup>> colstrip_ugs(T);
    vector<uint8_t> has_selfpair(T, 0);
    struct CrossCand { double score; int t1, t2; };
    vector<CrossCand> ranked_cross;
    vector<pair<int, int>> cross_cands;
    if (!strict_ortho) {
        for (int t1 = 0; t1 < T; ++t1) {
            if (prob.pieces[t1].is_circle || prob.pieces[t1].area < 3500.0 || prob.pieces[t1].mbr_fill > 0.93) continue;
            for (int t2 = t1 + 1; t2 < T; ++t2) {
                if (prob.pieces[t2].is_circle || prob.pieces[t2].area < 3500.0 || prob.pieces[t2].mbr_fill > 0.93) continue;
                double ratio = max(prob.pieces[t1].area, prob.pieces[t2].area) / min(prob.pieces[t1].area, prob.pieces[t2].area);
                if (ratio <= 3.8) {
                    double odd_bonus = ((prob.pieces[t1].quantity & 1) && (prob.pieces[t2].quantity & 1)) ? 1.35 : 1.0;
                    double arch_bonus = (prob.pieces[t1].mbr_fill < 0.55 && prob.pieces[t2].mbr_fill < 0.55) ? 2.5 : 1.0;
                    double sc = (prob.pieces[t1].area + prob.pieces[t2].area) * odd_bonus * arch_bonus / (0.04 + fabs(ratio - 1.0));
                    ranked_cross.push_back({sc, t1, t2});
                }
            }
        }
        sort(ranked_cross.begin(), ranked_cross.end(), [](const CrossCand& a, const CrossCand& b) {
            return a.score > b.score;
        });
        for (size_t i = 0; i < ranked_cross.size() && cross_cands.size() < 16; ++i) {
            cross_cands.push_back({ranked_cross[i].t1, ranked_cross[i].t2});
        }
    }
    int C = (int)cross_cands.size();
    vector<UnitGroup> cross_ugs(C), hetero_ugs(C);
    vector<uint8_t> has_cross(C, 0), has_hetero(C, 0);
    {
        std::atomic<int> task_idx(0);
        int total_tasks = T + C;
        int n_pre = max(1, min(num_threads, total_tasks));
        vector<std::thread> pth;
        for (int wi = 0; wi < n_pre; ++wi) {
            pth.emplace_back([&]() {
                while (true) {
                    int task = task_idx.fetch_add(1);
                    if (task >= total_tasks) break;
                    if (task < T) {
                        int t = task;
                        const auto& pd = prob.pieces[t];
                        bool is_m = (pd.area >= 0.04 * prob.set_area || pd.area >= 3500.0 || T <= 4);
                        vector<pair<double, bool>> angs;
                        if (pd.is_circle) {
                            angs.push_back({0.0, true});
                        } else {
                            for (int k = 0; k < 4; ++k) angs.push_back({k * 90.0, true});
                            if (!strict_ortho) {
                                for (int k = 0; k < 4; ++k) {
                                    double d = fmod(pd.mbr_angle_deg + k * 90.0, 360.0);
                                    bool dup = false;
                                    for (auto& a : angs) if (fabs(a.first - d) < 2.0) dup = true;
                                    if (!dup) angs.push_back({d, true});
                                }
                                for (int k = 0; k < num_angles; ++k) {
                                    double d = 360.0 * k / num_angles;
                                    bool dup = false;
                                    for (auto& a : angs) if (fabs(a.first - d) < 2.0) dup = true;
                                    if (!dup) angs.push_back({d, false});
                                }
                                // Micro-rotations around MBR for Sparrow continuous unfreezing (zero cost for ortho_only!)
                                for (double off : {-5.0, -2.5, 2.5, 5.0}) {
                                    for (double base : {pd.mbr_angle_deg, pd.mbr_angle_deg + 180.0}) {
                                        double d = fmod(base + off + 360.0, 360.0);
                                        bool dup = false;
                                        for (auto& a : angs) if (fabs(a.first - d) < 1.2) dup = true;
                                        if (!dup) angs.push_back({d, false});
                                    }
                                }
                            }
                        }
                        UnitGroup ug_s;
                        ug_s.t1 = t; ug_s.t2 = -1; ug_s.count = 1; ug_s.total_area = pd.area; ug_s.is_main = is_m;
                        for (auto& ab : angs) {
                            Variant v = make_single_variant(pd, t, ab.first, ab.second, step, prob.W);
                            if (v.w <= prob.L && v.h <= prob.W) ug_s.vars.push_back(move(v));
                        }
                        single_ugs[t] = move(ug_s);
                        if (!strict_ortho && !pd.is_circle && pd.area >= 2500.0) {
                            auto pvars = build_general_pairs(pd, t, pd, t, step, prob.L, prob.W);
                            if (!pvars.empty()) {
                                UnitGroup ug_p;
                                ug_p.t1 = t; ug_p.t2 = t; ug_p.count = 2; ug_p.total_area = 2.0 * pd.area; ug_p.is_main = is_m;
                                ug_p.vars = move(pvars);
                                selfpair_ugs[t] = move(ug_p);
                                has_selfpair[t] = 1;
                            }
                            auto ladder = build_column_strips(pd, t, step, prob.L, prob.W);
                            for (auto& cvars : ladder) {
                                if (cvars.empty()) continue;
                                UnitGroup ug_cs;
                                ug_cs.t1 = t; ug_cs.t2 = t; ug_cs.count = cvars[0].count;
                                ug_cs.total_area = ug_cs.count * pd.area; ug_cs.is_main = is_m;
                                ug_cs.vars = move(cvars);
                                colstrip_ugs[t].push_back(move(ug_cs));
                            }
                        }
                    } else {
                        int c = task - T;
                        int t1 = cross_cands[c].first, t2 = cross_cands[c].second;
                        auto cvars = build_general_pairs(prob.pieces[t1], t1, prob.pieces[t2], t2, step, prob.L, prob.W);
                        if (!cvars.empty()) {
                            UnitGroup ug_c;
                            ug_c.t1 = t1; ug_c.t2 = t2; ug_c.count = 2;
                            ug_c.total_area = prob.pieces[t1].area + prob.pieces[t2].area;
                            ug_c.is_main = true;
                            ug_c.vars = move(cvars);
                            cross_ugs[c] = move(ug_c);
                            has_cross[c] = 1;
                        }
                        if (c < 6) {
                            auto hvars = build_hetero_strip(prob.pieces[t1], t1, prob.pieces[t2], t2, step, prob.L, prob.W);
                            if (!hvars.empty()) {
                                UnitGroup ug_h;
                                ug_h.t1 = t1; ug_h.t2 = t2; ug_h.count = hvars[0].count;
                                ug_h.total_area = hvars[0].total_area;
                                ug_h.is_main = true;
                                ug_h.vars = move(hvars);
                                hetero_ugs[c] = move(ug_h);
                                has_hetero[c] = 1;
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : pth) th.join();
    }
    for (int t = 0; t < T; ++t) {
        single_unit_of_type[t] = (int)units.size();
        units.push_back(move(single_ugs[t]));
        if (has_selfpair[t]) {
            selfpair_unit_of_type[t] = (int)units.size();
            units.push_back(move(selfpair_ugs[t]));
            n_self_pairs++;
        }
        for (auto& ug_cs : colstrip_ugs[t]) {
            strips_of_type[t].push_back((int)units.size());
            units.push_back(move(ug_cs));
            n_col_strips++;
        }
    }
    for (int c = 0; c < C && n_cross_pairs < 12; ++c) {
        if (has_cross[c]) {
            units.push_back(move(cross_ugs[c]));
            n_cross_pairs++;
        }
    }
    for (int c = 0; c < C && n_hetero_strips < 6; ++c) {
        if (has_hetero[c]) {
            units.push_back(move(hetero_ugs[c]));
            n_hetero_strips++;
        }
    }
    double step_fine = (step <= 2.1) ? 1.0 : min(1.5, step * 0.5);
    vector<UnitGroup> fine_units;
    if (!strict_ortho && step > 1.3) {
        int U_tot = (int)units.size();
        fine_units.resize(U_tot);
        std::atomic<int> fidx(0);
        int n_fth = max(1, min(num_threads, U_tot));
        vector<std::thread> fth;
        for (int wi = 0; wi < n_fth; ++wi) {
            fth.emplace_back([&]() {
                while (true) {
                    int u = fidx.fetch_add(1);
                    if (u >= U_tot) break;
                    const auto& ug = units[u];
                    UnitGroup& fug = fine_units[u];
                    fug.t1 = ug.t1; fug.t2 = ug.t2; fug.count = ug.count;
                    fug.total_area = ug.total_area; fug.is_main = ug.is_main;
                    for (const auto& v : ug.vars) {
                        if (!v.is_ortho_or_mbr) continue;
                        Variant fv = v;
                        rasterize_variant(fv, step_fine, prob.W);
                        fug.vars.push_back(move(fv));
                    }
                }
            });
        }
        for (auto& th : fth) th.join();
    }
    cerr << "[" << setprecision(2) << elapsed() << "s] Precomputed: " << n_self_pairs
         << " self-paired, " << n_col_strips << " sub-strips, " << n_hetero_strips << " hetero-strips, " << n_cross_pairs << " cross-paired.\n";

    // Build custom orderings: total-set-area order & hardest-geometry (lowest mbr_fill among main pieces) first!
    vector<int> ord_tot_area(T), ord_low_fill(T);
    iota(ord_tot_area.begin(), ord_tot_area.end(), 0);
    iota(ord_low_fill.begin(), ord_low_fill.end(), 0);
    sort(ord_tot_area.begin(), ord_tot_area.end(), [&](int a, int b) {
        return prob.pieces[a].area * prob.pieces[a].quantity > prob.pieces[b].area * prob.pieces[b].quantity;
    });
    sort(ord_low_fill.begin(), ord_low_fill.end(), [&](int a, int b) {
        bool ma = (prob.pieces[a].area >= 12000.0), mb = (prob.pieces[b].area >= 12000.0);
        if (ma != mb) return ma > mb;
        if (ma && fabs(prob.pieces[a].mbr_fill - prob.pieces[b].mbr_fill) > 0.04)
            return prob.pieces[a].mbr_fill < prob.pieces[b].mbr_fill;
        return prob.pieces[a].area > prob.pieces[b].area;
    });

    vector<Strategy> portfolio = {
        // Full 20-thread Wave-1 Portfolio: all 20 threads evaluate distinct structural strategies simultaneously!
        {"colfit_ortho_bot",         5, 0, true,  false, true,  0, 1.2, 0.25, 0.7, 0.05, 2.5, 24.0, 0, 2, {}},
        {"grouped_horiz_ortho_bot",  1, 0, true,  false, true,  0, 1.6, 0.15, 0.8, 0.05, 2.5, 26.0, 0, 2, {}},
        {"grouped_fine_ortho_bot",   1, 0, true,  false, true,  0, 1.6, 0.15, 0.8, 0.05, 2.5, 26.0, 0, 1, {}},
        {"sandwich_topoff_ortho_bot",3, 0, true,  false, true,  0, 1.0, 0.90, 0.2, 0.06, 2.5, 22.0, 0, 2, {}},
        {"colbest_ortho_bot",        6, 0, true,  false, true,  0, 1.2, 0.25, 0.7, 0.05, 2.5, 24.0, 0, 2, {}},
        {"grouped_lock_horiz_bot",   1, 0, true,  false, true,  1, 0.4, 0.05, 1.0, 0.05, 2.5, 26.0, 0, 2, {}},
        {"sandwich_lock_horiz_bot",  3, 0, true,  false, true,  1, 0.4, 0.05, 1.0, 0.05, 2.5, 26.0, 0, 2, {}},
        {"grouped_topoff_ortho_wall",1, 0, true,  false, true,  0, 1.0, 0.90, 0.2, 0.04, 2.5, 22.0, 2, 2, {}},
        {"colfit_cross_ortho_bot",   5, 0, true,  true,  true,  0, 1.2, 0.25, 0.7, 0.05, 2.5, 26.0, 0, 2, {}},
        {"colfit_fine_ortho_bot",    5, 0, true,  false, true,  0, 1.2, 0.25, 0.7, 0.05, 2.5, 24.0, 0, 1, {}},
        {"periodic2_any_bot",        4, 2, true,  false, true,  0, 1.2, 0.30, 0.7, 0.05, 2.5, 24.0, 0, 2, {}},
        {"skyline_pair_cross_bot",   0, 0, true,  true,  true,  0, 1.5, 0.20, 0.7, 0.05, 2.5, 26.0, 0, 2, {}},
        {"wave2_topoff_ortho_bot",   2, 2, true,  false, true,  0, 1.0, 0.90, 0.2, 0.06, 2.5, 22.0, 0, 2, {}},
        {"colfit_horiz_bot",         5, 0, true,  false, true,  1, 0.5, 0.05, 1.0, 0.05, 2.5, 26.0, 0, 2, {}},
        {"colbest_cross_fine_wall",  6, 0, true,  true,  true,  0, 1.1, 0.30, 0.7, 0.04, 3.0, 28.0, 2, 1, {}},
        {"colfit_totarea_ortho_bot", 5, 0, true,  true,  true,  0, 1.2, 0.25, 0.7, 0.05, 2.5, 26.0, 0, 2, ord_tot_area},
        {"grouped_totarea_ortho_bot",1, 0, true,  false, true,  0, 1.5, 0.20, 0.8, 0.05, 2.5, 26.0, 0, 2, ord_tot_area},
        {"colbest_lowfill_ortho_bot",6, 0, true,  true,  true,  0, 1.2, 0.25, 0.7, 0.05, 2.8, 28.0, 0, 2, ord_low_fill},
        {"colfit_freeang_bot",       5, 0, true,  true,  false, 0, 1.2, 0.25, 0.7, 0.05, 2.8, 26.0, 0, 2, {}},
        {"colfit_vert_ortho_wall",   5, 0, true,  false, true,  2, 1.1, 0.35, 0.6, 0.04, 2.5, 24.0, 2, 2, {}},
    };

    mt19937 rng(2026);
    int best_n = 0;
    vector<PlacedSub> best_placed;
    double L_virt = prob.L * 1.25;

    // Step 1: Ultra-fast binary search via colfit_ortho_bot (fallback to sandwich ONLY if lo fails)
    int lo = max(1, (int)floor(theoretical_max * 0.72)), hi = theoretical_max;
    int bs_idx = 0;
    {
        PackResult r0 = run_pack(prob, units, single_unit_of_type, selfpair_unit_of_type, strips_of_type,
                                 lo, portfolio[0], step, L_virt, false, rng, false, deadline);
        if (r0.success) {
            best_n = lo;
            best_placed = move(r0.placed);
        } else {
            PackResult r_fb = run_pack(prob, units, single_unit_of_type, selfpair_unit_of_type, strips_of_type,
                                       lo, portfolio[6], step, L_virt, false, rng, false, deadline);
            if (r_fb.success) {
                best_n = lo;
                best_placed = move(r_fb.placed);
                bs_idx = 6;
            } else {
                hi = lo - 1;
                lo = 0;
            }
        }
    }
    while (lo < hi && elapsed() < time_limit * 0.35) {
        int mid = (lo + hi + 1) / 2;
        PackResult r = run_pack(prob, units, single_unit_of_type, selfpair_unit_of_type, strips_of_type,
                                mid, portfolio[bs_idx], step, L_virt, false, rng, false, deadline);
        if (r.success) {
            lo = mid;
            if (mid > best_n) {
                best_n = mid;
                best_placed = move(r.placed);
                double util = 100.0 * best_n * prob.set_area / (prob.L * prob.W);
                cerr << "[" << setprecision(2) << elapsed() << "s] New best: N=" << best_n
                     << "/" << theoretical_max << " (" << util << "%) via " << portfolio[bs_idx].name
                     << " max_x=" << setprecision(1) << r.max_x << "\n";
            }
        } else {
            hi = mid - 1;
        }
    }

    // Step 2: PARALLEL Evolutionary Local Search + Sparrow Overlap-Separation on tight infeasible layouts!
    std::mutex best_mtx;
    std::atomic<int> shared_best(best_n);
    std::atomic<long long> total_runs(0);
    std::atomic<long long> sparrow_runs(0);
    const int P = (int)portfolio.size();

    struct NearLayout {
        double max_x;
        vector<PlacedSub> placed;
    };
    int near_target = -1;
    vector<NearLayout> near_pool;
    int elite_target = -1;
    Strategy elite_strat[3] = {portfolio[0], portfolio[1], portfolio[3]};
    double elite_max_x[3] = {1e18, 1e18, 1e18};
    bool elite_fine_done[3] = {false, false, false};
    std::atomic<bool> early_stop(false);
    double target_start_t = elapsed();
    double last_elite_drop_t = target_start_t;
    double basin_last_drop_t[3] = {target_start_t, target_start_t, target_start_t};
    int portfolio_done_cnt = 0;
    auto arch_basin = [](int arch) -> int {
        if (arch == 5 || arch == 6) return 0;
        if (arch == 1 || arch == 2) return 1;
        return 2;
    };

    auto init_gene = [&](Strategy& st) {
        if (st.type_order.empty()) {
            st.type_order.resize(T);
            iota(st.type_order.begin(), st.type_order.end(), 0);
            sort(st.type_order.begin(), st.type_order.end(), [&](int a, int b) {
                return prob.pieces[a].area > prob.pieces[b].area;
            });
        }
        if (st.type_pair.empty()) st.type_pair.assign(T, st.allow_pairs ? 1 : 0);
        if (st.type_orient.empty()) st.type_orient.assign(T, (uint8_t)st.orient_mode);
    };

    auto worker = [&](int tid) {
        mt19937 trng(2026u + 7919u * (unsigned)tid);
        int last_target = -1;
        int det_k = 0;
        int iter = tid;
        while (chrono::steady_clock::now() < deadline && !early_stop.load(std::memory_order_relaxed)) {
            int target = shared_best.load() + 1;
            if (target > theoretical_max) break;
            if (target != last_target) { last_target = target; det_k = tid; }

            int sp_mod = (near_target == target && !near_pool.empty() && near_pool[0].max_x <= prob.L + 55.0) ? 2 : 3;
            if (det_k >= P && (tid % sp_mod == 1)) {
                vector<PlacedSub> seed;
                double seed_x = 1e18;
                {
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (near_target == target && !near_pool.empty()) {
                        size_t idx_pick = (trng() % 3 == 0) ? 0 : (trng() % near_pool.size());
                        const auto& chosen = near_pool[idx_pick];
                        seed = chosen.placed;
                        seed_x = chosen.max_x;
                    }
                }
                double sparrow_lim = (theoretical_max <= 14) ? (prob.L + 240.0) : (prob.L + 195.0);
                if (!seed.empty() && seed_x <= sparrow_lim) {
                    sparrow_runs++;
                    double sp_best_x = seed_x;
                    if (sparrow_separate(prob, units, step, fine_units, step_fine, single_unit_of_type, seed, trng, deadline, shared_best, target, &early_stop, &sp_best_x)) {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        if (target > best_n) {
                            best_n = target;
                            best_placed = move(seed);
                            shared_best.store(target);
                            near_pool.clear();
                            for (int b = 0; b < 3; ++b) { elite_max_x[b] = 1e18; elite_fine_done[b] = false; basin_last_drop_t[b] = elapsed(); }
                            early_stop.store(false);
                            target_start_t = elapsed();
                            last_elite_drop_t = target_start_t;
                            portfolio_done_cnt = 0;
                            double util = 100.0 * best_n * prob.set_area / (prob.L * prob.W);
                            cerr << "[" << setprecision(2) << elapsed() << "s] New best: N=" << best_n
                                 << "/" << theoretical_max << " (" << util << "%) via T" << tid
                                 << ":SPARROW_SEP (from " << setprecision(1) << seed_x << "mm)\n";
                        }
                        continue;
                    } else if (sp_best_x < seed_x - 1.0 && sp_best_x > prob.L) {
                        // Progressive Ratchet: feed partially-melted collision-free layout back into near_pool!
                        std::lock_guard<std::mutex> lk(best_mtx);
                        if (near_target == target) {
                            bool dup = false;
                            for (const auto& nl : near_pool) if (fabs(nl.max_x - sp_best_x) < 0.4) dup = true;
                            if (!dup && (near_pool.size() < 4 || sp_best_x < near_pool.back().max_x)) {
                                if (!near_pool.empty() && sp_best_x < near_pool[0].max_x - 0.8)
                                    last_elite_drop_t = elapsed();
                                near_pool.push_back({sp_best_x, move(seed)});
                                sort(near_pool.begin(), near_pool.end(), [](const NearLayout& a, const NearLayout& b) {
                                    return a.max_x < b.max_x;
                                });
                                if (near_pool.size() > 4) near_pool.pop_back();
                            }
                        }
                    }
                }
            }

            Strategy st;
            bool jit = false;
            bool use_fine = false;
            bool is_det = false;
            if (det_k < P) {
                st = portfolio[det_k];
                det_k += num_threads;
                is_det = true;
            } else {
                iter += num_threads;
                jit = (iter % 2 == 0);
                bool has_elite = false;
                bool claim_fine = false;
                bool basin_stagnant = false;
                double cur_elite_x = 1e18;
                {
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (elite_target == target) {
                        int fine_b = -1;
                        double best_fx = 1e18;
                        vector<int> active_b;
                        int global_b = -1;
                        double global_x = 1e18;
                        for (int b = 0; b < 3; ++b) {
                            if (elite_max_x[b] < 1e17) {
                                active_b.push_back(b);
                                if (elite_max_x[b] < global_x) { global_x = elite_max_x[b]; global_b = b; }
                                if (!fine_units.empty() && elite_max_x[b] <= prob.L + 130.0 && !elite_fine_done[b] && elite_max_x[b] < best_fx) {
                                    best_fx = elite_max_x[b];
                                    fine_b = b;
                                }
                            }
                        }
                        if (fine_b != -1) {
                            st = elite_strat[fine_b];
                            cur_elite_x = elite_max_x[fine_b];
                            elite_fine_done[fine_b] = true;
                            claim_fine = true;
                            has_elite = true;
                        } else if (!active_b.empty() && (iter % 4 != 0)) {
                            int pick_b = (iter % 2 == 0) ? global_b : active_b[(iter / 2) % active_b.size()];
                            st = elite_strat[pick_b];
                            cur_elite_x = elite_max_x[pick_b];
                            basin_stagnant = (elapsed() - basin_last_drop_t[pick_b] >= 2.2);
                            has_elite = true;
                        }
                    }
                }
                if (claim_fine) {
                    use_fine = true;
                    jit = false;
                    st.ortho_only = true;
                    int est_pcs = 0;
                    for (const auto& pc : prob.pieces) est_pcs += pc.quantity;
                    st.y_stride = (!st.allow_cross && est_pcs * target <= 420 && cur_elite_x <= prob.L + 60.0) ? 1 : 2;
                    if (st.name.find("(fine)") == string::npos) st.name += "(fine)";
                } else if (has_elite) {
                    init_gene(st);
                    if (basin_stagnant && (trng() % 100 < 45)) {
                        // Anti-Stagnation Island Restart: strong perturbation to escape local minima!
                        int mode = trng() % 3;
                        if (mode == 0) {
                            sort(st.type_order.begin(), st.type_order.end(), [&](int a, int b) {
                                return prob.pieces[a].area * prob.pieces[a].quantity > prob.pieces[b].area * prob.pieces[b].quantity;
                            });
                        } else if (mode == 1) {
                            shuffle(st.type_order.begin(), st.type_order.begin() + min(T, 8), trng);
                        } else {
                            for (int sw = 0; sw < min(T, 5); ++sw) {
                                int p1 = trng() % T, p2 = trng() % T;
                                swap(st.type_order[p1], st.type_order[p2]);
                            }
                        }
                        const int archs[4] = {1, 3, 5, 6};
                        st.arch = archs[trng() % 4];
                        st.y_mode = trng() % 4;
                        st.col_slack = uniform_real_distribution<double>(10.0, 52.0)(trng);
                        if (!strict_ortho && (trng() % 4 == 0)) st.ortho_only = false;
                    } else {
                        int mut_kind = iter % 5;
                        if (mut_kind == 0 || mut_kind == 1) {
                            int swaps = 1 + (trng() % 2);
                            for (int sw = 0; sw < swaps && T > 1; ++sw) {
                                int p1 = trng() % (T - 1);
                                int p2 = (trng() % 3 == 0) ? (int)(trng() % T) : (p1 + 1);
                                swap(st.type_order[p1], st.type_order[p2]);
                            }
                        }
                        if (mut_kind == 1 || mut_kind == 2) {
                            int k = 1 + (trng() % 2);
                            for (int i = 0; i < k; ++i) {
                                int t = trng() % T;
                                st.type_orient[t] = (uint8_t)(trng() % 3);
                            }
                        }
                        if (mut_kind == 3) {
                            int t = trng() % T;
                            st.type_pair[t] = 1 - st.type_pair[t];
                            st.col_slack = uniform_real_distribution<double>(10.0, 48.0)(trng);
                        }
                        if (mut_kind == 4) {
                            st.y_mode = trng() % 4;
                            st.w_contact = uniform_real_distribution<double>(1.0, 4.5)(trng);
                            st.pair_bonus = uniform_real_distribution<double>(10.0, 40.0)(trng);
                            st.col_slack = uniform_real_distribution<double>(10.0, 45.0)(trng);
                            if (trng() % 3 == 0 && st.arch == 5) st.arch = 3;
                            if (!strict_ortho && (trng() % 5 == 0)) st.ortho_only = !st.ortho_only;
                        }
                    }
                    if (!fine_units.empty() && cur_elite_x <= prob.L + 110.0 && (iter % 9 == 0)) {
                        use_fine = true;
                        st.ortho_only = true;
                        st.y_stride = (theoretical_max <= 12) ? 1 : 2;
                    }
                } else {
                    st = portfolio[iter % min(P, 11)];
                    init_gene(st);
                    st.ortho_only = (iter % 10 != 1);
                    st.y_stride = (iter % 6 == 0) ? 1 : 2;
                    st.orient_mode = iter % 3;
                    st.col_slack = uniform_real_distribution<double>(12.0, 45.0)(trng);
                    st.w_env = (st.orient_mode == 1) ? uniform_real_distribution<double>(0.2, 0.9)(trng) : uniform_real_distribution<double>(0.6, 2.2)(trng);
                    st.w_xmax = (st.orient_mode == 1) ? uniform_real_distribution<double>(0.02, 0.2)(trng) : uniform_real_distribution<double>(0.1, 1.1)(trng);
                    st.w_xmin = uniform_real_distribution<double>(0.2, 1.0)(trng);
                    st.w_contact = uniform_real_distribution<double>(1.0, 4.5)(trng);
                    st.pair_bonus = uniform_real_distribution<double>(10.0, 40.0)(trng);
                    st.y_mode = iter % 4;
                    if (st.arch != 0) {
                        int swaps = 1 + (iter % 3);
                        for (int sw = 0; sw < swaps && T > 1; ++sw) {
                            int p1 = trng() % (T - 1);
                            swap(st.type_order[p1], st.type_order[p1 + 1]);
                        }
                    }
                }
            }
            const auto& active_units = use_fine ? fine_units : units;
            if (use_fine) {
                bool fine_ok = true;
                for (int t = 0; t < T; ++t) {
                    if (active_units[single_unit_of_type[t]].vars.empty()) { fine_ok = false; break; }
                }
                if (!fine_ok) use_fine = false;
            }
            const auto& run_units = use_fine ? fine_units : units;
            double active_step = use_fine ? step_fine : step;
            PackResult r = run_pack(prob, run_units, single_unit_of_type, selfpair_unit_of_type, strips_of_type,
                                    target, st, active_step, L_virt, true, trng, jit, deadline, &early_stop);
            total_runs++;
            if (debug_mode && !jit) {
                std::lock_guard<std::mutex> lk(best_mtx);
                cerr << "  [DBG T" << tid << "] " << st.name << " target=" << target
                     << " ok=" << r.success << " max_x=" << setprecision(1) << r.max_x
                     << " placed=" << r.placed.size() << "\n";
            }
            if (r.success) {
                std::lock_guard<std::mutex> lk(best_mtx);
                if (target > best_n) {
                    best_n = target;
                    best_placed = move(r.placed);
                    shared_best.store(target);
                    near_pool.clear();
                    for (int b = 0; b < 3; ++b) { elite_max_x[b] = 1e18; elite_fine_done[b] = false; basin_last_drop_t[b] = elapsed(); }
                    early_stop.store(false);
                    target_start_t = elapsed();
                    last_elite_drop_t = target_start_t;
                    portfolio_done_cnt = 0;
                    double util = 100.0 * best_n * prob.set_area / (prob.L * prob.W);
                    cerr << "[" << setprecision(2) << elapsed() << "s] New best: N=" << best_n
                         << "/" << theoretical_max << " (" << util << "%) via T" << tid << ":" << st.name
                         << (jit ? "(evo)" : "") << " max_x=" << setprecision(1) << r.max_x << "\n";
                }
            } else if (!r.placed.empty() && r.max_x < 1e17) {
                std::lock_guard<std::mutex> lk(best_mtx);
                if (target != shared_best.load() + 1) continue;
                if (is_det) portfolio_done_cnt++;
                if (elite_target != target) {
                    elite_target = target;
                    for (int b = 0; b < 3; ++b) { elite_max_x[b] = 1e18; elite_fine_done[b] = false; basin_last_drop_t[b] = elapsed(); }
                    target_start_t = elapsed();
                    last_elite_drop_t = target_start_t;
                }
                int b = arch_basin(st.arch);
                if (r.max_x < elite_max_x[b]) {
                    if (r.max_x < elite_max_x[b] - 0.5) {
                        last_elite_drop_t = elapsed();
                        basin_last_drop_t[b] = last_elite_drop_t;
                    }
                    if (!use_fine && r.max_x < elite_max_x[b] - 0.8) elite_fine_done[b] = false;
                    elite_max_x[b] = r.max_x;
                    elite_strat[b] = st;
                    if (debug_mode) {
                        cerr << "  [ELITE-B" << b << " T" << tid << "] target=" << target << " new elite max_x="
                             << setprecision(1) << r.max_x << " via " << st.name << "\n";
                    }
                }
                if (r.max_x <= prob.L + 300.0) {
                    if (near_target != target) { near_target = target; near_pool.clear(); }
                    if (near_pool.size() < 4 || r.max_x < near_pool.back().max_x) {
                        near_pool.push_back({r.max_x, move(r.placed)});
                        sort(near_pool.begin(), near_pool.end(), [](const NearLayout& a, const NearLayout& b) {
                            return a.max_x < b.max_x;
                        });
                        if (near_pool.size() > 4) near_pool.pop_back();
                    }
                }
                auto check_early_stop = [&]() {
                    double min_ex = min({elite_max_x[0], elite_max_x[1], elite_max_x[2]});
                    double now_t = elapsed();
                    double since_start = now_t - target_start_t;
                    double since_drop = now_t - last_elite_drop_t;
                    double sc_t = max(1.0, min(2.8, time_limit / 35.0));
                    if (elite_target == target && portfolio_done_cnt >= min(P, 14) && min_ex < 1e17 &&
                        ((since_start >= 3.2 * sc_t && since_drop >= 1.6 * sc_t && min_ex > prob.L + 240.0) ||
                         (since_start >= 5.5 * sc_t && since_drop >= 2.4 * sc_t && min_ex > prob.L + 100.0) ||
                         (since_start >= 10.0 * sc_t && since_drop >= 3.8 * sc_t && min_ex > prob.L + 45.0) ||
                         (since_start >= 22.0 * sc_t && since_drop >= 7.5 * sc_t))) {
                        early_stop.store(true);
                    }
                };
                check_early_stop();
            } else {
                std::lock_guard<std::mutex> lk(best_mtx);
                if (target != shared_best.load() + 1) continue;
                if (is_det) portfolio_done_cnt++;
                double min_ex = min({elite_max_x[0], elite_max_x[1], elite_max_x[2]});
                double now_t = elapsed();
                double since_start = now_t - target_start_t;
                double since_drop = now_t - last_elite_drop_t;
                double sc_t = max(1.0, min(2.8, time_limit / 35.0));
                if (elite_target == target && portfolio_done_cnt >= min(P, 14) && min_ex < 1e17 &&
                    ((since_start >= 3.2 * sc_t && since_drop >= 1.6 * sc_t && min_ex > prob.L + 240.0) ||
                     (since_start >= 5.5 * sc_t && since_drop >= 2.4 * sc_t && min_ex > prob.L + 100.0) ||
                     (since_start >= 10.0 * sc_t && since_drop >= 3.8 * sc_t && min_ex > prob.L + 45.0) ||
                     (since_start >= 22.0 * sc_t && since_drop >= 7.5 * sc_t))) {
                    early_stop.store(true);
                }
            }
        }
    };

    {
        vector<std::thread> pool;
        for (int tid = 0; tid < num_threads; ++tid) pool.emplace_back(worker, tid);
        for (auto& th : pool) th.join();
    }
    cerr << "[" << setprecision(2) << elapsed() << "s] Parallel search finished: " << total_runs.load()
         << " pack runs + " << sparrow_runs.load() << " Sparrow runs on " << num_threads << " threads.\n";
    cerr << "Sparrow stats: shrink_total=" << setprecision(1) << (g_sp_shrink_sum.load() / 10.0)
         << "mm min_gap_reached=" << (g_sp_min_gap.load() > 1e17 ? -1.0 : g_sp_min_gap.load())
         << "mm cont_rot=" << (g_no_cont_rot ? "off" : "on") << "\n";

    double util = 100.0 * best_n * prob.set_area / (prob.L * prob.W);
    double ceil_pct = (theoretical_max > 0) ? (100.0 * best_n / theoretical_max) : 0.0;
    double wa = prob.L * prob.W - best_n * prob.set_area;
    cerr << "DONE in " << setprecision(2) << elapsed() << "s: N=" << best_n << "/" << theoretical_max
         << " (" << ceil_pct << "% ceiling) util=" << util << "% WA=" << setprecision(1) << wa << "\n";

    write_output(out_path, prob, best_placed, best_n, demo_id_mode);
    return 0;
}
