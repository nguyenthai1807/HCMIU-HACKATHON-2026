#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

constexpr double PI = 3.14159265358979323846;
constexpr double GAP_REQ = 1.0;
constexpr double GAP_SAFE = 1.002; // safety margin > 1e-6 for solver
constexpr double EPS_CHECK = 1e-6;

struct Pt {
    double x = 0, y = 0;
    Pt operator+(const Pt& o) const { return {x + o.x, y + o.y}; }
    Pt operator-(const Pt& o) const { return {x - o.x, y - o.y}; }
    Pt operator*(double s) const { return {x * s, y * s}; }
};

inline double cross(const Pt& a, const Pt& b) { return a.x * b.y - a.y * b.x; }
inline double dot(const Pt& a, const Pt& b) { return a.x * b.x + a.y * b.y; }
inline double distSq(const Pt& a, const Pt& b) {
    double dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy;
}

struct AABB {
    double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
    void expand(const Pt& p) {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
    }
    bool overlapsGap(const AABB& o, double g) const {
        return !(maxX + g <= o.minX || o.maxX + g <= minX ||
                 maxY + g <= o.minY || o.maxY + g <= minY);
    }
    double width() const { return maxX - minX; }
    double height() const { return maxY - minY; }
};

struct PieceType {
    std::string id;
    int quantity = 1;
    bool isCircle = false;
    double radius = 0.0;
    std::vector<Pt> origVerts;
    double area = 0.0;
    Pt centroid{0, 0};
    std::vector<double> smartAngles; // candidate angles in radians
};

struct RotatedShape {
    std::vector<Pt> verts; // normalized so minX = 0, minY = 0
    AABB box;              // minX = 0, minY = 0, maxX = w, maxY = h
    double angle = 0.0;
    Pt centroidOffset{0, 0}; // centroid in normalized coords
};

struct PlacedPiece {
    int set_id;
    int type_idx;
    double dx, dy; // translation of normalized shape
    double angle;
    const RotatedShape* shape = nullptr;
    AABB box; // world AABB
    // Cached world vertices (only filled when needed or computed on fly)
    std::vector<Pt> worldVerts() const {
        std::vector<Pt> res(shape->verts.size());
        for (size_t i = 0; i < shape->verts.size(); ++i) {
            res[i] = {shape->verts[i].x + dx, shape->verts[i].y + dy};
        }
        return res;
    }
};

struct Problem {
    double L = 6000.0;
    double W = 1500.0;
    std::vector<PieceType> types;
    double setArea = 0.0;
    int totalPiecesPerSet = 0;
};

// --- Geometry helpers ---

inline double polygonAreaAndCentroid(const std::vector<Pt>& pts, Pt& centroid) {
    double a = 0.0, cx = 0.0, cy = 0.0;
    int n = (int)pts.size();
    for (int i = 0; i < n; ++i) {
        const Pt& p1 = pts[i];
        const Pt& p2 = pts[(i + 1) % n];
        double c = cross(p1, p2);
        a += c;
        cx += (p1.x + p2.x) * c;
        cy += (p1.y + p2.y) * c;
    }
    a *= 0.5;
    if (std::abs(a) > 1e-12) {
        centroid = {cx / (6.0 * a), cy / (6.0 * a)};
    } else {
        centroid = pts[0];
    }
    return std::abs(a);
}

inline RotatedShape makeRotatedShape(const PieceType& pt, double angle) {
    RotatedShape rs;
    rs.angle = angle;
    double c = std::cos(angle), s = std::sin(angle);
    if (pt.isCircle) {
        // Approximate circle with 32-gon circumscribed for placement
        int N = 32;
        double r_out = pt.radius / std::cos(PI / N);
        rs.verts.reserve(N);
        for (int i = 0; i < N; ++i) {
            double a = 2.0 * PI * i / N;
            Pt p{r_out * std::cos(a), r_out * std::sin(a)};
            rs.verts.push_back(p);
            rs.box.expand(p);
        }
    } else {
        rs.verts.reserve(pt.origVerts.size());
        for (const auto& p : pt.origVerts) {
            Pt d = p - pt.centroid;
            Pt r{d.x * c - d.y * s, d.x * s + d.y * c};
            rs.verts.push_back(r);
            rs.box.expand(r);
        }
    }
    double ox = rs.box.minX, oy = rs.box.minY;
    for (auto& v : rs.verts) {
        v.x -= ox;
        v.y -= oy;
    }
    rs.box.maxX -= ox;
    rs.box.maxY -= oy;
    rs.box.minX = 0.0;
    rs.box.minY = 0.0;
    rs.centroidOffset = {-ox, -oy};
    return rs;
}

inline std::vector<Pt> convexHull(std::vector<Pt> pts) {
    int n = (int)pts.size();
    if (n <= 3) return pts;
    std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    std::vector<Pt> h;
    for (int i = 0; i < n; ++i) {
        while (h.size() >= 2 && cross(h.back() - h[h.size() - 2], pts[i] - h[h.size() - 2]) <= 0)
            h.pop_back();
        h.push_back(pts[i]);
    }
    size_t lower = h.size() + 1;
    for (int i = n - 2; i >= 0; --i) {
        while (h.size() >= lower && cross(h.back() - h[h.size() - 2], pts[i] - h[h.size() - 2]) <= 0)
            h.pop_back();
        h.push_back(pts[i]);
    }
    h.pop_back();
    return h;
}

inline std::vector<double> computeSmartAngles(const PieceType& pt, int maxAngles = 12) {
    if (pt.isCircle) return {0.0};
    std::vector<double> cands = {0.0, PI / 2.0, PI, 3.0 * PI / 2.0};
    auto hull = convexHull(pt.origVerts);
    // Find minimum-area bounding rectangle edge angles + longest hull edges
    double bestArea = 1e18;
    double bestAngle = 0.0;
    std::vector<std::pair<double, double>> edgeLens;
    for (size_t i = 0; i < hull.size(); ++i) {
        Pt e = hull[(i + 1) % hull.size()] - hull[i];
        double len = std::hypot(e.x, e.y);
        if (len < 1e-6) continue;
        double ang = -std::atan2(e.y, e.x);
        edgeLens.push_back({len, ang});
        double c = std::cos(ang), s = std::sin(ang);
        double minX = 1e18, maxX = -1e18, minY = 1e18, maxY = -1e18;
        for (const auto& p : hull) {
            double rx = p.x * c - p.y * s;
            double ry = p.x * s + p.y * c;
            minX = std::min(minX, rx); maxX = std::max(maxX, rx);
            minY = std::min(minY, ry); maxY = std::max(maxY, ry);
        }
        double area = (maxX - minX) * (maxY - minY);
        if (area < bestArea) {
            bestArea = area;
            bestAngle = ang;
        }
    }
    auto normAngle = [](double a) {
        while (a < 0) a += 2.0 * PI;
        while (a >= 2.0 * PI) a -= 2.0 * PI;
        return a;
    };
    cands.push_back(normAngle(bestAngle));
    cands.push_back(normAngle(bestAngle + PI));
    cands.push_back(normAngle(bestAngle + PI * 0.5));
    cands.push_back(normAngle(bestAngle + PI * 1.5));

    std::sort(edgeLens.rbegin(), edgeLens.rend());
    for (size_t i = 0; i < std::min<size_t>(3, edgeLens.size()); ++i) {
        cands.push_back(normAngle(edgeLens[i].second));
        cands.push_back(normAngle(edgeLens[i].second + PI));
    }
    // Deduplicate angles within 2 degrees
    std::vector<double> uniq;
    for (double a : cands) {
        a = normAngle(a);
        bool dup = false;
        for (double u : uniq) {
            double d = std::abs(a - u);
            if (d > PI) d = 2.0 * PI - d;
            if (d < 0.035) { dup = true; break; }
        }
        if (!dup) uniq.push_back(a);
        if ((int)uniq.size() >= maxAngles) break;
    }
    return uniq;
}

// --- Exact Distance & Collision Primitives ---

inline double distSqPointSeg(const Pt& p, const Pt& a, const Pt& b) {
    Pt ab = b - a;
    double len2 = dot(ab, ab);
    if (len2 <= 1e-18) return distSq(p, a);
    double t = dot(p - a, ab) / len2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    Pt proj = a + ab * t;
    return distSq(p, proj);
}

inline bool segsIntersect(const Pt& a, const Pt& b, const Pt& c, const Pt& d) {
    auto sgn = [](double v) { return (v > 1e-12) - (v < -1e-12); };
    double c1 = cross(b - a, c - a), c2 = cross(b - a, d - a);
    double c3 = cross(d - c, a - c), c4 = cross(d - c, b - c);
    if (sgn(c1) * sgn(c2) < 0 && sgn(c3) * sgn(c4) < 0) return true;
    if (std::abs(c1) <= 1e-12 && std::min(a.x, b.x) - 1e-12 <= c.x && c.x <= std::max(a.x, b.x) + 1e-12 &&
        std::min(a.y, b.y) - 1e-12 <= c.y && c.y <= std::max(a.y, b.y) + 1e-12) return true;
    if (std::abs(c2) <= 1e-12 && std::min(a.x, b.x) - 1e-12 <= d.x && d.x <= std::max(a.x, b.x) + 1e-12 &&
        std::min(a.y, b.y) - 1e-12 <= d.y && d.y <= std::max(a.y, b.y) + 1e-12) return true;
    if (std::abs(c3) <= 1e-12 && std::min(c.x, d.x) - 1e-12 <= a.x && a.x <= std::max(c.x, d.x) + 1e-12 &&
        std::min(c.y, d.y) - 1e-12 <= a.y && a.y <= std::max(c.y, d.y) + 1e-12) return true;
    if (std::abs(c4) <= 1e-12 && std::min(c.x, d.x) - 1e-12 <= b.x && b.x <= std::max(c.x, d.x) + 1e-12 &&
        std::min(c.y, d.y) - 1e-12 <= b.y && b.y <= std::max(c.y, d.y) + 1e-12) return true;
    return false;
}

inline bool pointInPoly(const Pt& p, const std::vector<Pt>& poly, double ox = 0, double oy = 0) {
    bool inside = false;
    int n = (int)poly.size();
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = poly[i].x + ox, yi = poly[i].y + oy;
        double xj = poly[j].x + ox, yj = poly[j].y + oy;
        if (((yi > p.y) != (yj > p.y)) &&
            (p.x < (xj - xi) * (p.y - yi) / (yj - yi) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

// Returns true if shapes A (at oxA, oyA) and B (at oxB, oyB) are strictly separated by >= gap
inline bool polySeparatedByGap(const std::vector<Pt>& A, double oxA, double oyA,
                               const std::vector<Pt>& B, double oxB, double oyB,
                               double gap) {
    double g2 = gap * gap;
    int nA = (int)A.size(), nB = (int)B.size();
    // Check containment (one vertex inside the other)
    Pt a0{A[0].x + oxA, A[0].y + oyA};
    if (pointInPoly(a0, B, oxB, oyB)) return false;
    Pt b0{B[0].x + oxB, B[0].y + oyB};
    if (pointInPoly(b0, A, oxA, oyA)) return false;

    for (int i = 0; i < nA; ++i) {
        Pt a1{A[i].x + oxA, A[i].y + oyA};
        Pt a2{A[(i + 1) % nA].x + oxA, A[(i + 1) % nA].y + oyA};
        double minAx = std::min(a1.x, a2.x) - gap, maxAx = std::max(a1.x, a2.x) + gap;
        double minAy = std::min(a1.y, a2.y) - gap, maxAy = std::max(a1.y, a2.y) + gap;
        for (int j = 0; j < nB; ++j) {
            Pt b1{B[j].x + oxB, B[j].y + oyB};
            Pt b2{B[(j + 1) % nB].x + oxB, B[(j + 1) % nB].y + oyB};
            if (std::max(b1.x, b2.x) < minAx || std::min(b1.x, b2.x) > maxAx ||
                std::max(b1.y, b2.y) < minAy || std::min(b1.y, b2.y) > maxAy)
                continue;
            if (segsIntersect(a1, a2, b1, b2)) return false;
            if (distSqPointSeg(a1, b1, b2) < g2) return false;
            if (distSqPointSeg(a2, b1, b2) < g2) return false;
            if (distSqPointSeg(b1, a1, a2) < g2) return false;
            if (distSqPointSeg(b2, a1, a2) < g2) return false;
        }
    }
    return true;
}

inline bool canPlace(const RotatedShape& shape, double dx, double dy,
                     const std::vector<PlacedPiece>& placed,
                     double L, double W, double gap) {
    if (dx < -1e-9 || dy < -1e-9 ||
        dx + shape.box.maxX > L + 1e-9 || dy + shape.box.maxY > W + 1e-9)
        return false;
    AABB box{dx, dy, dx + shape.box.maxX, dy + shape.box.maxY};
    for (int k = (int)placed.size() - 1; k >= 0; --k) {
        const auto& p = placed[k];
        if (!box.overlapsGap(p.box, gap)) continue;
        if (!polySeparatedByGap(shape.verts, dx, dy, p.shape->verts, p.dx, p.dy, gap))
            return false;
    }
    return true;
}

// --- Minimal JSON Parser for ITHackathon format ---
inline Problem loadProblem(const std::string& path) {
    std::ifstream ifs(path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();

    Problem prob;
    auto findVal = [&](const std::string& key, size_t pos) -> size_t {
        size_t p = s.find("\"" + key + "\"", pos);
        if (p == std::string::npos) return std::string::npos;
        return s.find(':', p) + 1;
    };
    auto parseDouble = [&](size_t& pos) -> double {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
        size_t endp = pos;
        double v = std::stod(s.substr(pos), &endp);
        pos += endp;
        return v;
    };
    auto parseInt = [&](size_t& pos) -> int {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
        size_t endp = pos;
        int v = std::stoi(s.substr(pos), &endp);
        pos += endp;
        return v;
    };

    size_t pL = findVal("L", 0);
    if (pL != std::string::npos) prob.L = parseDouble(pL);
    size_t pW = findVal("W", 0);
    if (pW != std::string::npos) prob.W = parseDouble(pW);

    size_t pPieces = findVal("pieces", 0);
    size_t arrStart = s.find('[', pPieces);
    size_t pos = arrStart + 1;
    while (pos < s.size()) {
        size_t objStart = s.find('{', pos);
        if (objStart == std::string::npos) break;
        size_t objEnd = s.find('}', objStart);
        PieceType pt;
        size_t pid = findVal("id", objStart);
        size_t q1 = s.find('"', pid) + 1;
        size_t q2 = s.find('"', q1);
        pt.id = s.substr(q1, q2 - q1);

        size_t pq = findVal("quantity", objStart);
        pt.quantity = parseInt(pq);

        size_t pr = findVal("radius", objStart);
        if (pr != std::string::npos && pr < objEnd) {
            pt.isCircle = true;
            pt.radius = parseDouble(pr);
            pt.area = PI * pt.radius * pt.radius;
        } else {
            size_t pv = findVal("vertices", objStart);
            size_t vStart = s.find('[', pv) + 1;
            size_t cur = vStart;
            while (cur < objEnd) {
                size_t pOpen = s.find('[', cur);
                if (pOpen == std::string::npos || pOpen > objEnd) break;
                size_t pComma = s.find(',', pOpen);
                size_t pClose = s.find(']', pComma);
                double x = std::stod(s.substr(pOpen + 1, pComma - pOpen - 1));
                double y = std::stod(s.substr(pComma + 1, pClose - pComma - 1));
                pt.origVerts.push_back({x, y});
                cur = pClose + 1;
            }
            pt.area = polygonAreaAndCentroid(pt.origVerts, pt.centroid);
        }
        pt.smartAngles = computeSmartAngles(pt, 12);
        prob.setArea += pt.quantity * pt.area;
        prob.totalPiecesPerSet += pt.quantity;
        prob.types.push_back(std::move(pt));
        pos = objEnd + 1;
    }
    return prob;
}

// --- Exact Verifier ---
struct VerifyResult {
    bool valid = true;
    int numSets = 0;
    double wasteArea = 0.0;
    double utilization = 0.0;
    std::string error;
};

inline VerifyResult verifySolution(const Problem& prob, const std::vector<PlacedPiece>& placed) {
    VerifyResult res;
    if (placed.empty()) {
        res.numSets = 0;
        res.wasteArea = prob.L * prob.W;
        return res;
    }
    // Check set completeness
    std::vector<int> setIds;
    for (const auto& p : placed) setIds.push_back(p.set_id);
    std::sort(setIds.begin(), setIds.end());
    setIds.erase(std::unique(setIds.begin(), setIds.end()), setIds.end());
    int nSets = (int)setIds.size();

    for (int sid : setIds) {
        std::vector<int> cnt(prob.types.size(), 0);
        for (const auto& p : placed) {
            if (p.set_id == sid) cnt[p.type_idx]++;
        }
        for (size_t t = 0; t < prob.types.size(); ++t) {
            if (cnt[t] != prob.types[t].quantity) {
                res.valid = false;
                res.error = "Incomplete set " + std::to_string(sid);
                return res;
            }
        }
    }

    // Check bounds & pairwise distance >= 1.0 - 1e-6 using sweep-line on minX
    double gCheck = GAP_REQ - EPS_CHECK;
    std::vector<int> idx(placed.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return placed[a].box.minX < placed[b].box.minX;
    });

    for (size_t ii = 0; ii < idx.size(); ++ii) {
        int i = idx[ii];
        const auto& a = placed[i];
        for (const auto& v : a.shape->verts) {
            double x = v.x + a.dx, y = v.y + a.dy;
            if (x < -EPS_CHECK || x > prob.L + EPS_CHECK ||
                y < -EPS_CHECK || y > prob.W + EPS_CHECK) {
                res.valid = false;
                res.error = "Out of bounds";
                return res;
            }
        }
        for (size_t jj = ii + 1; jj < idx.size(); ++jj) {
            int j = idx[jj];
            const auto& b = placed[j];
            if (b.box.minX > a.box.maxX + gCheck) break;
            if (!a.box.overlapsGap(b.box, gCheck)) continue;
            if (!polySeparatedByGap(a.shape->verts, a.dx, a.dy,
                                    b.shape->verts, b.dx, b.dy, gCheck)) {
                res.valid = false;
                res.error = "Gap violation between piece " + std::to_string(i) + " and " + std::to_string(j);
                return res;
            }
        }
    }

    res.numSets = nSets;
    res.wasteArea = prob.L * prob.W - nSets * prob.setArea;
    res.utilization = (nSets * prob.setArea) / (prob.L * prob.W);
    return res;
}
