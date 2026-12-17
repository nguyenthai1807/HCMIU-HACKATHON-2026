#include "../benchmark/common.hpp"
#include <cstdint>
#include <deque>
#include <filesystem>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

static constexpr double V9_GAP = 1.0010;

struct EdgeInfo { Pt a, b; double minX, minY, maxX, maxY; };

struct FastShape {
    RotatedShape base;
    std::vector<EdgeInfo> edges;
    int pw = 0, ph = 0, nw = 0;
    int ones1mm = 0, onesCore = 0;
    bool isCleanAngle = false;
    std::vector<uint64_t> rows1mm;
    std::vector<uint64_t> rowsCore;
    std::vector<int> sample1mm, sampleCore;

    static constexpr double CELL = 1.0;
    static constexpr double DILATE = 0.505;

    static FastShape from(RotatedShape&& rs, bool clean) {
        FastShape fs;
        fs.base = std::move(rs);
        fs.isCleanAngle = clean;
        int n = (int)fs.base.verts.size();
        fs.edges.reserve(n);
        for (int i = 0; i < n; ++i) {
            const Pt& p1 = fs.base.verts[i];
            const Pt& p2 = fs.base.verts[(i + 1) % n];
            fs.edges.push_back({p1, p2,
                std::min(p1.x, p2.x), std::min(p1.y, p2.y),
                std::max(p1.x, p2.x), std::max(p1.y, p2.y)});
        }
        double sw = fs.base.box.maxX, sh = fs.base.box.maxY;
        double padOffset = CELL;
        fs.pw = (int)std::ceil((sw + 2.0 * CELL) / CELL);
        fs.ph = (int)std::ceil((sh + 2.0 * CELL) / CELL);
        fs.nw = (fs.pw + 63) / 64;
        fs.rows1mm.assign(fs.ph * fs.nw, 0ULL);
        fs.rowsCore.assign(fs.ph * fs.nw, 0ULL);

        double rBox = DILATE, d2 = DILATE * DILATE;
        auto set1mm = [&](int gx, int gy) {
            if (gx >= 0 && gx < fs.pw && gy >= 0 && gy < fs.ph) {
                uint64_t bit = 1ULL << (gx & 63);
                uint64_t& cell = fs.rows1mm[gy * fs.nw + (gx >> 6)];
                if (!(cell & bit)) { cell |= bit; fs.ones1mm++; }
            }
        };
        auto setCore = [&](int gx, int gy) {
            if (gx >= 0 && gx < fs.pw && gy >= 0 && gy < fs.ph) {
                uint64_t bit = 1ULL << (gx & 63);
                uint64_t& cell = fs.rowsCore[gy * fs.nw + (gx >> 6)];
                if (!(cell & bit)) { cell |= bit; fs.onesCore++; }
            }
        };

        // 1. Scanline fill interior of rows1mm and safe interior of rowsCore in O(ph * n)!
        double xsM[128], xsT[128], xsB[128];
        auto scanAt = [&](double yf, double* out) -> int {
            int cnt = 0;
            for (const auto& e : fs.edges) {
                if ((e.a.y <= yf && yf < e.b.y) || (e.b.y <= yf && yf < e.a.y)) {
                    out[cnt++] = e.a.x + (yf - e.a.y) * (e.b.x - e.a.x) / (e.b.y - e.a.y);
                }
            }
            std::sort(out, out + cnt);
            return cnt;
        };
        for (int gy = 0; gy < fs.ph; ++gy) {
            double cy0 = gy * CELL - padOffset, cy1 = cy0 + CELL, cyM = 0.5 * (cy0 + cy1);
            int cM = scanAt(cyM, xsM);
            for (int k = 0; k + 1 < cM; k += 2) {
                int gx0 = std::max(0, (int)std::ceil((xsM[k] + padOffset) / CELL - 0.5));
                int gx1 = std::min(fs.pw - 1, (int)std::floor((xsM[k + 1] + padOffset) / CELL - 0.5));
                for (int gx = gx0; gx <= gx1; ++gx) set1mm(gx, gy);
            }
            // Core cells: strictly inside polygon at both cy0 and cy1 (conservative inner core!)
            if (cy0 >= 0 && cy1 <= sh) {
                int cT = scanAt(cy0 + 1e-6, xsT);
                int cB = scanAt(cy1 - 1e-6, xsB);
                if (cT == cB && cT >= 2) {
                    for (int k = 0; k + 1 < cT; k += 2) {
                        double safeL = std::max(xsT[k], xsB[k]) + 1.0;
                        double safeR = std::min(xsT[k + 1], xsB[k + 1]) - 1.0;
                        int gx0 = std::max(0, (int)std::ceil((safeL + padOffset) / CELL));
                        int gx1 = std::min(fs.pw - 1, (int)std::floor((safeR + padOffset) / CELL - 1.0));
                        for (int gx = gx0; gx <= gx1; ++gx) setCore(gx, gy);
                    }
                }
            }
        }
        // Clear top/bottom 1 row of rowsCore if edge is horizontal/near-horizontal
        for (const auto& e : fs.edges) {
            double len = std::hypot(e.b.x - e.a.x, e.b.y - e.a.y);
            int steps = std::max(1, (int)std::ceil(len / 0.5));
            for (int s = 0; s <= steps; ++s) {
                double t = (double)s / steps;
                double px = e.a.x + t * (e.b.x - e.a.x);
                double py = e.a.y + t * (e.b.y - e.a.y);
                int cx = (int)std::floor((px + padOffset) / CELL);
                int cy = (int)std::floor((py + padOffset) / CELL);
                for (int dy = -1; dy <= 1; ++dy) {
                    int gy = cy + dy;
                    if (gy < 0 || gy >= fs.ph) continue;
                    double cy0 = gy * CELL - padOffset, cy1 = cy0 + CELL, cyM = 0.5 * (cy0 + cy1);
                    for (int dx = -1; dx <= 1; ++dx) {
                        int gx = cx + dx;
                        if (gx < 0 || gx >= fs.pw) continue;
                        // Unmark rowsCore within 1 cell of any edge!
                        uint64_t bit = 1ULL << (gx & 63);
                        uint64_t& coreCell = fs.rowsCore[gy * fs.nw + (gx >> 6)];
                        if (coreCell & bit) { coreCell &= ~bit; fs.onesCore--; }
                        // Exact DILATE check for rows1mm along boundary!
                        double cx0 = gx * CELL - padOffset, cx1 = cx0 + CELL, cxM = 0.5 * (cx0 + cx1);
                        if (!(fs.rows1mm[gy * fs.nw + (gx >> 6)] & bit)) {
                            if (distSqPointSeg({cxM, cyM}, e.a, e.b) <= (DILATE + 0.708) * (DILATE + 0.708)) {
                                if ((e.a.x >= cx0 - rBox && e.a.x <= cx1 + rBox && e.a.y >= cy0 - rBox && e.a.y <= cy1 + rBox) ||
                                    (e.b.x >= cx0 - rBox && e.b.x <= cx1 + rBox && e.b.y >= cy0 - rBox && e.b.y <= cy1 + rBox) ||
                                    distSqPointSeg({cx0, cy0}, e.a, e.b) <= d2 ||
                                    distSqPointSeg({cx1, cy0}, e.a, e.b) <= d2 ||
                                    distSqPointSeg({cx1, cy1}, e.a, e.b) <= d2 ||
                                    distSqPointSeg({cx0, cy1}, e.a, e.b) <= d2 ||
                                    segsIntersect(e.a, e.b, {cx0, cyM}, {cx1, cyM}) ||
                                    segsIntersect(e.a, e.b, {cxM, cy0}, {cxM, cy1})) {
                                    set1mm(gx, gy);
                                }
                            }
                        }
                    }
                }
            }
        }
        auto buildSample = [&](const std::vector<uint64_t>& rows, std::vector<int>& sample) {
            std::vector<bool> used(fs.ph, false);
            auto hasOnes = [&](int r) {
                for (int w = 0; w < fs.nw; ++w) if (rows[r * fs.nw + w]) return true;
                return false;
            };
            auto addR = [&](int r) {
                if (r >= 0 && r < fs.ph && !used[r] && hasOnes(r)) { used[r] = true; sample.push_back(r); }
            };
            for (int step = std::max(1, fs.ph / 2); step >= 1; step /= 2)
                for (int r = step / 2; r < fs.ph; r += step) addR(r);
            for (int r = 0; r < fs.ph; ++r) addR(r);
        };
        buildSample(fs.rows1mm, fs.sample1mm);
        buildSample(fs.rowsCore, fs.sampleCore);
        return fs;
    }
};

inline double polySignedArea(const std::vector<Pt>& pts) {
    double a = 0.0;
    int n = (int)pts.size();
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        a += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
    }
    return std::abs(a) * 0.5;
}

inline std::vector<std::pair<double, bool>> computeAnglesV11(const PieceType& pt) {
    if (pt.isCircle) return {{0.0, true}};
    auto normAngle = [](double a) { while (a < 0) a += 2.0 * PI; while (a >= 2.0 * PI) a -= 2.0 * PI; return a; };
    std::vector<std::pair<double, bool>> cands;
    auto hull = convexHull(pt.origVerts);
    double bestArea = 1e18, bestAngle = 0.0;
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
            double rx = p.x * c - p.y * s, ry = p.x * s + p.y * c;
            minX = std::min(minX, rx); maxX = std::max(maxX, rx);
            minY = std::min(minY, ry); maxY = std::max(maxY, ry);
        }
        if ((maxX - minX) * (maxY - minY) < bestArea) { bestArea = (maxX - minX) * (maxY - minY); bestAngle = ang; }
    }
    auto pushPair = [&](double a, bool cl) { cands.push_back({normAngle(a), cl}); cands.push_back({normAngle(a + PI), cl}); };
    pushPair(bestAngle, true); pushPair(bestAngle + PI * 0.5, true);
    pushPair(0.0, true); pushPair(PI * 0.5, true);
    std::sort(edgeLens.rbegin(), edgeLens.rend());
    for (size_t i = 0; i < std::min<size_t>(2, edgeLens.size()); ++i) {
        pushPair(edgeLens[i].second, true); pushPair(edgeLens[i].second + PI * 0.5, true);
    }
    for (size_t i = 2; i < std::min<size_t>(5, edgeLens.size()); ++i) {
        pushPair(edgeLens[i].second, false); pushPair(edgeLens[i].second + PI * 0.5, false);
    }
    for (double deg : {2.5, -2.5, 5.0, -5.0, 8.0, -8.0, 12.0, -12.0, 15.0, -15.0, 45.0, -45.0}) {
        pushPair(bestAngle + deg * PI / 180.0, false);
    }
    for (int d = 10; d < 360; d += 10) cands.push_back({d * PI / 180.0, false});

    std::vector<std::pair<double, bool>> uniq;
    for (auto [a, cl] : cands) {
        a = normAngle(a);
        bool dup = false;
        for (auto [u, ucl] : uniq) {
            double d = std::abs(a - u);
            if (d > PI) d = 2.0 * PI - d;
            if (d < 0.028) { dup = true; break; }
        }
        if (!dup) uniq.push_back({a, cl});
        if (uniq.size() >= 48) break;
    }
    return uniq;
}

struct FastCache {
    std::vector<std::vector<FastShape>> shapes;
    std::deque<FastShape> extraShapes;
    void build(const Problem& prob) {
        shapes.resize(prob.types.size());
        for (size_t t = 0; t < prob.types.size(); ++t)
            for (auto [a, cl] : computeAnglesV11(prob.types[t]))
                shapes[t].push_back(FastShape::from(makeRotatedShape(prob.types[t], a), cl));
    }
    const FastShape* addExtra(RotatedShape&& rs, bool clean) {
        extraShapes.push_back(FastShape::from(std::move(rs), clean));
        return &extraShapes.back();
    }
};

inline bool fastPolySeparated(const FastShape& A, double oxA, double oyA, const AABB& boxA,
                              const FastShape& B, double oxB, double oyB, const AABB& boxB, double gap) {
    Pt a0{A.base.verts[0].x + oxA, A.base.verts[0].y + oyA};
    if (a0.x >= boxB.minX && a0.x <= boxB.maxX && a0.y >= boxB.minY && a0.y <= boxB.maxY)
        if (pointInPoly(a0, B.base.verts, oxB, oyB)) return false;
    Pt b0{B.base.verts[0].x + oxB, B.base.verts[0].y + oyB};
    if (b0.x >= boxA.minX && b0.x <= boxA.maxX && b0.y >= boxA.minY && b0.y <= boxA.maxY)
        if (pointInPoly(b0, A.base.verts, oxA, oyA)) return false;
    double bMinX = boxB.minX - gap, bMaxX = boxB.maxX + gap, bMinY = boxB.minY - gap, bMaxY = boxB.maxY + gap;
    double aMinX = boxA.minX - gap, aMaxX = boxA.maxX + gap, aMinY = boxA.minY - gap, aMaxY = boxA.maxY + gap;
    thread_local std::vector<int> idxA, idxB;
    idxA.clear(); idxB.clear();
    for (int i = 0; i < (int)A.edges.size(); ++i) {
        const auto& e = A.edges[i];
        if (e.maxX + oxA < bMinX || e.minX + oxA > bMaxX || e.maxY + oyA < bMinY || e.minY + oyA > bMaxY) continue;
        idxA.push_back(i);
    }
    if (idxA.empty()) return true;
    for (int j = 0; j < (int)B.edges.size(); ++j) {
        const auto& e = B.edges[j];
        if (e.maxX + oxB < aMinX || e.minX + oxB > aMaxX || e.maxY + oyB < aMinY || e.minY + oyB > aMaxY) continue;
        idxB.push_back(j);
    }
    if (idxB.empty()) return true;
    double g2 = gap * gap;
    for (int i : idxA) {
        const auto& ea = A.edges[i];
        Pt a1{ea.a.x + oxA, ea.a.y + oyA}, a2{ea.b.x + oxA, ea.b.y + oyA};
        double eminX = ea.minX + oxA - gap, emaxX = ea.maxX + oxA + gap;
        double eminY = ea.minY + oyA - gap, emaxY = ea.maxY + oyA + gap;
        for (int j : idxB) {
            const auto& eb = B.edges[j];
            if (eb.maxX + oxB < eminX || eb.minX + oxB > emaxX || eb.maxY + oyB < eminY || eb.minY + oyB > emaxY) continue;
            Pt b1{eb.a.x + oxB, eb.a.y + oyB}, b2{eb.b.x + oxB, eb.b.y + oyB};
            if (segsIntersect(a1, a2, b1, b2)) return false;
            if (distSqPointSeg(a1, b1, b2) < g2 || distSqPointSeg(a2, b1, b2) < g2 ||
                distSqPointSeg(b1, a1, a2) < g2 || distSqPointSeg(b2, a1, a2) < g2) return false;
        }
    }
    return true;
}

inline double pairBitOverlapPx(const FastShape& A, int gxA, int gyA,
                               const FastShape& B, int gxB, int gyB) {
    int y0 = std::max(gyA, gyB);
    int y1 = std::min(gyA + A.ph, gyB + B.ph);
    if (y0 >= y1) return 0.0;
    int x0 = std::max(gxA, gxB);
    int x1 = std::min(gxA + A.pw, gxB + B.pw);
    if (x0 >= x1) return 0.0;

    int dxShift = gxB - gxA; // shift B's words into A's local bit frame
    int wOff = (dxShift >= 0) ? (dxShift >> 6) : -((-dxShift + 63) >> 6);
    int bitShift = dxShift - (wOff << 6); // in [0, 63]
    int ov = 0;

    for (int y = y0; y < y1; ++y) {
        const uint64_t* rA = &A.rows1mm[(y - gyA) * A.nw];
        const uint64_t* rB = &B.rows1mm[(y - gyB) * B.nw];
        if (bitShift == 0) {
            int startWA = std::max(0, wOff);
            int endWA = std::min(A.nw, wOff + B.nw);
            for (int wa = startWA; wa < endWA; ++wa)
                ov += __builtin_popcountll(rA[wa] & rB[wa - wOff]);
        } else {
            int inv = 64 - bitShift;
            int startWA = std::max(0, wOff);
            int endWA = std::min(A.nw, wOff + B.nw + 1);
            for (int wa = startWA; wa < endWA; ++wa) {
                int wb = wa - wOff;
                uint64_t bWord = 0;
                if (wb >= 0 && wb < B.nw) bWord |= (rB[wb] << bitShift);
                if (wb - 1 >= 0 && wb - 1 < B.nw) bWord |= (rB[wb - 1] >> inv);
                ov += __builtin_popcountll(rA[wa] & bWord);
            }
        }
    }
    return (double)ov;
}

struct FastPlaced { int set_id, type_idx; double dx, dy; const FastShape* shape; AABB box; };

struct XBuckets {
    static constexpr double BUCKET_W = 80.0;
    static constexpr int NUM_B = 104;
    std::vector<int> buckets[NUM_B];
    void clear() { for (int i = 0; i < NUM_B; ++i) buckets[i].clear(); }
    void rebuild(const std::vector<FastPlaced>& placed) {
        clear();
        for (int i = 0; i < (int)placed.size(); ++i) add(i, placed[i].box);
    }
    void add(int idx, const AABB& box) {
        int b0 = std::max(0, (int)std::floor(box.minX / BUCKET_W));
        int b1 = std::min(NUM_B - 1, (int)std::floor(box.maxX / BUCKET_W));
        for (int b = b0; b <= b1; ++b) buckets[b].push_back(idx);
    }
    void remove(int idx, const AABB& box) {
        int b0 = std::max(0, (int)std::floor(box.minX / BUCKET_W));
        int b1 = std::min(NUM_B - 1, (int)std::floor(box.maxX / BUCKET_W));
        for (int b = b0; b <= b1; ++b) {
            auto& vec = buckets[b];
            for (size_t k = 0; k < vec.size(); ++k) {
                if (vec[k] == idx) { vec[k] = vec.back(); vec.pop_back(); break; }
            }
        }
    }
    bool valid(const FastShape& shape, double dx, double dy, const std::vector<FastPlaced>& placed,
               double L, double W, double gap, std::vector<int>& seenStamp, int& stamp,
               int ignoreIdx = -1) const {
        double sw = shape.base.box.maxX, sh = shape.base.box.maxY;
        if (dx < -1e-9 || dy < -1e-9 || dx + sw > L + 1e-9 || dy + sh > W + 1e-9) return false;
        AABB box{dx, dy, dx + sw, dy + sh};
        int b0 = std::max(0, (int)std::floor((dx - gap) / BUCKET_W));
        int b1 = std::min(NUM_B - 1, (int)std::floor((dx + sw + gap) / BUCKET_W));
        ++stamp;
        for (int b = b0; b <= b1; ++b) {
            for (int idx : buckets[b]) {
                if (idx == ignoreIdx || seenStamp[idx] == stamp) continue;
                seenStamp[idx] = stamp;
                const auto& p = placed[idx];
                if (!box.overlapsGap(p.box, gap)) continue;
                if (!fastPolySeparated(shape, dx, dy, box, *p.shape, p.dx, p.dy, p.box, gap)) return false;
            }
        }
        return true;
    }
    void collectTangentY(const AABB& queryBox, double shH, double W, double gap,
                         const std::vector<FastPlaced>& placed, std::vector<int>& seenStamp,
                         int& stamp, std::vector<double>& outY) const {
        outY.clear();
        int b0 = std::max(0, (int)std::floor((queryBox.minX - 2.0) / BUCKET_W));
        int b1 = std::min(NUM_B - 1, (int)std::floor((queryBox.maxX + 2.0) / BUCKET_W));
        ++stamp;
        for (int b = b0; b <= b1; ++b) {
            for (int idx : buckets[b]) {
                if (seenStamp[idx] == stamp) continue;
                seenStamp[idx] = stamp;
                const auto& p = placed[idx];
                if (p.box.maxX < queryBox.minX - gap - 1.5 || p.box.minX > queryBox.maxX + gap + 1.5) continue;
                double yUp = p.box.maxY + gap;
                if (yUp >= queryBox.minY - 1.5 && yUp <= queryBox.maxY + 1.5 && yUp <= W - shH) outY.push_back(yUp);
                double yDn = p.box.minY - shH - gap;
                if (yDn >= queryBox.minY - 1.5 && yDn <= queryBox.maxY + 1.5 && yDn >= 0.0) outY.push_back(yDn);
            }
        }
    }
};

struct BitCanvas1mm {
    static constexpr double CELL = FastShape::CELL;
    int GW, GH, NW;
    std::vector<uint64_t> grid;
    std::vector<int> colZeros, prefixZeros;
    bool prefixDirty = true;
    BitCanvas1mm(int gw = 6080) : GW(gw), GH(1504), NW((gw + 63) / 64), grid(GH * NW, 0ULL), colZeros(GW, GH), prefixZeros(GW + 1, 0) { rebuildPrefix(); }
    void clear() { std::fill(grid.begin(), grid.end(), 0ULL); std::fill(colZeros.begin(), colZeros.end(), GH); prefixDirty = true; }
    void rebuildPrefix() {
        prefixZeros[0] = 0;
        for (int i = 0; i < GW; ++i) prefixZeros[i + 1] = prefixZeros[i] + colZeros[i];
        prefixDirty = false;
    }
    inline int rangeFreeCells(int gx0, int gx1) {
        if (prefixDirty) rebuildPrefix();
        return prefixZeros[std::min(GW, gx1)] - prefixZeros[std::max(0, gx0)];
    }
    inline bool collidesMask(const std::vector<uint64_t>& rows, const std::vector<int>& sampleRows,
                             int nw, int gx, int gy) const {
        if (sampleRows.empty()) return false;
        int ws = gx >> 6, bs = gx & 63;
        if (bs == 0) {
            for (int r : sampleRows) {
                const uint64_t* sRow = &rows[r * nw]; const uint64_t* cRow = &grid[(gy + r) * NW + ws];
                for (int w = 0; w < nw; ++w) if (sRow[w] & cRow[w]) return true;
            }
        } else {
            int inv = 64 - bs;
            for (int r : sampleRows) {
                const uint64_t* sRow = &rows[r * nw]; const uint64_t* cRow = &grid[(gy + r) * NW + ws];
                uint64_t prev = 0;
                for (int w = 0; w < nw; ++w) {
                    uint64_t val = sRow[w];
                    if (((val << bs) | prev) & cRow[w]) return true;
                    prev = val >> inv;
                }
                if (prev && (prev & cRow[nw])) return true;
            }
        }
        return false;
    }
    inline int overlapCountMask(const FastShape& sh, int gx, int gy, int cutoff) const {
        int cnt = 0, ws = gx >> 6, bs = gx & 63, nw = sh.nw;
        if (bs == 0) {
            for (int r : sh.sample1mm) {
                const uint64_t* sRow = &sh.rows1mm[r * nw]; const uint64_t* cRow = &grid[(gy + r) * NW + ws];
                for (int w = 0; w < nw; ++w) cnt += __builtin_popcountll(sRow[w] & cRow[w]);
                if (cnt >= cutoff) return cnt;
            }
        } else {
            int inv = 64 - bs;
            for (int r : sh.sample1mm) {
                const uint64_t* sRow = &sh.rows1mm[r * nw]; const uint64_t* cRow = &grid[(gy + r) * NW + ws];
                uint64_t prev = 0;
                for (int w = 0; w < nw; ++w) {
                    uint64_t val = sRow[w];
                    cnt += __builtin_popcountll(((val << bs) | prev) & cRow[w]);
                    prev = val >> inv;
                }
                if (prev) cnt += __builtin_popcountll(prev & cRow[nw]);
                if (cnt >= cutoff) return cnt;
            }
        }
        return cnt;
    }
    void stampBits(const std::vector<uint64_t>& rows, int ph, int nw, int gx, int gy) {
        int ws = gx >> 6, bs = gx & 63;
        auto markWord = [&](int r, int w_off, uint64_t mask) {
            uint64_t* c = &grid[(gy + r) * NW + ws + w_off];
            uint64_t newly = mask & ~(*c);
            if (newly) {
                *c |= newly;
                int baseX = (ws + w_off) << 6;
                while (newly) {
                    int b = __builtin_ctzll(newly);
                    if (baseX + b < GW) colZeros[baseX + b]--;
                    newly &= newly - 1;
                }
            }
        };
        if (bs == 0) {
            for (int r = 0; r < ph; ++r)
                for (int w = 0; w < nw; ++w) markWord(r, w, rows[r * nw + w]);
        } else {
            int inv = 64 - bs;
            for (int r = 0; r < ph; ++r) {
                uint64_t prev = 0;
                for (int w = 0; w < nw; ++w) {
                    uint64_t val = rows[r * nw + w];
                    markWord(r, w, (val << bs) | prev);
                    prev = val >> inv;
                }
                if (prev) markWord(r, nw, prev);
            }
        }
        prefixDirty = true;
    }
    void stamp1mm(const FastShape& sh, int gx, int gy) { stampBits(sh.rows1mm, sh.ph, sh.nw, gx, gy); }
    void stampPlaced1mm(const FastPlaced& p) {
        int gx = std::max(0, (int)std::floor(p.dx)), gy = std::max(0, (int)std::floor(p.dy));
        stamp1mm(*p.shape, gx, gy);
        if (p.dx - gx > 0.15) stamp1mm(*p.shape, gx + 1, gy);
        if (p.dy - gy > 0.15) stamp1mm(*p.shape, gx, gy + 1);
    }
    void stampCoreScanline(const FastShape& sh, double dx, double dy) {
        const auto& verts = sh.base.verts;
        int n = (int)verts.size();
        int minY = std::max(0, (int)std::floor(dy + 0.5));
        int maxY = std::min(GH - 1, (int)std::floor(dy + sh.base.box.maxY - 0.5));
        for (int cy = minY; cy <= maxY; ++cy) {
            double yf = cy + 0.5 - dy;
            double xs[128]; int cnt = 0;
            for (int i = 0; i < n; ++i) {
                double x1 = verts[i].x, y1 = verts[i].y, x2 = verts[(i + 1) % n].x, y2 = verts[(i + 1) % n].y;
                if ((y1 <= yf && yf < y2) || (y2 <= yf && yf < y1)) xs[cnt++] = x1 + (yf - y1) * (x2 - x1) / (y2 - y1);
            }
            std::sort(xs, xs + cnt);
            for (int k = 0; k + 1 < cnt; k += 2) {
                int x0 = std::max(0, (int)std::ceil(dx + xs[k] - 0.5));
                int x1 = std::min(GW - 1, (int)std::floor(dx + xs[k + 1] - 0.5));
                for (int cx = x0; cx <= x1; ++cx) {
                    uint64_t bit = 1ULL << (cx & 63);
                    uint64_t& cell = grid[cy * NW + (cx >> 6)];
                    if (!(cell & bit)) { cell |= bit; colZeros[cx]--; }
                }
            }
        }
        prefixDirty = true;
    }
};

// =========================================================================
// PRE-PAIRED INTERLOCKING META-PIECES (PAIR + MBR ROTATIONS)
// =========================================================================
struct SubPieceSpec {
    int typeIdx;
    int setDelta; // 0 for same-set, 0 or 1 for double-set pair
    const FastShape* shape;
    double relX, relY;
};

struct MetaVariant {
    std::vector<SubPieceSpec> subs;
    double w = 0.0, h = 0.0;
    bool isClean = false;
    int pw = 0, ph = 0, nw = 0;
    int ones1mm = 0, onesCore = 0;
    std::vector<uint64_t> rows1mm, rowsCore;
    std::vector<int> sample1mm, sampleCore;
};

struct MetaItem {
    bool isPair = false;
    double totalArea = 0.0;
    std::vector<MetaVariant> vars;
};

inline MetaVariant buildMetaVariantFromSubs(std::vector<SubPieceSpec> subs, bool clean) {
    MetaVariant mv;
    double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
    for (const auto& sp : subs) {
        minX = std::min(minX, sp.relX); minY = std::min(minY, sp.relY);
        maxX = std::max(maxX, sp.relX + sp.shape->base.box.maxX);
        maxY = std::max(maxY, sp.relY + sp.shape->base.box.maxY);
    }
    for (auto& sp : subs) { sp.relX -= minX; sp.relY -= minY; }
    mv.w = maxX - minX; mv.h = maxY - minY;
    mv.isClean = clean;
    mv.subs = std::move(subs);

    mv.pw = (int)std::ceil(mv.w + 3.0);
    mv.ph = (int)std::ceil(mv.h + 3.0);
    mv.nw = (mv.pw + 63) / 64;
    mv.rows1mm.assign(mv.ph * mv.nw, 0ULL);
    mv.rowsCore.assign(mv.ph * mv.nw, 0ULL);

    auto orShapeAt = [&](const std::vector<uint64_t>& src, int spw, int sph, int snw,
                         int gx, int gy, std::vector<uint64_t>& dst) {
        gx = std::max(0, std::min(mv.pw - spw, gx));
        gy = std::max(0, std::min(mv.ph - sph, gy));
        int ws = gx >> 6, bs = gx & 63, inv = 64 - bs;
        for (int r = 0; r < sph && gy + r < mv.ph; ++r) {
            const uint64_t* sr = &src[r * snw];
            uint64_t* dr = &dst[(gy + r) * mv.nw + ws];
            if (bs == 0) {
                for (int w = 0; w < snw && ws + w < mv.nw; ++w) dr[w] |= sr[w];
            } else {
                uint64_t prev = 0;
                for (int w = 0; w < snw && ws + w < mv.nw; ++w) {
                    dr[w] |= (sr[w] << bs) | prev;
                    prev = sr[w] >> inv;
                }
                if (prev && ws + snw < mv.nw) dr[snw] |= prev;
            }
        }
    };

    for (const auto& sp : mv.subs) {
        int gx0 = std::max(0, (int)std::floor(sp.relX));
        int gy0 = std::max(0, (int)std::floor(sp.relY));
        orShapeAt(sp.shape->rows1mm, sp.shape->pw, sp.shape->ph, sp.shape->nw, gx0, gy0, mv.rows1mm);
        if (sp.relX - gx0 > 0.05) orShapeAt(sp.shape->rows1mm, sp.shape->pw, sp.shape->ph, sp.shape->nw, gx0 + 1, gy0, mv.rows1mm);
        if (sp.relY - gy0 > 0.05) orShapeAt(sp.shape->rows1mm, sp.shape->pw, sp.shape->ph, sp.shape->nw, gx0, gy0 + 1, mv.rows1mm);
        if (sp.relX - gx0 > 0.05 && sp.relY - gy0 > 0.05) orShapeAt(sp.shape->rows1mm, sp.shape->pw, sp.shape->ph, sp.shape->nw, gx0 + 1, gy0 + 1, mv.rows1mm);
        orShapeAt(sp.shape->rowsCore, sp.shape->pw, sp.shape->ph, sp.shape->nw, (int)std::floor(sp.relX + 0.5), (int)std::floor(sp.relY + 0.5), mv.rowsCore);
    }
    mv.ones1mm = 0; for (uint64_t v : mv.rows1mm) mv.ones1mm += __builtin_popcountll(v);
    mv.onesCore = 0; for (uint64_t v : mv.rowsCore) mv.onesCore += __builtin_popcountll(v);

    auto buildSample = [&](const std::vector<uint64_t>& rows, std::vector<int>& sample) {
        std::vector<bool> used(mv.ph, false);
        auto hasOnes = [&](int r) {
            for (int w = 0; w < mv.nw; ++w) if (rows[r * mv.nw + w]) return true;
            return false;
        };
        auto addR = [&](int r) {
            if (r >= 0 && r < mv.ph && !used[r] && hasOnes(r)) { used[r] = true; sample.push_back(r); }
        };
        for (int step = std::max(1, mv.ph / 2); step >= 1; step /= 2)
            for (int r = step / 2; r < mv.ph; r += step) addR(r);
        for (int r = 0; r < mv.ph; ++r) addR(r);
    };
    buildSample(mv.rows1mm, mv.sample1mm);
    buildSample(mv.rowsCore, mv.sampleCore);
    return mv;
}

inline MetaItem makeSingleMeta(const Problem& prob, const FastCache& cache, int typeIdx, int maxAngles = 24) {
    MetaItem mi;
    mi.isPair = false;
    mi.totalArea = prob.types[typeIdx].area;
    int lim = std::min<int>(maxAngles, (int)cache.shapes[typeIdx].size());
    for (int a = 0; a < lim; ++a) {
        const auto& sh = cache.shapes[typeIdx][a];
        mi.vars.push_back(buildMetaVariantFromSubs({{typeIdx, 0, &sh, 0.0, 0.0}}, sh.isCleanAngle));
    }
    return mi;
}

struct RawPairCandidate {
    double score; // pair fill density
    int tA, tB, setDeltaB;
    double angA, angB;
    double offBx, offBy;
    double mbrAngle;
};

inline RawPairCandidate findTightestPair(const Problem& prob, const FastCache& cache, int tA, int tB,
                                         int setDeltaB, double W) {
    RawPairCandidate best{-1.0, tA, tB, setDeltaB, 0, 0, 0, 0, 0};
    int nAngA = std::min<int>(6, (int)cache.shapes[tA].size());
    int nAngB = std::min<int>((tA == tB ? 10 : 8), (int)cache.shapes[tB].size());
    double sumArea = prob.types[tA].area + prob.types[tB].area;
    static const double DIRS[8][2] = {
        {1,0},{-1,0},{0,1},{0,-1},{0.7071,0.7071},{-0.7071,0.7071},{-0.7071,-0.7071},{0.7071,-0.7071}
    };

    for (int a = 0; a < nAngA; ++a) {
        const auto& shA = cache.shapes[tA][a];
        AABB bA = shA.base.box;
        double cAx = 0.5 * bA.maxX, cAy = 0.5 * bA.maxY;
        for (int b = 0; b < nAngB; ++b) {
            const auto& shB = cache.shapes[tB][b];
            if (tA == tB && b >= 6) {
                double dAng = std::abs(shA.base.angle - shB.base.angle);
                while (dAng > 2.0 * PI) dAng -= 2.0 * PI;
                if (dAng > PI) dAng = 2.0 * PI - dAng;
                if (dAng > 0.22 && std::abs(dAng - PI) > 0.22 && std::abs(dAng - PI * 0.5) > 0.22) continue;
            }
            AABB bB = shB.base.box;
            double cBx = 0.5 * bB.maxX, cBy = 0.5 * bB.maxY;
            double maxR = std::hypot(bA.maxX + bB.maxX, bA.maxY + bB.maxY) + 4.0;

            for (int d = 0; d < 8; ++d) {
                double ux = DIRS[d][0], uy = DIRS[d][1];
                double lo = 0.0, hi = maxR;
                auto testAt = [&](double r, double txOff, double tyOff, double& bx, double& by) {
                    bx = cAx + r * ux + txOff - cBx;
                    by = cAy + r * uy + tyOff - cBy;
                    AABB nb{bx, by, bx + bB.maxX, by + bB.maxY};
                    if (!bA.overlapsGap(nb, V9_GAP)) return true;
                    return fastPolySeparated(shA, 0.0, 0.0, bA, shB, bx, by, nb, V9_GAP);
                };
                double bx = 0, by = 0;
                for (int it = 0; it < 10; ++it) {
                    double mid = 0.5 * (lo + hi);
                    if (testAt(mid, 0, 0, bx, by)) hi = mid; else lo = mid;
                }
                testAt(hi, 0, 0, bx, by);
                double bestBx = bx, bestBy = by;
                auto evalLocal = [&](double cx, double cy) {
                    double mnX = std::min(0.0, cx), mxX = std::max(bA.maxX, cx + bB.maxX);
                    double mnY = std::min(0.0, cy), mxY = std::max(bA.maxY, cy + bB.maxY);
                    return (mxX - mnX) * (mxY - mnY);
                };
                double bestPerim = evalLocal(bx, by);
                double spanMax = std::max({bA.maxX, bA.maxY, bB.maxX, bB.maxY});
                double tgCands[6] = {-28.0, -12.0, 12.0, 28.0, -0.26 * spanMax, 0.26 * spanMax};
                int nTg = (spanMax > 130.0) ? 6 : 4;
                for (int ti = 0; ti < nTg; ++ti) {
                    double tg = tgCands[ti];
                    double px = -uy * tg, py = ux * tg;
                    double tLo = 0.0, tHi = hi + 3.0;
                    double cbx = bx, cby = by;
                    if (!testAt(tHi, px, py, cbx, cby)) continue;
                    for (int it = 0; it < 9; ++it) {
                        double mid = 0.5 * (tLo + tHi);
                        if (testAt(mid, px, py, cbx, cby)) tHi = mid; else tLo = mid;
                    }
                    testAt(tHi, px, py, cbx, cby);
                    double ar = evalLocal(cbx, cby);
                    if (ar < bestPerim) { bestPerim = ar; bestBx = cbx; bestBy = cby; }
                }

                std::vector<Pt> combVerts = shA.base.verts;
                combVerts.reserve(combVerts.size() + shB.base.verts.size());
                for (const auto& p : shB.base.verts) combVerts.push_back({p.x + bestBx, p.y + bestBy});
                auto hull = convexHull(std::move(combVerts));
                double hullArea = polySignedArea(hull);
                double bestMbrAng = 0.0, bestMbrArea = bestPerim;
                for (size_t i = 0; i < hull.size(); ++i) {
                    Pt e = hull[(i + 1) % hull.size()] - hull[i];
                    if (std::hypot(e.x, e.y) < 1e-5) continue;
                    double ang = -std::atan2(e.y, e.x);
                    double ca = std::cos(ang), sa = std::sin(ang);
                    double mnX = 1e18, mxX = -1e18, mnY = 1e18, mxY = -1e18;
                    for (const auto& p : hull) {
                        double rx = p.x * ca - p.y * sa, ry = p.x * sa + p.y * ca;
                        mnX = std::min(mnX, rx); mxX = std::max(mxX, rx);
                        mnY = std::min(mnY, ry); mxY = std::max(mxY, ry);
                    }
                    double mw = mxX - mnX, mh = mxY - mnY;
                    if (mw <= W - 1.0 || mh <= W - 1.0) {
                        if (mw * mh < bestMbrArea) { bestMbrArea = mw * mh; bestMbrAng = ang; }
                    }
                }
                double effFill = 0.7 * (sumArea / bestMbrArea) + 0.3 * (sumArea / std::max(sumArea, hullArea));
                if (effFill > best.score) {
                    best = {effFill, tA, tB, setDeltaB, shA.base.angle, shB.base.angle, bestBx, bestBy, bestMbrAng};
                }
            }
        }
    }
    return best;
}

inline MetaItem makeMetaFromPair(const Problem& prob, FastCache& cache, const RawPairCandidate& rpc, double L, double W) {
    MetaItem mi;
    mi.isPair = true;
    mi.totalArea = prob.types[rpc.tA].area + prob.types[rpc.tB].area;
    if (rpc.score <= 0.0) return mi;

    auto baseA = makeRotatedShape(prob.types[rpc.tA], rpc.angA);
    auto baseB = makeRotatedShape(prob.types[rpc.tB], rpc.angB);
    Pt cB_in_pair{rpc.offBx - baseB.centroidOffset.x + baseA.centroidOffset.x,
                  rpc.offBy - baseB.centroidOffset.y + baseA.centroidOffset.y};
    // Center of A in baseA coords is centroidOffset; vector from centerA to centerB in world:
    Pt dCenter{(rpc.offBx + baseB.centroidOffset.x) - baseA.centroidOffset.x,
               (rpc.offBy + baseB.centroidOffset.y) - baseA.centroidOffset.y};

    double candRots[6] = {
        rpc.mbrAngle, rpc.mbrAngle + PI * 0.5, rpc.mbrAngle + PI, rpc.mbrAngle + PI * 1.5, 0.0, PI * 0.5
    };
    std::vector<double> usedRots;
    for (int k = 0; k < 6; ++k) {
        double rot = candRots[k];
        while (rot < 0) rot += 2.0 * PI;
        while (rot >= 2.0 * PI) rot -= 2.0 * PI;
        bool dup = false;
        for (double u : usedRots) if (std::abs(u - rot) < 0.04) dup = true;
        if (dup) continue;
        usedRots.push_back(rot);

        RotatedShape rA = makeRotatedShape(prob.types[rpc.tA], rpc.angA + rot);
        RotatedShape rB = makeRotatedShape(prob.types[rpc.tB], rpc.angB + rot);
        double ca = std::cos(rot), sa = std::sin(rot);
        Pt rotD{dCenter.x * ca - dCenter.y * sa, dCenter.x * sa + dCenter.y * ca};
        // Position rA at (0,0) -> its center is rA.centroidOffset.
        // Position rB so its center is rA.centroidOffset + rotD -> rB origin is:
        double bx = rA.centroidOffset.x + rotD.x - rB.centroidOffset.x;
        double by = rA.centroidOffset.y + rotD.y - rB.centroidOffset.y;

        double mnX = std::min(0.0, bx), mxX = std::max(rA.box.maxX, bx + rB.box.maxX);
        double mnY = std::min(0.0, by), mxY = std::max(rA.box.maxY, by + rB.box.maxY);
        if (mxX - mnX > L - 1.0 || mxY - mnY > W - 1.0) continue;

        const FastShape* shA = cache.addExtra(std::move(rA), (k < 4));
        const FastShape* shB = cache.addExtra(std::move(rB), (k < 4));
        mi.vars.push_back(buildMetaVariantFromSubs({{rpc.tA, 0, shA, 0.0, 0.0},
                                                    {rpc.tB, rpc.setDeltaB, shB, bx, by}}, (k < 4)));
    }
    return mi;
}

inline double evalBitObj(double tx, double ty, double sw, double sh, double W, int objMode, bool topDown) {
    double yPen = topDown ? (W - (ty + sh)) : ty;
    if (objMode == 0) return tx + 0.05 * sh + 0.001 * yPen;
    if (objMode == 1) return tx + 0.1 * sw + 0.001 * yPen;
    if (objMode == 3) return tx + sw + 0.001 * yPen;
    if (objMode == 4) return tx + 0.5 * sw + 0.001 * yPen;
    return tx + 0.0005 * yPen;
}

// =========================================================================
// EXACT CONTACT SLIDE & SUB-MM / META-ITEM FINDER + COMPACT4!
// =========================================================================
inline void exactContactSlide(const FastShape& sh, double& dx, double& dy,
                              const std::vector<FastPlaced>& placed, const XBuckets& grid,
                              double L, double W, std::vector<int>& seen, int& stamp,
                              bool topDown, int ignoreIdx = -1) {
    auto slideX = [&](double step) {
        double lo = std::max(0.0, dx - step), hi = dx;
        for (int it = 0; it < 9; ++it) {
            double mid = 0.5 * (lo + hi);
            if (grid.valid(sh, mid, dy, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) hi = mid; else lo = mid;
        }
        dx = hi;
    };
    auto slideY = [&](double step) {
        if (!topDown) {
            double lo = std::max(0.0, dy - step), hi = dy;
            for (int it = 0; it < 8; ++it) {
                double mid = 0.5 * (lo + hi);
                if (grid.valid(sh, dx, mid, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) hi = mid; else lo = mid;
            }
            dy = hi;
        } else {
            double maxY = W - sh.base.box.maxY;
            double lo = dy, hi = std::min(maxY, dy + step);
            for (int it = 0; it < 8; ++it) {
                double mid = 0.5 * (lo + hi);
                if (grid.valid(sh, dx, mid, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) lo = mid; else hi = mid;
            }
            dy = lo;
        }
    };
    slideX(2.5);
    slideY(2.5);
    slideX(2.0);
    // Tiny diagonal nudge to slip down angled slopes!
    for (double sy : {-1.0, 1.0}) {
        double lo = 0.0, hi = 3.0;
        if (grid.valid(sh, dx - 0.1, dy + sy * 0.1, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) {
            for (int it = 0; it < 6; ++it) {
                double mid = 0.5 * (lo + hi);
                if (grid.valid(sh, dx - mid, dy + sy * mid, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) lo = mid; else hi = mid;
            }
            dx -= lo; dy += sy * lo;
        }
    }
    slideX(1.5);
}

inline bool findMetaContactPos(const MetaVariant& mv, BitCanvas1mm& canvas,
                               const std::vector<FastPlaced>& placed, const XBuckets& grid,
                               std::vector<int>& seen, int& stamp,
                               double L, double W, int& monoGx, int maxGxLimit,
                               bool topDown, std::chrono::steady_clock::time_point dl,
                               double& outX, double& outY) {
    if (mv.w > L + 1e-9 || mv.h > W + 1e-9) return false;
    int maxGx = std::min(maxGxLimit, (int)std::floor(L - mv.w));
    int maxGy = (int)std::floor(W - mv.h);
    if (maxGx < monoGx || maxGy < 0) return false;

    auto validAll = [&](double tx, double ty) {
        if (tx < -1e-9 || ty < -1e-9 || tx + mv.w > L + 1e-9 || ty + mv.h > W + 1e-9) return false;
        for (const auto& sp : mv.subs) {
            if (!grid.valid(*sp.shape, tx + sp.relX, ty + sp.relY, placed, L, W, V9_GAP, seen, stamp))
                return false;
        }
        return true;
    };

    int yStepBase = (placed.size() > 80) ? 3 : 2;
    for (int gx = monoGx; gx <= maxGx; gx += 3) {
        if (((gx - monoGx) & 63) == 0 && std::chrono::steady_clock::now() >= dl) return false;
        if (gx >= 2 && canvas.rangeFreeCells(gx, gx + mv.pw - 2) < mv.onesCore) continue;
        int yStart = topDown ? maxGy : 0;
        int yEnd = topDown ? -1 : (maxGy + 2);
        int yStep = topDown ? -yStepBase : yStepBase;

        for (int gy = yStart; (topDown ? gy > -1 : gy < yEnd); gy += yStep) {
            int cgy = std::min(maxGy, std::max(0, gy));
            if (gx >= 1 && cgy >= 1 && canvas.collidesMask(mv.rowsCore, mv.sampleCore, mv.nw, gx - 1, cgy - 1)) continue;
            int ry0 = topDown ? cgy : std::max(0, cgy - yStepBase + 1);
            int ry1 = topDown ? std::min(maxGy, cgy + yStepBase - 1) : cgy;
            for (int rx = std::max(monoGx, gx - 2); rx <= gx; ++rx) {
                double tx = std::min((double)rx, L - mv.w);
                for (int ry = (topDown ? ry1 : ry0); (topDown ? ry >= ry0 : ry <= ry1); ry += (topDown ? -1 : 1)) {
                    double ty = std::min((double)ry, W - mv.h);
                    if (validAll(tx, ty)) {
                        double lo = std::max(0.0, tx - 3.5), hi = tx;
                        for (int it = 0; it < 9; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (validAll(mid, ty)) hi = mid; else lo = mid;
                        }
                        if (mv.subs.size() == 1) {
                            exactContactSlide(*mv.subs[0].shape, hi, ty, placed, grid, L, W, seen, stamp, topDown);
                        } else {
                            if (!topDown) {
                                double loY = std::max(0.0, ty - 3.0), hiY = ty;
                                for (int it = 0; it < 7; ++it) {
                                    double mid = 0.5 * (loY + hiY);
                                    if (validAll(hi, mid)) hiY = mid; else loY = mid;
                                }
                                ty = hiY;
                            } else {
                                double loY = ty, hiY = std::min(W - mv.h, ty + 3.0);
                                for (int it = 0; it < 7; ++it) {
                                    double mid = 0.5 * (loY + hiY);
                                    if (validAll(hi, mid)) loY = mid; else hiY = mid;
                                }
                                ty = loY;
                            }
                        }
                        monoGx = std::max(monoGx, (int)std::floor(hi) - 2);
                        outX = hi; outY = ty;
                        return true;
                    }
                }
            }
        }
    }
    monoGx = maxGx + 1;
    return false;
}

// Fast 4-Direction + Dual-Diagonal + Tight-Angle Jiggle Compaction
inline void compact4(const Problem& prob, const FastCache& cache,
                     std::vector<FastPlaced>& fp, int cycles = 1, bool angleJiggle = true,
                     std::chrono::steady_clock::time_point dl = std::chrono::steady_clock::time_point::max(),
                     double customL = -1.0) {
    if (fp.empty()) return;
    double useL = (customL > 0.0) ? customL : prob.L;
    XBuckets grid;
    grid.rebuild(fp);
    std::vector<int> seen(fp.size() + 100, 0);
    int stamp = 0;

    std::vector<int> pIdx(fp.size());
    std::iota(pIdx.begin(), pIdx.end(), 0);

    for (int cyc = 0; cyc < cycles; ++cyc) {
        int nModes = (cycles == 1 && !angleJiggle) ? 2 : 4;
        for (int mode = 0; mode < nModes; ++mode) {
            if (std::chrono::steady_clock::now() >= dl) return;
            if (mode < 3) {
                std::sort(pIdx.begin(), pIdx.end(), [&](int a, int b) { return fp[a].box.minX < fp[b].box.minX; });
            } else {
                std::sort(pIdx.begin(), pIdx.end(), [&](int a, int b) { return fp[a].box.maxX > fp[b].box.maxX; });
            }
            int stepCnt = 0;
            for (int idx : pIdx) {
                if ((++stepCnt & 15) == 0 && std::chrono::steady_clock::now() >= dl) return;
                AABB oldBox = fp[idx].box;
                const FastShape* curSh = fp[idx].shape;
                bool goUp = (mode == 1) || (mode == 2 && (0.5 * (fp[idx].box.minY + fp[idx].box.maxY) >= 0.5 * prob.W));

                double lo = std::max(0.0, fp[idx].dx - 45.0), hi = fp[idx].dx;
                while (lo > 0.0 && grid.valid(*curSh, lo, fp[idx].dy, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) {
                    hi = lo; lo = std::max(0.0, lo - 40.0);
                }
                for (int it = 0; it < 8; ++it) {
                    double mid = 0.5 * (lo + hi);
                    if (grid.valid(*curSh, mid, fp[idx].dy, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) hi = mid; else lo = mid;
                }
                fp[idx].dx = hi;

                if (!goUp) {
                    double loY = std::max(0.0, fp[idx].dy - 25.0), hiY = fp[idx].dy;
                    for (int it = 0; it < 7; ++it) {
                        double mid = 0.5 * (loY + hiY);
                        if (grid.valid(*curSh, fp[idx].dx, mid, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) hiY = mid; else loY = mid;
                    }
                    fp[idx].dy = hiY;
                } else {
                    double maxY = prob.W - curSh->base.box.maxY;
                    double loY = fp[idx].dy, hiY = std::min(maxY, fp[idx].dy + 25.0);
                    for (int it = 0; it < 7; ++it) {
                        double mid = 0.5 * (loY + hiY);
                        if (grid.valid(*curSh, fp[idx].dx, mid, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) loY = mid; else hiY = mid;
                    }
                    fp[idx].dy = loY;
                }

                // Dual diagonal nudge for slanted contours
                if (fp[idx].dx > 1.0) {
                    double dirsY[2] = {goUp ? 1.0 : -1.0, goUp ? -1.0 : 1.0};
                    for (double sy : dirsY) {
                        if (grid.valid(*curSh, fp[idx].dx - 0.25, fp[idx].dy + sy * 0.25, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) {
                            double tLo = 0.25, tHi = 10.0;
                            for (int it = 0; it < 6; ++it) {
                                double mid = 0.5 * (tLo + tHi);
                                if (grid.valid(*curSh, fp[idx].dx - mid, fp[idx].dy + sy * mid, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) tLo = mid; else tHi = mid;
                            }
                            fp[idx].dx -= tLo; fp[idx].dy += sy * tLo;
                        }
                    }
                }

                if (angleJiggle && cyc == cycles - 1 && mode == 0 && fp[idx].dx > 80.0) {
                    int t = fp[idx].type_idx;
                    double curRight = fp[idx].dx + curSh->base.box.maxX;
                    int checked = 0;
                    for (const auto& altSh : cache.shapes[t]) {
                        if (&altSh == curSh) continue;
                        double dAng = std::abs(altSh.base.angle - curSh->base.angle);
                        while (dAng > PI) dAng = std::abs(dAng - 2.0 * PI);
                        double dFlip = std::abs(dAng - PI);
                        if (dAng > 0.19 && dFlip > 0.12) continue;
                        if (++checked > 8) break;

                        double tdx = std::max(0.0, curRight - altSh.base.box.maxX - 2.0);
                        if (grid.valid(altSh, tdx, fp[idx].dy, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) {
                            double alLo = std::max(0.0, tdx - 25.0), alHi = tdx;
                            for (int it = 0; it < 7; ++it) {
                                double mid = 0.5 * (alLo + alHi);
                                if (grid.valid(altSh, mid, fp[idx].dy, fp, useL, prob.W, V9_GAP, seen, stamp, idx)) alHi = mid; else alLo = mid;
                            }
                            if (alHi + altSh.base.box.maxX < curRight - 1.5) {
                                fp[idx].shape = &altSh; curSh = &altSh;
                                fp[idx].dx = alHi; curRight = alHi + altSh.base.box.maxX;
                            }
                        }
                    }
                }
                fp[idx].box = {fp[idx].dx, fp[idx].dy,
                               fp[idx].dx + curSh->base.box.maxX,
                               fp[idx].dy + curSh->base.box.maxY};
                grid.remove(idx, oldBox);
                grid.add(idx, fp[idx].box);
            }
        }
    }
}

// =========================================================================
// REASSIGN SET IDs + 1mm & SUBMM PACKERS
// =========================================================================
inline void reassignSetIds(const Problem& prob, std::vector<FastPlaced>& fp) {
    std::vector<int> cnt(prob.types.size(), 0);
    std::sort(fp.begin(), fp.end(), [](const FastPlaced& a, const FastPlaced& b) {
        return a.box.minX < b.box.minX;
    });
    for (auto& p : fp) {
        int q = prob.types[p.type_idx].quantity;
        int sid = (cnt[p.type_idx] / q) + 1;
        cnt[p.type_idx]++;
        p.set_id = sid;
    }
}

inline bool findBitset1mm(const FastShape& sh, BitCanvas1mm& canvas,
                          double L, double W, int& monoGx, int maxGxLimit,
                          int stepScan, bool topDown, double& outX, double& outY) {
    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
    if (sw > L + 1e-9 || shh > W + 1e-9) return false;
    int maxGx = std::min(maxGxLimit, (int)std::floor(L - sw));
    int maxGy = (int)std::floor(W - shh);
    if (maxGx < monoGx || maxGy < 0) return false;

    for (int gx = monoGx; gx <= maxGx; gx += stepScan) {
        if (canvas.rangeFreeCells(gx, gx + sh.pw) < sh.ones1mm) continue;
        if (!topDown) {
            for (int gy = 0; gy <= maxGy; gy += stepScan) {
                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, gx, gy)) {
                    int bestGx = gx, bestGy = gy;
                    if (stepScan > 1) {
                        for (int rx = std::max(monoGx, gx - stepScan + 1); rx < gx; ++rx) {
                            if (canvas.rangeFreeCells(rx, rx + sh.pw) < sh.ones1mm) continue;
                            for (int ry = 0; ry <= maxGy; ++ry) {
                                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, rx, ry)) {
                                    bestGx = rx; bestGy = ry; goto done_dn;
                                }
                            }
                        }
                        done_dn:;
                        while (bestGy > 0 && !canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, bestGx, bestGy - 1)) bestGy--;
                    }
                    monoGx = (stepScan == 1) ? bestGx : std::max(monoGx, bestGx - stepScan + 1);
                    outX = bestGx; outY = bestGy;
                    return true;
                }
            }
        } else {
            for (int gy = maxGy; gy >= 0; gy -= stepScan) {
                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, gx, gy)) {
                    int bestGx = gx, bestGy = gy;
                    if (stepScan > 1) {
                        for (int rx = std::max(monoGx, gx - stepScan + 1); rx < gx; ++rx) {
                            if (canvas.rangeFreeCells(rx, rx + sh.pw) < sh.ones1mm) continue;
                            for (int ry = maxGy; ry >= 0; --ry) {
                                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, rx, ry)) {
                                    bestGx = rx; bestGy = ry; goto done_up;
                                }
                            }
                        }
                        done_up:;
                        while (bestGy < maxGy && !canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, bestGx, bestGy + 1)) bestGy++;
                    }
                    monoGx = (stepScan == 1) ? bestGx : std::max(monoGx, bestGx - stepScan + 1);
                    outX = bestGx; outY = bestGy;
                    return true;
                }
            }
        }
    }
    monoGx = (stepScan == 1) ? (maxGx + 1) : std::max(monoGx, maxGx - stepScan + 1);
    return false;
}

// Blazing-fast 1mm Bitset Meta-Item Sequence Packer (Pairs + Singles at bitset speed!)
inline std::vector<FastPlaced> packMetaBit1mm(const Problem& prob, const FastCache& cache,
                                              const std::vector<MetaItem>& setMetas,
                                              int setsPerUnit, int objMode, bool cleanOnly,
                                              std::chrono::steady_clock::time_point dl, double& outMaxX,
                                              double customL = -1.0, int fixedMaxUnits = -1,
                                              int stepScan = 2, bool altY = false) {
    double useL = (customL > 0.0) ? customL : prob.L;
    int gwLimit = (int)std::ceil(useL) + 4;
    std::vector<FastPlaced> placed;
    BitCanvas1mm canvas(gwLimit + 72);
    int maxUnits = (fixedMaxUnits > 0) ? fixedMaxUnits : (((int)(prob.L * prob.W / prob.setArea) + 1) / setsPerUnit);
    std::vector<std::vector<int>> startGx(setMetas.size());
    for (size_t i = 0; i < setMetas.size(); ++i) startGx[i].assign(setMetas[i].vars.size(), 0);
    outMaxX = 0.0;
    bool didMidCompact = false;
    int itemCnt = 0;

    for (int uid = 0; uid < maxUnits; ++uid) {
        if (std::chrono::steady_clock::now() >= dl) break;
        int baseSid = uid * setsPerUnit + 1;
        size_t startSz = placed.size();
        double prevMx = outMaxX;
        bool okUnit = true;

        for (size_t mi = 0; mi < setMetas.size(); ++mi) {
            const auto& item = setMetas[mi];
            bool topDown = altY && (((itemCnt++) & 1) == 1);
            double bsc = 1e18, bx = 0, by = 0;
            const MetaVariant* bmv = nullptr;
            int blim = gwLimit;
            for (size_t vi = 0; vi < item.vars.size(); ++vi) {
                const auto& mv = item.vars[vi];
                if (cleanOnly && !mv.isClean && item.vars[0].isClean) continue;
                int maxGx = std::min(blim, (int)std::floor(useL - mv.w));
                int maxGy = (int)std::floor(prob.W - mv.h);
                int gx0 = altY ? 0 : startGx[mi][vi];
                if (maxGx < gx0 || maxGy < 0) continue;
                double fx = -1, fy = -1;
                for (int gx = gx0; gx <= maxGx; gx += stepScan) {
                    if (canvas.rangeFreeCells(gx, gx + mv.pw) < mv.ones1mm) continue;
                    if (!topDown) {
                        for (int gy = 0; gy <= maxGy; gy += stepScan) {
                            if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx, gy)) {
                                int bgx = gx, bgy = gy;
                                if (stepScan > 1 && gx > gx0 && canvas.rangeFreeCells(gx - 1, gx - 1 + mv.pw) >= mv.ones1mm) {
                                    for (int ry = 0; ry <= maxGy; ++ry) {
                                        if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx - 1, ry)) { bgx = gx - 1; bgy = ry; break; }
                                    }
                                }
                                while (bgy > 0 && !canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, bgx, bgy - 1)) bgy--;
                                fx = bgx; fy = bgy; goto found_m1mm;
                            }
                        }
                    } else {
                        for (int gy = maxGy; gy >= 0; gy -= stepScan) {
                            if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx, gy)) {
                                int bgx = gx, bgy = gy;
                                if (stepScan > 1 && gx > gx0 && canvas.rangeFreeCells(gx - 1, gx - 1 + mv.pw) >= mv.ones1mm) {
                                    for (int ry = maxGy; ry >= 0; --ry) {
                                        if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx - 1, ry)) { bgx = gx - 1; bgy = ry; break; }
                                    }
                                }
                                while (bgy < maxGy && !canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, bgx, bgy + 1)) bgy++;
                                fx = bgx; fy = bgy; goto found_m1mm;
                            }
                        }
                    }
                }
                found_m1mm:;
                if (fx >= 0) {
                    if (!altY) startGx[mi][vi] = std::max(startGx[mi][vi], (int)fx - 1);
                    double sc = evalBitObj(fx, fy, mv.w, mv.h, prob.W, objMode, topDown);
                    if (sc < bsc) { bsc = sc; bx = fx; by = fy; bmv = &mv; blim = std::min(gwLimit, (int)std::ceil(bsc) + 2); }
                } else if (!altY) startGx[mi][vi] = maxGx + 1;
            }
            if (!bmv) { okUnit = false; break; }
            for (const auto& sp : bmv->subs) {
                double px = bx + sp.relX, py = by + sp.relY;
                AABB wb{px, py, px + sp.shape->base.box.maxX, py + sp.shape->base.box.maxY};
                placed.push_back({baseSid + sp.setDelta, sp.typeIdx, px, py, sp.shape, wb});
                canvas.stampPlaced1mm(placed.back());
                outMaxX = std::max(outMaxX, wb.maxX);
            }
        }
        if (!okUnit) {
            placed.resize(startSz); outMaxX = prevMx;
            if (!didMidCompact && placed.size() >= 10 && std::chrono::steady_clock::now() < dl) {
                didMidCompact = true;
                compact4(prob, cache, placed, 1, false, dl, useL);
                canvas.clear(); outMaxX = 0.0;
                for (const auto& p : placed) { canvas.stampPlaced1mm(p); outMaxX = std::max(outMaxX, p.box.maxX); }
                for (auto& v : startGx) std::fill(v.begin(), v.end(), 0);
                uid--;
                continue;
            }
            break;
        }
    }
    return placed;
}

inline bool findSubMmPosFast(const FastShape& sh, BitCanvas1mm& canvas,
                             const std::vector<FastPlaced>& placed, const XBuckets& grid,
                             std::vector<int>& seenStamp, int& stamp,
                             double L, double W, int& monoGx, int maxGxLimit,
                             std::chrono::steady_clock::time_point dl,
                             double& outX, double& outY) {
    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
    if (sw > L + 1e-9 || shh > W + 1e-9) return false;
    int maxGx = std::min(maxGxLimit, (int)std::floor(L - sw));
    int maxGy = (int)std::floor(W - shh);
    if (maxGx < monoGx || maxGy < 0) return false;

    for (int gx = monoGx; gx <= maxGx; gx += 3) {
        if (((gx - monoGx) & 63) == 0 && std::chrono::steady_clock::now() >= dl) return false;
        if (gx >= 2 && canvas.rangeFreeCells(gx, gx + sh.pw - 2) < sh.onesCore) continue;
        for (int gy = 0; gy <= maxGy + 1; gy += 2) {
            int cgy = std::min(maxGy, std::max(0, gy));
            if (gx >= 1 && cgy >= 1 && canvas.collidesMask(sh.rowsCore, sh.sampleCore, sh.nw, gx - 1, cgy - 1)) continue;
            for (int rx = std::max(monoGx, gx - 2); rx <= gx; ++rx) {
                double tx = std::min((double)rx, L - sw);
                for (int ry = std::max(0, cgy - 1); ry <= cgy; ++ry) {
                    double ty = std::min((double)ry, W - shh);
                    if (grid.valid(sh, tx, ty, placed, L, W, V9_GAP, seenStamp, stamp)) {
                        double hi = tx, hy = ty;
                        double lo = std::max(0.0, hi - 3.5);
                        for (int it = 0; it < 8; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (grid.valid(sh, mid, hy, placed, L, W, V9_GAP, seenStamp, stamp)) hi = mid; else lo = mid;
                        }
                        exactContactSlide(sh, hi, hy, placed, grid, L, W, seenStamp, stamp, false);
                        monoGx = std::max(monoGx, (int)std::floor(hi) - 2);
                        outX = hi; outY = hy;
                        return true;
                    }
                }
            }
        }
    }
    monoGx = maxGx + 1;
    return false;
}

inline std::vector<FastPlaced> packSubMmSeqFast(const Problem& prob, const FastCache& cache,
                                                const std::vector<int>& typeOrder, int objMode,
                                                bool cleanOnly, std::chrono::steady_clock::time_point dl,
                                                double& outMaxX) {
    std::vector<FastPlaced> placed;
    BitCanvas1mm canvas;
    XBuckets grid;
    std::vector<int> seenStamp(2500, 0);
    int stamp = 0;
    int maxSets = (int)(prob.L * prob.W / prob.setArea) + 1;
    std::vector<std::vector<int>> startGx(prob.types.size());
    for (size_t t = 0; t < prob.types.size(); ++t) startGx[t].assign(cache.shapes[t].size(), 0);
    outMaxX = 0.0;

    bool didMidCompact = false;
    for (int sid = 1; sid <= maxSets; ++sid) {
        if (std::chrono::steady_clock::now() >= dl) break;
        size_t startSz = placed.size();
        double prevMx = outMaxX;
        bool okSet = true;
        for (int t : typeOrder) {
            for (int q = 0; q < prob.types[t].quantity; ++q) {
                if (std::chrono::steady_clock::now() >= dl) { okSet = false; break; }
                double bsc = 1e18, bx = 0, by = 0;
                const FastShape* bsh = nullptr;
                int blim = 6000;
                for (size_t a = 0; a < std::min<size_t>(24, cache.shapes[t].size()); ++a) {
                    const auto& sh = cache.shapes[t][a];
                    if (cleanOnly && !sh.isCleanAngle) continue;
                    double tx, ty;
                    if (findSubMmPosFast(sh, canvas, placed, grid, seenStamp, stamp, prob.L, prob.W, startGx[t][a], blim, dl, tx, ty)) {
                        double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, objMode, false);
                        if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                    }
                }
                if (!bsh) { okSet = false; break; }
                int idx = (int)placed.size();
                if (idx >= (int)seenStamp.size()) seenStamp.resize(idx + 500, 0);
                AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                placed.push_back({sid, t, bx, by, bsh, wb});
                grid.add(idx, wb);
                canvas.stampCoreScanline(*bsh, bx, by);
                outMaxX = std::max(outMaxX, wb.maxX);
            }
            if (!okSet) break;
        }
        if (!okSet) {
            placed.resize(startSz); outMaxX = prevMx;
            if (!didMidCompact && placed.size() >= 10 && std::chrono::steady_clock::now() < dl) {
                didMidCompact = true;
                compact4(prob, cache, placed, 1, false, dl);
                canvas.clear(); grid.rebuild(placed); outMaxX = 0.0;
                for (const auto& p : placed) { canvas.stampCoreScanline(*p.shape, p.dx, p.dy); outMaxX = std::max(outMaxX, p.box.maxX); }
                for (auto& v : startGx) std::fill(v.begin(), v.end(), 0);
                sid--;
                continue;
            }
            break;
        }
    }
    return placed;
}

inline bool packPairBigFirst1mm(const Problem& prob, const FastCache& cache, int N,
                                 const std::vector<MetaItem>& setMetas, int objMode, bool cleanOnly,
                                 std::chrono::steady_clock::time_point dl,
                                 std::vector<FastPlaced>& outPlaced) {
    outPlaced.clear();
    BitCanvas1mm canvas;
    std::vector<std::vector<int>> startGx(setMetas.size());
    for (size_t i = 0; i < setMetas.size(); ++i) startGx[i].assign(setMetas[i].vars.size(), 0);
    bool didMidCompact = false;

    for (size_t mi = 0; mi < setMetas.size(); ++mi) {
        const auto& item = setMetas[mi];
        for (int sid = 1; sid <= N; ++sid) {
            if (std::chrono::steady_clock::now() >= dl) return false;
            auto tryMeta = [&](const MetaVariant*& oMv, double& ox, double& oy) {
                double bsc = 1e18; oMv = nullptr; int blim = 6000;
                for (size_t vi = 0; vi < item.vars.size(); ++vi) {
                    const auto& mv = item.vars[vi];
                    if (cleanOnly && !mv.isClean && item.vars[0].isClean) continue;
                    int maxGx = std::min(blim, (int)std::floor(prob.L - mv.w));
                    int maxGy = (int)std::floor(prob.W - mv.h);
                    int gx0 = startGx[mi][vi];
                    if (maxGx < gx0 || maxGy < 0) continue;
                    double fx = -1, fy = -1;
                    for (int gx = gx0; gx <= maxGx; gx += 2) {
                        if (canvas.rangeFreeCells(gx, gx + mv.pw) < mv.ones1mm) continue;
                        for (int gy = 0; gy <= maxGy; gy += 2) {
                            if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx, gy)) {
                                int bgx = gx, bgy = gy;
                                if (gx > gx0 && canvas.rangeFreeCells(gx - 1, gx - 1 + mv.pw) >= mv.ones1mm) {
                                    for (int ry = 0; ry <= maxGy; ++ry)
                                        if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx - 1, ry)) { bgx = gx - 1; bgy = ry; break; }
                                }
                                while (bgy > 0 && !canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, bgx, bgy - 1)) bgy--;
                                fx = bgx; fy = bgy; goto found_pbf;
                            }
                        }
                    }
                    found_pbf:;
                    if (fx >= 0) {
                        startGx[mi][vi] = std::max(startGx[mi][vi], (int)fx - 1);
                        double sc = evalBitObj(fx, fy, mv.w, mv.h, prob.W, objMode, false);
                        if (sc < bsc) { bsc = sc; ox = fx; oy = fy; oMv = &mv; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                    } else startGx[mi][vi] = maxGx + 1;
                }
                return oMv != nullptr;
            };
            const MetaVariant* bmv = nullptr; double bx = 0, by = 0;
            if (!tryMeta(bmv, bx, by)) {
                if (!didMidCompact && outPlaced.size() >= 10) {
                    didMidCompact = true;
                    compact4(prob, cache, outPlaced, 1, false, dl);
                    canvas.clear();
                    for (const auto& p : outPlaced) canvas.stampPlaced1mm(p);
                    for (auto& v : startGx) std::fill(v.begin(), v.end(), 0);
                    if (!tryMeta(bmv, bx, by)) return false;
                } else return false;
            }
            for (const auto& sp : bmv->subs) {
                double px = bx + sp.relX, py = by + sp.relY;
                outPlaced.push_back({sid + sp.setDelta, sp.typeIdx, px, py, sp.shape,
                                     {px, py, px + sp.shape->base.box.maxX, py + sp.shape->base.box.maxY}});
                canvas.stampPlaced1mm(outPlaced.back());
            }
        }
    }
    return true;
}

inline std::vector<FastPlaced> packMetaSeq(const Problem& prob, const FastCache& cache,
                                           const std::vector<MetaItem>& setMetas,
                                           int setsPerUnit, int objMode, bool cleanOnly, bool altY,
                                           std::chrono::steady_clock::time_point dl, double& outMaxX) {
    std::vector<FastPlaced> placed;
    BitCanvas1mm canvas;
    XBuckets grid;
    std::vector<int> seen(2500, 0);
    int stamp = 0;
    int maxUnits = ((int)(prob.L * prob.W / prob.setArea) + 1) / setsPerUnit;
    std::vector<std::vector<int>> startGx(setMetas.size());
    for (size_t i = 0; i < setMetas.size(); ++i) startGx[i].assign(setMetas[i].vars.size(), 0);
    outMaxX = 0.0;
    int unitCounter = 0;
    bool didMidCompact = false;

    for (int uid = 0; uid < maxUnits; ++uid) {
        if (std::chrono::steady_clock::now() >= dl) break;
        int baseSid = uid * setsPerUnit + 1;
        size_t startSz = placed.size();
        double prevMx = outMaxX;
        bool okUnit = true;

        for (size_t mi = 0; mi < setMetas.size(); ++mi) {
            if (std::chrono::steady_clock::now() >= dl) { okUnit = false; break; }
            const auto& item = setMetas[mi];
            bool topDown = altY && ((unitCounter % 2) == 1);
            double bsc = 1e18, bx = 0, by = 0;
            const MetaVariant* bmv = nullptr;
            int blim = 6000;
            for (size_t vi = 0; vi < item.vars.size(); ++vi) {
                const auto& mv = item.vars[vi];
                if (cleanOnly && !mv.isClean && item.vars[0].isClean) continue;
                double tx, ty;
                int st = altY ? 0 : startGx[mi][vi];
                bool okPos = (mv.subs.size() == 1 && !topDown)
                    ? findSubMmPosFast(*mv.subs[0].shape, canvas, placed, grid, seen, stamp, prob.L, prob.W, st, blim, dl, tx, ty)
                    : findMetaContactPos(mv, canvas, placed, grid, seen, stamp, prob.L, prob.W, st, blim, topDown, dl, tx, ty);
                if (okPos) {
                    if (!altY) startGx[mi][vi] = st;
                    double sc = evalBitObj(tx, ty, mv.w, mv.h, prob.W, objMode, topDown);
                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bmv = &mv; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                } else if (!altY) startGx[mi][vi] = st;
            }
            if (!bmv) { okUnit = false; break; }
            for (const auto& sp : bmv->subs) {
                int idx = (int)placed.size();
                if (idx >= (int)seen.size()) seen.resize(idx + 500, 0);
                double px = bx + sp.relX, py = by + sp.relY;
                AABB wb{px, py, px + sp.shape->base.box.maxX, py + sp.shape->base.box.maxY};
                placed.push_back({baseSid + sp.setDelta, sp.typeIdx, px, py, sp.shape, wb});
                grid.add(idx, wb);
                canvas.stampCoreScanline(*sp.shape, px, py);
                outMaxX = std::max(outMaxX, wb.maxX);
            }
            unitCounter++;
        }
        if (!okUnit) {
            placed.resize(startSz); outMaxX = prevMx;
            if (!didMidCompact && placed.size() >= 10 && std::chrono::steady_clock::now() < dl) {
                didMidCompact = true;
                compact4(prob, cache, placed, 1, false, dl);
                canvas.clear(); grid.rebuild(placed); outMaxX = 0.0;
                for (const auto& p : placed) { canvas.stampCoreScanline(*p.shape, p.dx, p.dy); outMaxX = std::max(outMaxX, p.box.maxX); }
                for (auto& v : startGx) std::fill(v.begin(), v.end(), 0);
                uid--;
                continue;
            }
            break;
        }
    }
    return placed;
}

inline bool packSubMmBigFirst(const Problem& prob, const FastCache& cache, int N,
                              const std::vector<int>& typeOrder, int objMode, bool cleanOnly,
                              int batchK, bool allowCompactMid, int stepScan,
                              std::chrono::steady_clock::time_point dl,
                              std::vector<FastPlaced>& outPlaced,
                              std::vector<int>* leftoverTypes = nullptr) {
    outPlaced.clear();
    outPlaced.reserve(N * prob.totalPiecesPerSet);
    BitCanvas1mm canvas;
    std::vector<std::vector<int>> startGx(prob.types.size());
    for (size_t t = 0; t < prob.types.size(); ++t) startGx[t].assign(cache.shapes[t].size(), 0);
    bool didMidCompact = false;
    bool subMmInit = false;
    BitCanvas1mm coreCanvas;
    XBuckets coreGrid;
    std::vector<int> coreSeen;
    int coreStamp = 0;
    std::vector<std::vector<int>> coreStartGx;

    auto initSubMmFallback = [&]() {
        subMmInit = true;
        coreCanvas.clear();
        coreGrid.rebuild(outPlaced);
        coreSeen.assign(N * prob.totalPiecesPerSet + 50, 0);
        coreStamp = 0;
        coreStartGx.resize(prob.types.size());
        for (size_t tt = 0; tt < prob.types.size(); ++tt) coreStartGx[tt].assign(cache.shapes[tt].size(), 0);
        for (const auto& p : outPlaced) coreCanvas.stampCoreScanline(*p.shape, p.dx, p.dy);
    };

    for (int sStart = 1; sStart <= N; sStart += batchK) {
        int sEnd = std::min(N, sStart + batchK - 1);
        int waveCnt = sEnd - sStart + 1;
        for (size_t ti = 0; ti < typeOrder.size(); ++ti) {
            int t = typeOrder[ti];
            int totalQ = waveCnt * prob.types[t].quantity;
            int numAng = (ti < typeOrder.size() / 2) ? std::min<int>(18, (int)cache.shapes[t].size())
                                                    : std::min<int>(14, (int)cache.shapes[t].size());
            for (int q = 0; q < totalQ; ++q) {
                if (std::chrono::steady_clock::now() >= dl) return false;
                int sid = sStart + (q / prob.types[t].quantity);
                auto tryPlace = [&](const FastShape*& oSh, double& ox, double& oy) {
                    double bsc = 1e18; oSh = nullptr; int blim = 6000;
                    for (int a = 0; a < numAng; ++a) {
                        const auto& sh = cache.shapes[t][a];
                        if (cleanOnly && !sh.isCleanAngle) continue;
                        double tx, ty;
                        if (findBitset1mm(sh, canvas, prob.L, prob.W, startGx[t][a], blim, stepScan, false, tx, ty)) {
                            double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, objMode, false);
                            if (sc < bsc) { bsc = sc; ox = tx; oy = ty; oSh = &sh; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!oSh && (stepScan == 1 || leftoverTypes != nullptr) && std::chrono::steady_clock::now() < dl) {
                        if (!subMmInit) initSubMmFallback();
                        int limA = std::min<int>(numAng, 14);
                        for (int a = 0; a < limA; ++a) {
                            const auto& sh = cache.shapes[t][a];
                            if (cleanOnly && !sh.isCleanAngle) continue;
                            double tx, ty;
                            if (findSubMmPosFast(sh, coreCanvas, outPlaced, coreGrid, coreSeen, coreStamp,
                                                 prob.L, prob.W, coreStartGx[t][a], blim, dl, tx, ty)) {
                                double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, objMode, false);
                                if (sc < bsc) { bsc = sc; ox = tx; oy = ty; oSh = &sh; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                            }
                        }
                    }
                    return oSh != nullptr;
                };
                const FastShape* bsh = nullptr; double bx = 0, by = 0;
                if (!tryPlace(bsh, bx, by)) {
                    if (allowCompactMid && !didMidCompact && outPlaced.size() >= 12) {
                        didMidCompact = true;
                        compact4(prob, cache, outPlaced, 1, false, dl);
                        canvas.clear();
                        for (const auto& p : outPlaced) canvas.stampPlaced1mm(p);
                        for (size_t tt = 0; tt < prob.types.size(); ++tt) std::fill(startGx[tt].begin(), startGx[tt].end(), 0);
                        if (subMmInit) initSubMmFallback();
                        if (!tryPlace(bsh, bx, by)) {
                            if (leftoverTypes) leftoverTypes->push_back(t);
                            else return false;
                            continue;
                        }
                    } else {
                        if (leftoverTypes) { leftoverTypes->push_back(t); continue; }
                        return false;
                    }
                }
                int gx = (int)std::round(bx), gy = (int)std::round(by);
                canvas.stamp1mm(*bsh, gx, gy);
                AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                int pid = (int)outPlaced.size();
                outPlaced.push_back({sid, t, bx, by, bsh, wb});
                if (subMmInit) {
                    if (pid >= (int)coreSeen.size()) coreSeen.resize(pid + 200, 0);
                    coreGrid.add(pid, wb);
                    coreCanvas.stampCoreScanline(*bsh, bx, by);
                }
            }
        }
    }
    return leftoverTypes ? leftoverTypes->empty() : true;
}

inline std::vector<FastPlaced> packBitSeq1mm(const Problem& prob, const FastCache& cache,
                                             const std::vector<int>& typeOrder, int objMode,
                                             int stepScan, bool cleanOnly, bool altY,
                                             const std::vector<int>& angleBias,
                                             std::chrono::steady_clock::time_point dl,
                                             double& outMaxX, int maxAng = 24,
                                             double customL = -1.0, int fixedMaxSets = -1) {
    double useL = (customL > 0.0) ? customL : prob.L;
    int gwLimit = (int)std::ceil(useL) + 4;
    std::vector<FastPlaced> placed;
    BitCanvas1mm canvas(gwLimit + 72);
    int maxSets = (fixedMaxSets > 0) ? fixedMaxSets : ((int)(prob.L * prob.W / prob.setArea) + 1);
    std::vector<std::vector<int>> startGx(prob.types.size());
    for (size_t t = 0; t < prob.types.size(); ++t) startGx[t].assign(cache.shapes[t].size(), 0);
    outMaxX = 0.0;
    int pieceCounter = 0;

    for (int sid = 1; sid <= maxSets; ++sid) {
        if (std::chrono::steady_clock::now() >= dl) break;
        size_t startSz = placed.size();
        double prevMaxX = outMaxX;
        bool okSet = true;
        for (int t : typeOrder) {
            for (int q = 0; q < prob.types[t].quantity; ++q) {
                if (std::chrono::steady_clock::now() >= dl) { okSet = false; break; }
                double bestSc = 1e18, bx = 0, by = 0;
                const FastShape* bestSh = nullptr;
                int bestLimGx = gwLimit;
                bool topDown = altY && ((pieceCounter % 2) == 1);
                int prefA = angleBias.empty() ? -1 : angleBias[t];

                for (size_t a = 0; a < std::min<size_t>((size_t)maxAng, cache.shapes[t].size()); ++a) {
                    const auto& sh = cache.shapes[t][a];
                    if (cleanOnly && !sh.isCleanAngle) continue;
                    if (prefA >= 0 && (int)a != prefA && (int)a != (prefA ^ 1)) continue;
                    double tx, ty;
                    int stDummy = altY ? 0 : startGx[t][a];
                    if (findBitset1mm(sh, canvas, useL, prob.W, stDummy, bestLimGx, stepScan, topDown, tx, ty)) {
                        if (!altY) startGx[t][a] = stDummy;
                        double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, objMode, topDown);
                        if (sc < bestSc) {
                            bestSc = sc; bx = tx; by = ty; bestSh = &sh;
                            bestLimGx = std::min(gwLimit, (int)std::ceil(bestSc / FastShape::CELL) + 2);
                        }
                    } else if (!altY) startGx[t][a] = stDummy;
                }
                if (!bestSh) { okSet = false; break; }
                int gx = (int)std::round(bx), gy = (int)std::round(by);
                canvas.stamp1mm(*bestSh, gx, gy);
                AABB wb{bx, by, bx + bestSh->base.box.maxX, by + bestSh->base.box.maxY};
                placed.push_back({sid, t, bx, by, bestSh, wb});
                outMaxX = std::max(outMaxX, wb.maxX);
                pieceCounter++;
            }
            if (!okSet) break;
        }
        if (!okSet) { placed.resize(startSz); outMaxX = prevMaxX; break; }
    }
    return placed;
}

// =========================================================================
// SPARROW-STYLE GUIDED LOCAL SEARCH (GLS) RESCUE FOR N = curBestN + 1!
// =========================================================================
inline bool sparrowGLSRescue(const Problem& prob, const FastCache& cache,
                             std::vector<FastPlaced>& fpInit, const std::vector<int>& extraTypes,
                             std::mt19937& rng,
                             std::chrono::steady_clock::time_point deadline) {
    std::vector<FastPlaced> fp = fpInit;
    int baseSz = (int)fp.size();
    int nextSid = 1;
    for (const auto& p : fp) nextSid = std::max(nextSid, p.set_id + 1);
    for (int t : extraTypes) {
        const auto& sh = cache.shapes[t][0];
        double dx = std::max(0.0, std::min(prob.L - sh.base.box.maxX, prob.L - 800.0 + (rng() % 500)));
        double dy = std::max(0.0, std::min(prob.W - sh.base.box.maxY, (double)(rng() % std::max(1, (int)(prob.W - sh.base.box.maxY)))));
        fp.push_back({nextSid, t, dx, dy, &sh, {dx, dy, dx + sh.base.box.maxX, dy + sh.base.box.maxY}});
    }
    int M = (int)fp.size();
    if (M == 0) return false;

    XBuckets grid;
    grid.rebuild(fp);
    std::vector<int> seen(M + 20, 0);
    int stamp = 0;

    // Sparse GLS weights mu[i][j] keyed by uint64_t(min, max)
    std::unordered_map<uint64_t, double> mu;
    auto pairKey = [](int a, int b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return ((uint64_t)a << 32) | (uint32_t)b;
    };
    auto getMu = [&](int a, int b) {
        auto it = mu.find(pairKey(a, b));
        return (it == mu.end()) ? 1.0 : it->second;
    };

    auto evalPiece = [&](int i, const FastShape& sh, double dx, double dy,
                         std::vector<std::pair<int, double>>* colsOut) -> double {
        double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
        if (dx < 0.0 || dy < 0.0 || dx + sw > prob.L || dy + shh > prob.W) return 1e12;
        AABB box{dx, dy, dx + sw, dy + shh};
        int gx = (int)std::round(dx), gy = (int)std::round(dy);
        int b0 = std::max(0, (int)std::floor((dx - V9_GAP) / XBuckets::BUCKET_W));
        int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((dx + sw + V9_GAP) / XBuckets::BUCKET_W));
        ++stamp;
        double sum = 0.0;
        if (colsOut) colsOut->clear();
        for (int b = b0; b <= b1; ++b) {
            for (int j : grid.buckets[b]) {
                if (j == i || seen[j] == stamp) continue;
                seen[j] = stamp;
                const auto& p = fp[j];
                if (!box.overlapsGap(p.box, V9_GAP)) continue;
                if (!fastPolySeparated(sh, dx, dy, box, *p.shape, p.dx, p.dy, p.box, V9_GAP)) {
                    double pen = pairBitOverlapPx(sh, gx, gy, *p.shape, (int)std::round(p.dx), (int)std::round(p.dy)) + 2.0;
                    double w = getMu(i, j);
                    sum += w * pen + 40.0;
                    if (colsOut) colsOut->push_back({j, pen});
                }
            }
        }
        return sum;
    };

    std::vector<double> piecePen(M, 0.0);
    std::vector<int> colList;
    auto recomputeAllPen = [&]() {
        colList.clear();
        for (int i = 0; i < M; ++i) {
            piecePen[i] = evalPiece(i, *fp[i].shape, fp[i].dx, fp[i].dy, nullptr);
            if (piecePen[i] > 0.0) colList.push_back(i);
        }
    };
    recomputeAllPen();

    // Place extra pieces cleanly first onto low-overlap spots via 1mm bit canvas (build once!)
    BitCanvas1mm canvas;
    for (int j = 0; j < baseSz; ++j) canvas.stampPlaced1mm(fp[j]);
    std::vector<std::pair<int, double>> tmpCols;
    for (int i = baseSz; i < M && std::chrono::steady_clock::now() < deadline; ++i) {
        int t = fp[i].type_idx;
        double bestCost = 1e18, bx = fp[i].dx, by = fp[i].dy; const FastShape* bsh = fp[i].shape;
        int limA = std::min<int>(10, (int)cache.shapes[t].size());
        for (int a = 0; a < limA; ++a) {
            const auto& sh = cache.shapes[t][a];
            double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
            if (sw > prob.L || shh > prob.W) continue;
            int maxGx = (int)std::floor(prob.L - sw), maxGy = (int)std::floor(prob.W - shh);
            int st0 = std::max(0, maxGx - 1800); double tx, ty;
            if (findBitset1mm(sh, canvas, prob.L, prob.W, st0, maxGx, 4, (a % 2 == 1), tx, ty)) {
                double c = evalPiece(i, sh, tx, ty, nullptr);
                if (c < bestCost) { bestCost = c; bx = tx; by = ty; bsh = &sh; if (c == 0.0) break; }
            }
            for (int r = 0; r < 10; ++r) {
                double minRx = (r < 6) ? std::max(0.0, prob.L - 2200.0) : 0.0;
                double rx = std::uniform_real_distribution<double>(minRx, prob.L - sw)(rng);
                double ry = std::uniform_real_distribution<double>(0.0, prob.W - shh)(rng);
                double c = evalPiece(i, sh, rx, ry, nullptr);
                if (c < bestCost) { bestCost = c; bx = rx; by = ry; bsh = &sh; }
            }
        }
        grid.remove(i, fp[i].box);
        fp[i].dx = bx; fp[i].dy = by; fp[i].shape = bsh;
        fp[i].box = {bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
        grid.add(i, fp[i].box);
        canvas.stampPlaced1mm(fp[i]);
    }
    recomputeAllPen();

    int stagnate = 0, stallRound = 0;
    size_t bestColCount = colList.size();
    int iter = 0;
    while (!colList.empty() && std::chrono::steady_clock::now() < deadline && iter < 2000) {
        iter++;
        // Occasionally nudge a non-colliding neighbor away from a collision cluster to open slack!
        if (iter % 3 == 0 && stagnate >= 2) {
            int colRef = colList[rng() % colList.size()];
            double refCx = 0.5 * (fp[colRef].box.minX + fp[colRef].box.maxX);
            double refCy = 0.5 * (fp[colRef].box.minY + fp[colRef].box.maxY);
            int b0 = std::max(0, (int)std::floor((fp[colRef].box.minX - 90.0) / XBuckets::BUCKET_W));
            int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((fp[colRef].box.maxX + 90.0) / XBuckets::BUCKET_W));
            std::vector<int> neigh;
            for (int b = b0; b <= b1; ++b)
                for (int j : grid.buckets[b])
                    if (piecePen[j] == 0.0 && fp[j].box.overlapsGap(fp[colRef].box, 90.0)) neigh.push_back(j);
            if (!neigh.empty()) {
                int j = neigh[rng() % neigh.size()];
                double jCx = 0.5 * (fp[j].box.minX + fp[j].box.maxX);
                double jCy = 0.5 * (fp[j].box.minY + fp[j].box.maxY);
                double bestDist2 = (jCx - refCx) * (jCx - refCx) + (jCy - refCy) * (jCy - refCy);
                double nxBest = fp[j].dx, nyBest = fp[j].dy; const FastShape* nshBest = fp[j].shape; bool moved = false;
                int jt = fp[j].type_idx; int jNumA = std::min<int>(16, (int)cache.shapes[jt].size());
                for (int s = 0; s < 20; ++s) {
                    const auto& sh = (s < 14) ? *fp[j].shape : cache.shapes[jt][rng() % jNumA];
                    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
                    if (sw > prob.L || shh > prob.W) continue;
                    double spX = 15.0 + (rng() % 140), spY = 15.0 + (rng() % 140);
                    double sx = (jCx >= refCx ? 1.0 : -1.0) * std::uniform_real_distribution<double>(0.0, spX)(rng);
                    double sy = (jCy >= refCy ? 1.0 : -1.0) * std::uniform_real_distribution<double>(0.0, spY)(rng);
                    double tx = std::max(0.0, std::min(prob.L - sw, fp[j].dx + sx));
                    double ty = std::max(0.0, std::min(prob.W - shh, fp[j].dy + sy));
                    double c = evalPiece(j, sh, tx, ty, nullptr);
                    if (c == 0.0) {
                        double cx = tx + 0.5 * sw, cy = ty + 0.5 * shh;
                        double d2 = (cx - refCx) * (cx - refCx) + (cy - refCy) * (cy - refCy);
                        if (d2 > bestDist2 + 25.0) { bestDist2 = d2; nxBest = tx; nyBest = ty; nshBest = &sh; moved = true; }
                    }
                }
                if (moved) {
                    grid.remove(j, fp[j].box);
                    fp[j].dx = nxBest; fp[j].dy = nyBest; fp[j].shape = nshBest;
                    fp[j].box = {nxBest, nyBest, nxBest + nshBest->base.box.maxX, nyBest + nshBest->base.box.maxY};
                    grid.add(j, fp[j].box);
                }
            }
        }

        int pickIdx = colList[rng() % colList.size()];
        if (rng() % 2 == 0) {
            for (int k = 0; k < 3; ++k) {
                int cand = colList[rng() % colList.size()];
                if (prob.types[fp[cand].type_idx].area < prob.types[fp[pickIdx].type_idx].area) pickIdx = cand;
            }
        }
        int t = fp[pickIdx].type_idx;
        double curCost = evalPiece(pickIdx, *fp[pickIdx].shape, fp[pickIdx].dx, fp[pickIdx].dy, &tmpCols);
        if (curCost == 0.0) { recomputeAllPen(); continue; }

        double bestCost = curCost;
        double bestObj = curCost + 1e-4 * fp[pickIdx].box.maxX;
        double bx = fp[pickIdx].dx, by = fp[pickIdx].dy;
        const FastShape* bsh = fp[pickIdx].shape;

        int numA = std::min<int>(24, (int)cache.shapes[t].size());
        bool didScan = (iter == 1 || (iter % 18 == 1 && M <= 450));
        if (didScan) {
            canvas.clear();
            for (int j = 0; j < M; ++j) if (j != pickIdx) canvas.stampPlaced1mm(fp[j]);
        }
        for (int s = 0; s < 44; ++s) {
            int a = rng() % numA;
            const auto& sh = cache.shapes[t][a];
            double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
            if (sw > prob.L || shh > prob.W) continue;
            double tx, ty;
            if (didScan && s < 4) {
                int st = 0;
                if (!findBitset1mm(sh, canvas, prob.L, prob.W, st, (int)std::floor(prob.L - sw), 6, (s % 2 == 1), tx, ty))
                    continue;
            } else if (s < 16) {
                // Fine sub-mm local nesting shifts (8..65mm)
                double spanX = 8.0 + (rng() % 58);
                double spanY = 8.0 + (rng() % 58);
                double sx = (rng() % 2 == 0 ? 1.0 : -1.0) * spanX * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                double sy = (rng() % 2 == 0 ? 1.0 : -1.0) * spanY * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                tx = std::max(0.0, std::min(prob.L - sw, fp[pickIdx].dx + sx));
                ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + sy));
            } else if (s < 32) {
                double spanX = 65.0 + (rng() % 320);
                double spanY = 50.0 + (rng() % 220);
                double sx = (rng() % 2 == 0 ? 1.0 : -1.0) * spanX * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                double sy = (rng() % 2 == 0 ? 1.0 : -1.0) * spanY * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                tx = std::max(0.0, std::min(prob.L - sw, fp[pickIdx].dx + sx));
                ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + sy));
            } else {
                tx = std::uniform_real_distribution<double>(std::max(0.0, prob.L - 3200.0), prob.L - sw)(rng);
                ty = std::uniform_real_distribution<double>(0.0, prob.W - shh)(rng);
            }
            double c = evalPiece(pickIdx, sh, tx, ty, nullptr);
            double obj = c + 1e-4 * (tx + sw);
            if (obj < bestObj) {
                bestObj = obj; bestCost = c; bx = tx; by = ty; bsh = &sh;
                if (c == 0.0) break;
            }
        }

        if (bestCost < curCost - 1e-6 || (bestCost <= curCost && rng() % 5 == 0)) {
            AABB oldBox = fp[pickIdx].box;
            grid.remove(pickIdx, oldBox);
            fp[pickIdx].dx = bx; fp[pickIdx].dy = by; fp[pickIdx].shape = bsh;
            fp[pickIdx].box = {bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
            grid.add(pickIdx, fp[pickIdx].box);
            // Fast local update: re-eval pickIdx and pieces near oldBox/newBox
            std::vector<int> dirty = {pickIdx};
            auto markNear = [&](const AABB& bxArea) {
                int b0 = std::max(0, (int)std::floor((bxArea.minX - V9_GAP) / XBuckets::BUCKET_W));
                int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((bxArea.maxX + V9_GAP) / XBuckets::BUCKET_W));
                ++stamp;
                for (int b = b0; b <= b1; ++b)
                    for (int j : grid.buckets[b])
                        if (seen[j] != stamp && fp[j].box.overlapsGap(bxArea, V9_GAP)) { seen[j] = stamp; dirty.push_back(j); }
            };
            markNear(oldBox); markNear(fp[pickIdx].box);
            for (int d : dirty) piecePen[d] = evalPiece(d, *fp[d].shape, fp[d].dx, fp[d].dy, nullptr);
            colList.clear();
            for (int i = 0; i < M; ++i) if (piecePen[i] > 0.0) colList.push_back(i);
            if (colList.size() < bestColCount) { bestColCount = colList.size(); stagnate = 0; }
            else stagnate++;
        } else {
            stagnate++;
            for (const auto& cp : tmpCols) {
                uint64_t pk = pairKey(pickIdx, cp.first);
                mu[pk] = std::min(8.0, getMu(pickIdx, cp.first) + 0.8);
            }
        }

        if (stagnate >= 10) {
            stagnate = 0; stallRound++;
            // Compact all valid non-colliding pieces (left + vertical squeeze) to open space!
            std::vector<bool> isCol(M, false);
            for (int ci : colList) isCol[ci] = true;
            for (int i = 0; i < M; ++i) {
                if (isCol[i]) continue;
                const FastShape* sh = fp[i].shape;
                double lo = std::max(0.0, fp[i].dx - 40.0), hi = fp[i].dx;
                for (int it = 0; it < 7; ++it) {
                    double mid = 0.5 * (lo + hi);
                    if (grid.valid(*sh, mid, fp[i].dy, fp, prob.L, prob.W, V9_GAP, seen, stamp, i)) hi = mid; else lo = mid;
                }
                double nY = fp[i].dy;
                if (stallRound % 2 == 1) {
                    double loY = std::max(0.0, fp[i].dy - 30.0), hiY = fp[i].dy;
                    for (int it = 0; it < 6; ++it) {
                        double mid = 0.5 * (loY + hiY);
                        if (grid.valid(*sh, hi, mid, fp, prob.L, prob.W, V9_GAP, seen, stamp, i)) hiY = mid; else loY = mid;
                    }
                    nY = hiY;
                }
                if (hi < fp[i].dx - 0.1 || nY < fp[i].dy - 0.1) {
                    grid.remove(i, fp[i].box);
                    fp[i].dx = hi; fp[i].dy = nY;
                    fp[i].box = {hi, nY, hi + sh->base.box.maxX, nY + sh->base.box.maxY};
                    grid.add(i, fp[i].box);
                }
            }
            recomputeAllPen();
        }
    }

    if (colList.empty()) {
        reassignSetIds(prob, fp);
        compact4(prob, cache, fp, 1, false);
        fpInit = std::move(fp);
        return true;
    }
    return false;
}

// =========================================================================
// V11 SPARROW STRIP-COMPRESS + SA + COORDINATE DESCENT + SWAP + BAND RUIN!
// =========================================================================
inline bool sparrowStripCompress(const Problem& prob, FastCache& cache, int targetN,
                                 const std::vector<MetaItem>& pairMetas,
                                 const std::vector<int>& ordArea,
                                 const std::vector<FastPlaced>& seedBestFP,
                                 const std::vector<FastPlaced>& seedAltFP,
                                 const std::vector<FastPlaced>& seedExtTargetFP,
                                 const std::vector<FastPlaced>& partialBF,
                                 const std::vector<int>& leftoversBF,
                                 bool forceFreshInits,
                                 std::mt19937& rng,
                                 std::chrono::steady_clock::time_point deadline,
                                 std::vector<FastPlaced>& fpOut) {
    size_t reqSz = (size_t)targetN * (size_t)prob.totalPiecesPerSet;
    const double L_EXT = 7800.0;
    auto dlInit = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(2200));

    auto normAng = [](double a) {
        while (a < 0.0) a += 2.0 * PI;
        while (a >= 2.0 * PI) a -= 2.0 * PI;
        return a;
    };
    std::unordered_map<uint64_t, const FastShape*> extraAngMap;
    auto getContShape = [&](int t, double rawAng) -> const FastShape* {
        if (prob.types[t].isCircle) return &cache.shapes[t][0];
        double a = normAng(rawAng);
        int halfDegKey = ((int)std::round(a * 360.0 / PI)) % 720;
        uint64_t key = ((uint64_t)t << 16) | (uint32_t)halfDegKey;
        auto it = extraAngMap.find(key);
        if (it != extraAngMap.end()) return it->second;
        for (const auto& fs : cache.shapes[t]) {
            double d = std::abs(fs.base.angle - a);
            if (d > PI) d = 2.0 * PI - d;
            if (d < 0.008) { extraAngMap[key] = &fs; return &fs; }
        }
        if (cache.extraShapes.size() >= 900) return nullptr;
        const FastShape* added = cache.addExtra(makeRotatedShape(prob.types[t], a), false);
        extraAngMap[key] = added;
        return added;
    };

    std::vector<FastPlaced> fpBest;
    double bestMaxX = 1e18;
    auto considerInit = [&](std::vector<FastPlaced>&& cand) {
        if (cand.size() != reqSz) return;
        compact4(prob, cache, cand, 1, false, dlInit, L_EXT);
        double mx = 0.0;
        for (const auto& p : cand) mx = std::max(mx, p.box.maxX);
        if (mx < bestMaxX) { bestMaxX = mx; fpBest = std::move(cand); }
    };

    auto appendOneSetClean = [&](const std::vector<FastPlaced>& baseFP) -> std::vector<FastPlaced> {
        if (baseFP.empty() || baseFP.size() + (size_t)prob.totalPiecesPerSet != reqSz) return {};
        auto fp0 = baseFP;
        BitCanvas1mm c0((int)L_EXT + 80);
        double seedMx = 0.0;
        for (const auto& p : fp0) { c0.stampPlaced1mm(p); seedMx = std::max(seedMx, p.box.maxX); }
        int stHint = std::max(0, (int)std::floor(seedMx) - 1800);
        for (int t : ordArea) {
            for (int q = 0; q < prob.types[t].quantity; ++q) {
                double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = (int)L_EXT;
                for (size_t a = 0; a < std::min<size_t>(28, cache.shapes[t].size()); ++a) {
                    double tx, ty; int st0 = stHint;
                    if (findBitset1mm(cache.shapes[t][a], c0, L_EXT, prob.W, st0, blim, 2, false, tx, ty)) {
                        double sc = evalBitObj(tx, ty, cache.shapes[t][a].base.box.maxX, cache.shapes[t][a].base.box.maxY, prob.W, 0, false);
                        if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[t][a]; blim = std::min((int)L_EXT, (int)std::ceil(bsc) + 2); }
                    }
                }
                if (!bsh) return {};
                c0.stamp1mm(*bsh, (int)std::round(bx), (int)std::round(by));
                fp0.push_back({targetN, t, bx, by, bsh, {bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY}});
            }
        }
        return fp0;
    };

    if (!forceFreshInits) {
        if (seedExtTargetFP.size() == reqSz) {
            auto cExt = seedExtTargetFP;
            considerInit(std::move(cExt));
        }
        considerInit(appendOneSetClean(seedBestFP));
        considerInit(appendOneSetClean(seedAltFP));
    }

    // Init 1: partialBF + missing leftovers placed cleanly on [0, L_EXT]
    if (!forceFreshInits && !partialBF.empty() && leftoversBF.size() <= (size_t)prob.totalPiecesPerSet + 12) {
        auto fp1 = partialBF;
        BitCanvas1mm c1((int)L_EXT + 80);
        for (const auto& p : fp1) c1.stampPlaced1mm(p);
        std::vector<int> lft = leftoversBF;
        std::sort(lft.begin(), lft.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });
        bool ok1 = true;
        for (int t : lft) {
            double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = (int)L_EXT;
            for (size_t a = 0; a < std::min<size_t>(26, cache.shapes[t].size()); ++a) {
                double tx, ty; int st0 = 0;
                if (findBitset1mm(cache.shapes[t][a], c1, L_EXT, prob.W, st0, blim, 2, false, tx, ty)) {
                    double sc = evalBitObj(tx, ty, cache.shapes[t][a].base.box.maxX, cache.shapes[t][a].base.box.maxY, prob.W, 0, false);
                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[t][a]; blim = std::min((int)L_EXT, (int)std::ceil(bsc) + 2); }
                }
            }
            if (!bsh) { ok1 = false; break; }
            c1.stamp1mm(*bsh, (int)std::round(bx), (int)std::round(by));
            fp1.push_back({targetN, t, bx, by, bsh, {bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY}});
        }
        if (ok1) considerInit(std::move(fp1));
    }

    // Init 2: PairBLF, PairRight & PairMidRight on [0, L_EXT]
    if (!pairMetas.empty() && std::chrono::steady_clock::now() < dlInit) {
        double mx = 0.0;
        considerInit(packMetaBit1mm(prob, cache, pairMetas, 1, 3, false, dlInit, mx, L_EXT, targetN));
        if (std::chrono::steady_clock::now() < dlInit)
            considerInit(packMetaBit1mm(prob, cache, pairMetas, 1, 0, false, dlInit, mx, L_EXT, targetN));
        if (std::chrono::steady_clock::now() < dlInit)
            considerInit(packMetaBit1mm(prob, cache, pairMetas, 1, 4, false, dlInit, mx, L_EXT, targetN));
    }

    // Init 3: CleanArea1mm & CleanRight1mm on [0, L_EXT]
    if (std::chrono::steady_clock::now() < dlInit) {
        double mx = 0.0; std::vector<int> noBias;
        considerInit(packBitSeq1mm(prob, cache, ordArea, 3, 2, true, false, noBias, dlInit, mx, 28, L_EXT, targetN));
        if (std::chrono::steady_clock::now() < dlInit)
            considerInit(packBitSeq1mm(prob, cache, ordArea, 0, 2, true, false, noBias, dlInit, mx, 28, L_EXT, targetN));
    }

    // Init 4: Randomized restarts across small, medium, and dense sheets!
    if (reqSz <= 560) {
        for (int tri = 0; tri < 8 && std::chrono::steady_clock::now() < dlInit; ++tri) {
            auto shOrd = ordArea;
            if (shOrd.size() >= 3) {
                int swCnt = 2 + (rng() % 5);
                for (int sw = 0; sw < swCnt; ++sw) std::swap(shOrd[rng() % shOrd.size()], shOrd[rng() % shOrd.size()]);
            }
            double mx = 0.0; std::vector<int> rBias(prob.types.size(), -1);
            for (size_t i = 0; i < std::min<size_t>(5, shOrd.size()); ++i)
                if (rng() % 2 == 0) rBias[shOrd[i]] = (int)(rng() % std::min<int>(24, (int)cache.shapes[shOrd[i]].size()));
            static const int OMS[4] = {0, 2, 3, 4};
            considerInit(packBitSeq1mm(prob, cache, shOrd, OMS[rng() % 4], 2, (tri % 3 == 0), (tri % 2 == 1), rBias, dlInit, mx, 28, L_EXT, targetN));
        }
    }

    if (fpBest.size() != reqSz) return false;
#ifdef V9_DEBUG
    std::cerr << "  [STRIP] targetN=" << targetN << " initOK bestMaxX=" << bestMaxX << "\n";
#endif
    if (bestMaxX <= prob.L - 1e-6) {
        reassignSetIds(prob, fpBest);
        compact4(prob, cache, fpBest, 1, true, deadline);
        fpOut = std::move(fpBest);
        return true;
    }
    if (bestMaxX > 7750.0) return false;

    double L_cur = bestMaxX;
    double stepFrac = 0.26;
    int failShrink = 0;
    auto pairKey = [](int a, int b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return ((uint64_t)a << 32) | (uint32_t)b;
    };

    while (L_cur > prob.L && std::chrono::steady_clock::now() < deadline) {
        auto now = std::chrono::steady_clock::now();
        double remMs = std::chrono::duration<double, std::milli>(deadline - now).count();
        double over = L_cur - prob.L;
        double minStep = (remMs > 7000.0) ? 10.0 : 14.0;
        double stepMm = std::max(minStep, std::min(52.0, over * stepFrac));
        bool finalPush = (over <= 15.0) || (remMs < 2500.0 && over <= 65.0);
        double L_next = finalPush ? prob.L : std::max(prob.L, L_cur - stepMm);
        auto stepDL = (L_next <= prob.L + 0.5) ? deadline
                      : std::min(deadline, now + std::chrono::milliseconds((long long)std::min(remMs * 0.45, std::max(1100.0, remMs * ((over <= 35.0) ? 0.55 : 0.30)))));

        auto fp = fpBest;
        int M = (int)fp.size();
        for (int i = 0; i < M; ++i) {
            if (fp[i].box.maxX > L_next) {
                double sw = fp[i].shape->base.box.maxX;
                double ndx = std::max(0.0, L_next - sw - (rng() % 10) * 0.5);
                fp[i].dx = ndx;
                fp[i].box.minX = ndx; fp[i].box.maxX = ndx + sw;
            }
        }

        XBuckets grid;
        grid.rebuild(fp);
        std::vector<int> seen(M + 32, 0);
        int stamp = 0;
        std::unordered_map<uint64_t, double> mu;
        auto getMu = [&](int a, int b) {
            auto it = mu.find(pairKey(a, b));
            return (it == mu.end()) ? 1.0 : it->second;
        };

        auto evalPieceEx = [&](int i, const FastShape& sh, double dx, double dy, int skipB,
                               std::vector<std::pair<int, double>>* colsOut) -> double {
            double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
            if (dx < 0.0 || dy < 0.0 || dx + sw > L_next || dy + shh > prob.W) return 1e12;
            AABB box{dx, dy, dx + sw, dy + shh};
            int gx = (int)std::round(dx), gy = (int)std::round(dy);
            int b0 = std::max(0, (int)std::floor((dx - V9_GAP) / XBuckets::BUCKET_W));
            int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((dx + sw + V9_GAP) / XBuckets::BUCKET_W));
            ++stamp;
            double sum = 0.0;
            if (colsOut) colsOut->clear();
            for (int b = b0; b <= b1; ++b) {
                for (int j : grid.buckets[b]) {
                    if (j == i || j == skipB || seen[j] == stamp) continue;
                    seen[j] = stamp;
                    const auto& p = fp[j];
                    if (!box.overlapsGap(p.box, V9_GAP)) continue;
                    if (!fastPolySeparated(sh, dx, dy, box, *p.shape, p.dx, p.dy, p.box, V9_GAP)) {
                        double pen = pairBitOverlapPx(sh, gx, gy, *p.shape, (int)std::round(p.dx), (int)std::round(p.dy)) + 2.0;
                        double w = getMu(i, j);
                        sum += w * pen + 40.0;
                        if (colsOut) colsOut->push_back({j, pen});
                    }
                }
            }
            return sum;
        };

        std::vector<double> piecePen(M, 0.0);
        std::vector<int> colList;
        auto recomputeAll = [&]() {
            colList.clear();
            for (int i = 0; i < M; ++i) {
                piecePen[i] = evalPieceEx(i, *fp[i].shape, fp[i].dx, fp[i].dy, -1, nullptr);
                if (piecePen[i] > 0.0) colList.push_back(i);
            }
        };
        recomputeAll();

        BitCanvas1mm canvas((int)std::ceil(L_next) + 72);
        std::vector<std::pair<int, double>> tmpCols;
        int stagnate = 0, stallRound = 0, iter = 0;
        size_t bestStepCols = colList.size();
        auto bestStepFP = fp;
        double T = 24.0;

        while (!colList.empty() && std::chrono::steady_clock::now() < stepDL && iter < 3600) {
            iter++;
            T = std::max(0.8, T * 0.9965);
            if ((iter % 300) == 0) {
                for (auto& kv : mu) kv.second = 1.0 + 0.85 * (kv.second - 1.0);
            }

            // Multi-trial local pocket/band ruin & exact SubMm repack (rotating cluster centers)!
            if (colList.size() <= 16 && stagnate > 0 && (stagnate % 14 == 0) && M <= 480 && L_next <= prob.L + 200.0) {
                int cref = colList[rng() % colList.size()];
                double rCx = 0.5 * (fp[cref].box.minX + fp[cref].box.maxX);
                double rCy = 0.5 * (fp[cref].box.minY + fp[cref].box.maxY);
                std::vector<int> pocket;
                std::vector<bool> inP(M, false);
                for (int ci : colList) if (!inP[ci]) { inP[ci] = true; pocket.push_back(ci); }
                std::vector<std::pair<double, int>> candsN;
                for (int i = 0; i < M; ++i) {
                    if (inP[i]) continue;
                    double cx = 0.5 * (fp[i].box.minX + fp[i].box.maxX);
                    double cy = 0.5 * (fp[i].box.minY + fp[i].box.maxY);
                    double d2 = (cx - rCx) * (cx - rCx) + (cy - rCy) * (cy - rCy);
                    if (d2 <= 420.0 * 420.0) candsN.push_back({d2, i});
                }
                std::sort(candsN.begin(), candsN.end());
                size_t maxPocket = (size_t)std::min<int>(16, std::max<int>((int)colList.size() + 4, M / 2));
                for (size_t k = 0; k < candsN.size() && pocket.size() < maxPocket; ++k) {
                    inP[candsN[k].second] = true; pocket.push_back(candsN[k].second);
                }
                if (pocket.size() >= colList.size() && pocket.size() <= 18) {
                    std::vector<FastPlaced> fixed;
                    double pMinX = L_next;
                    for (int i = 0; i < M; ++i) {
                        if (!inP[i]) fixed.push_back(fp[i]);
                        else pMinX = std::min(pMinX, fp[i].box.minX);
                    }
                    if (fixed.size() == (size_t)M - pocket.size()) {
                        BitCanvas1mm subCBase((int)std::ceil(L_next) + 72);
                        XBuckets subGBase; subGBase.rebuild(fixed);
                        for (const auto& pf : fixed) subCBase.stampCoreScanline(*pf.shape, pf.dx, pf.dy);
                        int stHint = std::max(0, (int)std::floor(pMinX) - 90);

                        for (int tr = 0; tr < 2 && std::chrono::steady_clock::now() < stepDL; ++tr) {
                            auto pOrd = pocket;
                            if (tr == 0) {
                                std::sort(pOrd.begin(), pOrd.end(), [&](int a, int b) {
                                    return prob.types[fp[a].type_idx].area > prob.types[fp[b].type_idx].area;
                                });
                            } else {
                                std::shuffle(pOrd.begin(), pOrd.end(), rng);
                            }
                            int om = (tr == 0) ? 3 : 2;
                            BitCanvas1mm subC = subCBase;
                            XBuckets subG = subGBase;
                            std::vector<int> subSeen(M + 40, 0); int subSt = 0;
                            auto fpTrial = fixed;
                            bool okP = true;
                            for (int idx : pOrd) {
                                if (std::chrono::steady_clock::now() >= stepDL) { okP = false; break; }
                                int pt = fp[idx].type_idx;
                                double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = (int)std::ceil(L_next);
                                for (size_t a = 0; a < std::min<size_t>(18, cache.shapes[pt].size()); ++a) {
                                    double tx, ty; int st0 = (tr == 1) ? 0 : stHint;
                                    if (findSubMmPosFast(cache.shapes[pt][a], subC, fpTrial, subG, subSeen, subSt,
                                                         L_next, prob.W, st0, blim, stepDL, tx, ty)) {
                                        double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, om, false);
                                        if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[pt][a]; blim = std::min((int)std::ceil(L_next), (int)std::ceil(bsc) + 2); }
                                    }
                                }
                                if (!bsh) { okP = false; break; }
                                int pid = (int)fpTrial.size();
                                AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                                fpTrial.push_back({fp[idx].set_id, pt, bx, by, bsh, wb});
                                subG.add(pid, wb); subC.stampCoreScanline(*bsh, bx, by);
                            }
                            if (okP && fpTrial.size() == (size_t)M) {
                                fp = std::move(fpTrial);
                                grid.rebuild(fp);
                                recomputeAll();
                                break;
                            }
                        }
                        if (colList.empty()) break;
                    }
                }
            }

            // Pairwise coordinate swap between a colliding piece and a nearby non-colliding piece!
            if (iter % 7 == 0 && (stagnate >= 2 || colList.size() <= 14)) {
                int i = colList[rng() % colList.size()];
                int tI = fp[i].type_idx;
                int bestJ = -1;
                double bestSum = piecePen[i] - 4.0;
                double bIx = 0, bIy = 0, bJx = 0, bJy = 0;
                const FastShape *bShI = nullptr, *bShJ = nullptr;
                for (int tries = 0; tries < 8; ++tries) {
                    int j = rng() % M;
                    if (j == i || piecePen[j] > 0.0) continue;
                    int tJ = fp[j].type_idx;
                    if (tI == tJ) continue;
                    double arI = prob.types[tI].area, arJ = prob.types[tJ].area;
                    if (arI < 0.45 * arJ || arJ < 0.45 * arI) continue;

                    double bestPairScore = 1e18;
                    double nIx = 0, nIy = 0, nJx = 0, nJy = 0;
                    const FastShape *nShI = nullptr, *nShJ = nullptr;
                    for (size_t aI = 0; aI < std::min<size_t>(4, cache.shapes[tI].size()); ++aI) {
                        const auto& shI = cache.shapes[tI][aI];
                        if (shI.base.box.maxX > L_next || shI.base.box.maxY > prob.W) continue;
                        double xI = std::max(0.0, std::min(L_next - shI.base.box.maxX, fp[j].dx));
                        double yI = std::max(0.0, std::min(prob.W - shI.base.box.maxY, fp[j].dy));
                        double pI = evalPieceEx(i, shI, xI, yI, j, nullptr);
                        if (pI >= bestPairScore) continue;
                        for (size_t aJ = 0; aJ < std::min<size_t>(4, cache.shapes[tJ].size()); ++aJ) {
                            const auto& shJ = cache.shapes[tJ][aJ];
                            if (shJ.base.box.maxX > L_next || shJ.base.box.maxY > prob.W) continue;
                            double xJ = std::max(0.0, std::min(L_next - shJ.base.box.maxX, fp[i].dx));
                            double yJ = std::max(0.0, std::min(prob.W - shJ.base.box.maxY, fp[i].dy));
                            double pJ = evalPieceEx(j, shJ, xJ, yJ, i, nullptr);
                            double mut = 0.0;
                            AABB bI{xI, yI, xI + shI.base.box.maxX, yI + shI.base.box.maxY};
                            AABB bJ{xJ, yJ, xJ + shJ.base.box.maxX, yJ + shJ.base.box.maxY};
                            if (bI.overlapsGap(bJ, V9_GAP) && !fastPolySeparated(shI, xI, yI, bI, shJ, xJ, yJ, bJ, V9_GAP)) {
                                mut = pairBitOverlapPx(shI, (int)std::round(xI), (int)std::round(yI), shJ, (int)std::round(xJ), (int)std::round(yJ)) + 42.0;
                            }
                            if (pI + pJ + mut < bestPairScore) {
                                bestPairScore = pI + pJ + mut;
                                nIx = xI; nIy = yI; nShI = &shI;
                                nJx = xJ; nJy = yJ; nShJ = &shJ;
                            }
                        }
                    }
                    if (bestPairScore < bestSum && nShI && nShJ) {
                        bestSum = bestPairScore; bestJ = j;
                        bIx = nIx; bIy = nIy; bShI = nShI;
                        bJx = nJx; bJy = nJy; bShJ = nShJ;
                    }
                }
                if (bestJ >= 0) {
                    AABB oI = fp[i].box, oJ = fp[bestJ].box;
                    grid.remove(i, oI); grid.remove(bestJ, oJ);
                    fp[i].dx = bIx; fp[i].dy = bIy; fp[i].shape = bShI;
                    fp[i].box = {bIx, bIy, bIx + bShI->base.box.maxX, bIy + bShI->base.box.maxY};
                    fp[bestJ].dx = bJx; fp[bestJ].dy = bJy; fp[bestJ].shape = bShJ;
                    fp[bestJ].box = {bJx, bJy, bJx + bShJ->base.box.maxX, bJy + bShJ->base.box.maxY};
                    grid.add(i, fp[i].box); grid.add(bestJ, fp[bestJ].box);
                    recomputeAll();
                    if (colList.size() < bestStepCols) { bestStepCols = colList.size(); bestStepFP = fp; stagnate = 0; }
                    if (colList.empty()) break;
                }
            }

            if (iter % 3 == 0 && stagnate >= 2) {
                int colRef = colList[rng() % colList.size()];
                double refCx = 0.5 * (fp[colRef].box.minX + fp[colRef].box.maxX);
                double refCy = 0.5 * (fp[colRef].box.minY + fp[colRef].box.maxY);
                int b0 = std::max(0, (int)std::floor((fp[colRef].box.minX - 110.0) / XBuckets::BUCKET_W));
                int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((fp[colRef].box.maxX + 110.0) / XBuckets::BUCKET_W));
                std::vector<int> neigh;
                for (int b = b0; b <= b1; ++b)
                    for (int j : grid.buckets[b])
                        if (piecePen[j] == 0.0 && fp[j].box.overlapsGap(fp[colRef].box, 110.0)) neigh.push_back(j);
                if (!neigh.empty()) {
                    int j = neigh[rng() % neigh.size()];
                    double jCx = 0.5 * (fp[j].box.minX + fp[j].box.maxX);
                    double jCy = 0.5 * (fp[j].box.minY + fp[j].box.maxY);
                    double bestD2 = (jCx - refCx) * (jCx - refCx) + (jCy - refCy) * (jCy - refCy);
                    double nx = fp[j].dx, ny = fp[j].dy; const FastShape* nsh = fp[j].shape; bool mv = false;
                    int jt = fp[j].type_idx; int jNumA = (int)cache.shapes[jt].size();
                    for (int s = 0; s < 22; ++s) {
                        const FastShape* shPtr = (s < 14) ? fp[j].shape : &cache.shapes[jt][rng() % jNumA];
                        double sw = shPtr->base.box.maxX, shh = shPtr->base.box.maxY;
                        if (sw > L_next || shh > prob.W) continue;
                        double spX = 15.0 + (rng() % 150), spY = 15.0 + (rng() % 150);
                        double sx = (jCx >= refCx ? 1.0 : -1.0) * std::uniform_real_distribution<double>(0.0, spX)(rng);
                        double sy = (jCy >= refCy ? 1.0 : -1.0) * std::uniform_real_distribution<double>(0.0, spY)(rng);
                        double tx = std::max(0.0, std::min(L_next - sw, fp[j].dx + sx));
                        double ty = std::max(0.0, std::min(prob.W - shh, fp[j].dy + sy));
                        if (evalPieceEx(j, *shPtr, tx, ty, -1, nullptr) == 0.0) {
                            double d2 = (tx + 0.5 * sw - refCx) * (tx + 0.5 * sw - refCx) + (ty + 0.5 * shh - refCy) * (ty + 0.5 * shh - refCy);
                            if (d2 > bestD2 + 20.0) { bestD2 = d2; nx = tx; ny = ty; nsh = shPtr; mv = true; }
                        }
                    }
                    if (mv) {
                        grid.remove(j, fp[j].box);
                        fp[j].dx = nx; fp[j].dy = ny; fp[j].shape = nsh;
                        fp[j].box = {nx, ny, nx + nsh->base.box.maxX, ny + nsh->base.box.maxY};
                        grid.add(j, fp[j].box);
                    }
                }
            }

            int pickIdx = colList[rng() % colList.size()];
            if (rng() % 2 == 0) {
                for (int k = 0; k < 3; ++k) {
                    int cand = colList[rng() % colList.size()];
                    if (prob.types[fp[cand].type_idx].area < prob.types[fp[pickIdx].type_idx].area) pickIdx = cand;
                }
            }
            int t = fp[pickIdx].type_idx;
            double curCost = evalPieceEx(pickIdx, *fp[pickIdx].shape, fp[pickIdx].dx, fp[pickIdx].dy, -1, &tmpCols);
            if (curCost == 0.0) { recomputeAll(); continue; }

            // Compute normalized weighted repulsion vector away from overlapping pieces!
            double pCx = 0.5 * (fp[pickIdx].box.minX + fp[pickIdx].box.maxX);
            double pCy = 0.5 * (fp[pickIdx].box.minY + fp[pickIdx].box.maxY);
            double repX = 0.0, repY = 0.0;
            for (const auto& cp : tmpCols) {
                double qCx = 0.5 * (fp[cp.first].box.minX + fp[cp.first].box.maxX);
                double qCy = 0.5 * (fp[cp.first].box.minY + fp[cp.first].box.maxY);
                double vx = pCx - qCx, vy = pCy - qCy;
                double vn = std::hypot(vx, vy) + 1e-6;
                repX += (vx / vn) * cp.second;
                repY += (vy / vn) * cp.second;
            }
            double repN = std::hypot(repX, repY);
            if (repN > 1e-6) { repX /= repN; repY /= repN; }
            else { repX = -1.0; repY = 0.0; }

            double bestCost = curCost;
            double bestObj = curCost + 1e-4 * fp[pickIdx].box.maxX;
            double bx = fp[pickIdx].dx, by = fp[pickIdx].dy;
            const FastShape* bsh = fp[pickIdx].shape;

            int numA = (int)cache.shapes[t].size();
            bool didScan = (iter == 1 || (iter % 80 == 1 && M <= 450));
            if (didScan) {
                canvas.clear();
                for (int j = 0; j < M; ++j) if (j != pickIdx) canvas.stampPlaced1mm(fp[j]);
            }
            static const double REP_LENS[6] = {4.0, 10.0, 22.0, 45.0, 85.0, 130.0};
            for (int s = 0; s < 40; ++s) {
                const FastShape* shPtr = &cache.shapes[t][rng() % numA];
                if (s == 4 || s == 5 || s == 6) shPtr = fp[pickIdx].shape;
                const auto& sh = *shPtr;
                double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
                if (sw > L_next || shh > prob.W) continue;
                double tx, ty;
                if (didScan && s < 2) {
                    int st = 0;
                    if (!findBitset1mm(sh, canvas, L_next, prob.W, st, (int)std::floor(L_next - sw), 6, (s % 2 == 1), tx, ty)) continue;
                } else if (s >= 4 && s < 10) {
                    double rLen = REP_LENS[s - 4];
                    double jx = std::uniform_real_distribution<double>(-10.0, 10.0)(rng);
                    double jy = std::uniform_real_distribution<double>(-10.0, 10.0)(rng);
                    tx = std::max(0.0, std::min(L_next - sw, fp[pickIdx].dx + repX * rLen + jx));
                    ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + repY * rLen + jy));
                } else if (s < 24) {
                    double spX = 4.0 + (rng() % 48), spY = 4.0 + (rng() % 48);
                    double sx = (rng() % 2 == 0 ? 1.0 : -1.0) * spX * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    double sy = (rng() % 2 == 0 ? 1.0 : -1.0) * spY * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    tx = std::max(0.0, std::min(L_next - sw, fp[pickIdx].dx + sx));
                    ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + sy));
                } else if (s < 34) {
                    double spX = 50.0 + (rng() % 260), spY = 40.0 + (rng() % 220);
                    double sx = (rng() % 2 == 0 ? 1.0 : -1.0) * spX * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    double sy = (rng() % 2 == 0 ? 1.0 : -1.0) * spY * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    tx = std::max(0.0, std::min(L_next - sw, fp[pickIdx].dx + sx));
                    ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + sy));
                } else {
                    tx = std::uniform_real_distribution<double>(std::max(0.0, L_next - 3400.0), L_next - sw)(rng);
                    ty = std::uniform_real_distribution<double>(0.0, prob.W - shh)(rng);
                }
                double c = evalPieceEx(pickIdx, sh, tx, ty, -1, nullptr);
                double obj = c + 1e-4 * (tx + sw);
                if (obj < bestObj) {
                    bestObj = obj; bestCost = c; bx = tx; by = ty; bsh = &sh;
                    if (c == 0.0) break;
                }
            }

            // Coordinate Descent + micro-angle polish right into lowest-overlap pocket!
            if (bestCost > 0.0 && bsh && std::chrono::steady_clock::now() < stepDL) {
                double sw = bsh->base.box.maxX, shh = bsh->base.box.maxY;
                static const double CD_STEPS[4] = {14.0, 5.0, 1.8, 0.6};
                for (double stp : CD_STEPS) {
                    static const double D4[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
                    for (int d = 0; d < 4; ++d) {
                        double tx = std::max(0.0, std::min(L_next - sw, bx + D4[d][0] * stp));
                        double ty = std::max(0.0, std::min(prob.W - shh, by + D4[d][1] * stp));
                        double c = evalPieceEx(pickIdx, *bsh, tx, ty, -1, nullptr);
                        double obj = c + 1e-4 * (tx + sw);
                        if (obj < bestObj) { bestObj = obj; bestCost = c; bx = tx; by = ty; if (c == 0.0) break; }
                    }
                    if (bestCost == 0.0) break;
                }
                if (bestCost > 0.0) {
                    for (double dDeg : {-1.8, 1.8}) {
                        const FastShape* ash = getContShape(t, bsh->base.angle + dDeg * PI / 180.0);
                        if (!ash) continue;
                        double asw = ash->base.box.maxX, ashH = ash->base.box.maxY;
                        if (asw > L_next || ashH > prob.W) continue;
                        double tx = std::max(0.0, std::min(L_next - asw, bx));
                        double ty = std::max(0.0, std::min(prob.W - ashH, by));
                        double c = evalPieceEx(pickIdx, *ash, tx, ty, -1, nullptr);
                        double obj = c + 1e-4 * (tx + asw);
                        if (obj < bestObj) { bestObj = obj; bestCost = c; bx = tx; by = ty; bsh = ash; }
                    }
                }
            }

            bool accept = (bestCost < curCost - 1e-6);
            if (!accept && bestCost <= curCost + 2.2 * T) {
                double pAcc = std::exp(-(bestCost - curCost) / std::max(0.5, T));
                if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < pAcc) accept = true;
            }

            if (accept && bsh) {
                AABB oldBox = fp[pickIdx].box;
                grid.remove(pickIdx, oldBox);
                fp[pickIdx].dx = bx; fp[pickIdx].dy = by; fp[pickIdx].shape = bsh;
                fp[pickIdx].box = {bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                grid.add(pickIdx, fp[pickIdx].box);
                std::vector<int> dirty = {pickIdx};
                auto markNear = [&](const AABB& bxArea) {
                    int b0 = std::max(0, (int)std::floor((bxArea.minX - V9_GAP) / XBuckets::BUCKET_W));
                    int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((bxArea.maxX + V9_GAP) / XBuckets::BUCKET_W));
                    ++stamp;
                    for (int b = b0; b <= b1; ++b)
                        for (int j : grid.buckets[b])
                            if (seen[j] != stamp && fp[j].box.overlapsGap(bxArea, V9_GAP)) { seen[j] = stamp; dirty.push_back(j); }
                };
                markNear(oldBox); markNear(fp[pickIdx].box);
                for (int d : dirty) piecePen[d] = evalPieceEx(d, *fp[d].shape, fp[d].dx, fp[d].dy, -1, nullptr);
                colList.clear();
                for (int i = 0; i < M; ++i) if (piecePen[i] > 0.0) colList.push_back(i);
                if (colList.size() < bestStepCols) { bestStepCols = colList.size(); bestStepFP = fp; stagnate = 0; } else stagnate++;
            } else {
                stagnate++;
                for (const auto& cp : tmpCols) {
                    uint64_t pk = pairKey(pickIdx, cp.first);
                    mu[pk] = std::min(6.0, getMu(pickIdx, cp.first) + 0.7);
                }
            }

            if (stagnate == 28 && colList.size() > bestStepCols + 6 && bestStepCols < (size_t)M) {
                fp = bestStepFP;
                grid.rebuild(fp);
                recomputeAll();
                T = std::min(20.0, T + 8.0);
            }

            if (stagnate >= 12) {
                stagnate = 0; stallRound++;
                if (stallRound % 2 == 0) T = std::min(20.0, T + 6.0);
                std::vector<bool> isCol(M, false);
                for (int ci : colList) isCol[ci] = true;
                for (int i = 0; i < M; ++i) {
                    if (isCol[i]) continue;
                    const FastShape* sh = fp[i].shape;
                    double lo = std::max(0.0, fp[i].dx - 45.0), hi = fp[i].dx;
                    for (int it = 0; it < 7; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (grid.valid(*sh, mid, fp[i].dy, fp, L_next, prob.W, V9_GAP, seen, stamp, i)) hi = mid; else lo = mid;
                    }
                    double nY = fp[i].dy;
                    if (stallRound % 2 == 1) {
                        double loY = std::max(0.0, fp[i].dy - 30.0), hiY = fp[i].dy;
                        for (int it = 0; it < 6; ++it) {
                            double mid = 0.5 * (loY + hiY);
                            if (grid.valid(*sh, hi, mid, fp, L_next, prob.W, V9_GAP, seen, stamp, i)) hiY = mid; else loY = mid;
                        }
                        nY = hiY;
                    }
                    if (hi < fp[i].dx - 0.1 || nY < fp[i].dy - 0.1) {
                        grid.remove(i, fp[i].box);
                        fp[i].dx = hi; fp[i].dy = nY;
                        fp[i].box = {hi, nY, hi + sh->base.box.maxX, nY + sh->base.box.maxY};
                        grid.add(i, fp[i].box);
                    }
                }
                recomputeAll();
            }
        }

#ifdef V9_DEBUG
        std::cerr << "  [STRIP] L_next=" << L_next << " iters=" << iter << " leftCols=" << colList.size() << "\n";
#endif
        if (colList.empty()) {
            compact4(prob, cache, fp, 1, true, deadline, L_next);
            double newMx = 0.0;
            for (const auto& p : fp) newMx = std::max(newMx, p.box.maxX);
            fpBest = std::move(fp);
            L_cur = newMx;
            stepFrac = 0.26;
            failShrink = 0;
            if (L_cur <= prob.L + 1e-9) {
                reassignSetIds(prob, fpBest);
                fpOut = std::move(fpBest);
                return true;
            }
        } else {
            if (L_next > prob.L + 0.5) {
                failShrink++;
                stepFrac = std::max(0.03, stepFrac * 0.5);
                if (failShrink >= 4 && over > 65.0) break;
            } else break;
        }
    }
    return false;
}

// Vector Periodic-Block-1/2-SA
inline bool findVecBlockPos(const FastShape& shape, const std::vector<FastPlaced>& placed,
                            double L, double W, double gap, int scanMode, double& outX, double& outY) {
    double sw = shape.base.box.maxX, shh = shape.base.box.maxY;
    if (sw > L + 1e-9 || shh > W + 1e-9) return false;
    std::vector<double> candY = {0.0, W - shh};
    for (const auto& p : placed) {
        if (p.box.maxY + gap + shh <= W + 1e-9) candY.push_back(p.box.maxY + gap);
        if (p.box.minY - gap - shh >= -1e-9) candY.push_back(p.box.minY - gap - shh);
    }
    std::sort(candY.begin(), candY.end());
    std::vector<double> uY;
    for (double y : candY) {
        if (y < -1e-9 || y + shh > W + 1e-9) continue;
        if (uY.empty() || std::abs(y - uY.back()) > 0.3) uY.push_back(std::max(0.0, std::min(W - shh, y)));
    }
    double bestObj = 1e18, bestX = 0, bestY = 0; bool found = false;
    for (double y : uY) {
        std::vector<double> candX = {0.0};
        for (const auto& p : placed) {
            if (p.box.maxY < y - gap || p.box.minY > y + shh + gap) continue;
            if (p.box.maxX + gap + sw <= L + 1e-9) candX.push_back(p.box.maxX + gap);
        }
        std::sort(candX.begin(), candX.end());
        double x = -1.0;
        for (size_t k = 0; k < candX.size(); ++k) {
            if (k > 0 && std::abs(candX[k] - candX[k - 1]) < 0.25) continue;
            double cx = candX[k]; bool ok = true;
            for (const auto& p : placed) {
                AABB nb{cx, y, cx + sw, y + shh};
                if (nb.overlapsGap(p.box, gap) && !fastPolySeparated(shape, cx, y, nb, *p.shape, p.dx, p.dy, p.box, gap)) { ok = false; break; }
            }
            if (ok) {
                double lo = (k == 0) ? 0.0 : std::max(0.0, cx - 220.0), hi = cx;
                for (int it = 0; it < 11; ++it) {
                    double mid = 0.5 * (lo + hi); bool mok = true;
                    AABB mb{mid, y, mid + sw, y + shh};
                    for (const auto& p : placed) {
                        if (mb.overlapsGap(p.box, gap) && !fastPolySeparated(shape, mid, y, mb, *p.shape, p.dx, p.dy, p.box, gap)) { mok = false; break; }
                    }
                    if (mok) hi = mid; else lo = mid;
                }
                x = hi; break;
            }
        }
        if (x >= 0.0) {
            double obj = (scanMode == 0) ? (x + sw + 1e-4 * y) : (x + 0.5 * sw + 1e-4 * y);
            if (!found || obj < bestObj) { bestObj = obj; bestX = x; bestY = y; found = true; }
        }
    }
    if (found) { outX = bestX; outY = bestY; }
    return found;
}

inline double computeStepXVec(const std::vector<FastPlaced>& block, double gap) {
    double maxX = 0.0, minX = 1e18;
    for (const auto& p : block) { maxX = std::max(maxX, p.box.maxX); minX = std::min(minX, p.box.minX); }
    double hi = maxX - minX + gap + 2.0;
    auto blockValidAt = [&](double shiftX) {
        double widthBound = maxX - minX + gap + 1.0;
        for (int k = 1; k * shiftX <= widthBound; ++k) {
            double sx = k * shiftX;
            for (size_t i = 0; i < block.size(); ++i) {
                const auto& a = block[i];
                for (size_t j = 0; j < block.size(); ++j) {
                    const auto& b = block[j];
                    if (a.box.maxY < b.box.minY - gap || a.box.minY > b.box.maxY + gap) continue;
                    AABB bS{b.box.minX + sx, b.box.minY, b.box.maxX + sx, b.box.maxY};
                    if (a.box.overlapsGap(bS, gap) &&
                        !fastPolySeparated(*a.shape, a.dx, a.dy, a.box, *b.shape, b.dx + sx, b.dy, bS, gap))
                        return false;
                }
            }
        }
        return true;
    };
    double cur = hi;
    double step = 16.0;
    while (cur - step >= 1.0 && blockValidAt(cur - step)) cur -= step;
    double lo = std::max(1.0, cur - step), r = cur;
    for (int it = 0; it < 10; ++it) {
        double mid = 0.5 * (lo + r);
        if (blockValidAt(mid)) r = mid; else lo = mid;
    }
    return std::max(1.0, r);
}

inline std::vector<FastPlaced> tileBlockVec(const Problem& prob, const FastCache& cache,
                                            const std::vector<FastPlaced>& block,
                                            int setsInBlock, double stepX) {
    std::vector<FastPlaced> placed;
    if (block.empty()) return placed;
    double blockMaxX = 0.0;
    for (const auto& p : block) blockMaxX = std::max(blockMaxX, p.box.maxX);
    double curShiftX = 0.0; int curSetOffset = 0;
    while (curShiftX + blockMaxX <= prob.L + 1e-9) {
        for (const auto& p : block) {
            placed.push_back({curSetOffset + p.set_id, p.type_idx, p.dx + curShiftX, p.dy, p.shape,
                              {p.box.minX + curShiftX, p.box.minY, p.box.maxX + curShiftX, p.box.maxY}});
        }
        curSetOffset += setsInBlock; curShiftX += stepX;
    }
    if (curShiftX + blockMaxX > prob.L - 5.0 && !placed.empty()) {
        double tailMinX = std::max(0.0, curShiftX - 250.0);
        double safeFloor = (tailMinX > 0.0) ? (tailMinX + V9_GAP) : 0.0;
        std::vector<FastPlaced> tail;
        for (const auto& p : placed) if (p.box.maxX + V9_GAP >= tailMinX) tail.push_back(p);
        double maxTx = 0;
        for (const auto& p : tail) maxTx = std::max(maxTx, p.box.maxX);
        double tailShift = std::max(safeFloor, maxTx + V9_GAP);
        for (int extra = 0; extra < 2; ++extra) {
            std::vector<FastPlaced> cand;
            int ns = curSetOffset + 1;
            for (const auto& p : block) {
                if (p.set_id != 1) continue;
                double minSX = tailShift;
                double bx = 0, by = 0; int ba = -1; double bsc = 1e18;
                for (size_t a = 0; a < std::min<size_t>(12, cache.shapes[p.type_idx].size()); ++a) {
                    const auto& sh = cache.shapes[p.type_idx][a];
                    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
                    if (shh > prob.W + 1e-9) continue;
                    std::vector<double> cY = {0.0, prob.W - shh};
                    for (const auto& tp : tail) {
                        if (tp.box.maxY + V9_GAP + shh <= prob.W + 1e-9) cY.push_back(tp.box.maxY + V9_GAP);
                        if (tp.box.minY - V9_GAP - shh >= -1e-9) cY.push_back(tp.box.minY - V9_GAP - shh);
                    }
                    for (double y : cY) {
                        double x0 = std::max(safeFloor, minSX - 200.0);
                        double x = -1.0;
                        for (double cx : {x0, std::max(x0, maxTx + V9_GAP)}) {
                            if (cx + sw > prob.L + 1e-9) continue;
                            bool ok = true;
                            AABB mb{cx, y, cx + sw, y + shh};
                            for (const auto& tp : tail) {
                                if (mb.overlapsGap(tp.box, V9_GAP) && !fastPolySeparated(sh, cx, y, mb, *tp.shape, tp.dx, tp.dy, tp.box, V9_GAP)) { ok = false; break; }
                            }
                            if (ok) {
                                double lo = std::max(safeFloor, cx - 180.0), hi = cx;
                                for (int it = 0; it < 9; ++it) {
                                    double mid = 0.5 * (lo + hi); bool mok = true;
                                    AABB nb{mid, y, mid + sw, y + shh};
                                    for (const auto& tp : tail) {
                                        if (nb.overlapsGap(tp.box, V9_GAP) && !fastPolySeparated(sh, mid, y, nb, *tp.shape, tp.dx, tp.dy, tp.box, V9_GAP)) { mok = false; break; }
                                    }
                                    if (mok) hi = mid; else lo = mid;
                                }
                                x = hi; break;
                            }
                        }
                        if (x >= 0.0 && x + sw < bsc) { bsc = x + sw; bx = x; by = y; ba = (int)a; }
                    }
                }
                if (ba < 0) { cand.clear(); break; }
                const auto& sh = cache.shapes[p.type_idx][ba];
                FastPlaced np{ns, p.type_idx, bx, by, &sh, {bx, by, bx + sh.base.box.maxX, by + sh.base.box.maxY}};
                cand.push_back(np); tail.push_back(np);
            }
            if (cand.empty()) break;
            for (auto& np : cand) placed.push_back(np);
            curSetOffset++;
            maxTx = 0; for (const auto& p : tail) maxTx = std::max(maxTx, p.box.maxX);
        }
    }
    return placed;
}

inline std::vector<PlacedPiece> toPlacedPieces(const std::vector<FastPlaced>& fp) {
    std::vector<PlacedPiece> res;
    res.reserve(fp.size());
    for (const auto& p : fp)
        res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape->base.angle, &p.shape->base, p.box});
    return res;
}

inline void writeSolutionJson(const Problem& prob, const std::vector<PlacedPiece>& placed,
                              const std::string& outPath) {
    std::ofstream ofs(outPath);
    ofs << "{\"placements\":[\n";
    ofs << std::fixed << std::setprecision(10);
    for (size_t i = 0; i < placed.size(); ++i) {
        const auto& p = placed[i];
        const auto& pt = prob.types[p.type_idx];
        ofs << "  {\"set_id\":" << p.set_id << ",\"piece_id\":\"" << pt.id << "\",";
        if (pt.isCircle) {
            double r_out = pt.radius / std::cos(PI / 32);
            ofs << "\"center\":[" << (p.dx + r_out) << "," << (p.dy + r_out) << "]}";
        } else {
            ofs << "\"vertices\":[";
            auto verts = p.worldVerts();
            for (size_t v = 0; v < verts.size(); ++v) {
                ofs << "[" << verts[v].x << "," << verts[v].y << "]";
                if (v + 1 < verts.size()) ofs << ",";
            }
            ofs << "]}";
        }
        if (i + 1 < placed.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "]}\n";
}

// =========================================================================
// V11 POOLED COLUMN / HORIZ / SANDWICH / SKYLINE + EVO ENGINES
// (Adapted from SOTA colfit_ortho_bot, colbest, grouped, sandwich, skyline)
// =========================================================================
struct OrientOpt {
    int typeIdx;
    int angIdx;
    const FastShape* sh;
    double w, h, area, density;
    bool isClean;
};

inline std::vector<OrientOpt> buildOrientPool(const Problem& prob, const FastCache& cache, bool fineMode) {
    std::vector<OrientOpt> opts;
    for (int t = 0; t < (int)prob.types.size(); ++t) {
        double ar = prob.types[t].area;
        double cleanAngs[16];
        int nc = 0;
        for (const auto& fs : cache.shapes[t]) {
            if (fs.isCleanAngle && nc < 16) cleanAngs[nc++] = fs.base.angle;
        }
        for (int a = 0; a < (int)cache.shapes[t].size(); ++a) {
            const auto& fs = cache.shapes[t][a];
            bool keep = fs.isCleanAngle;
            if (!keep && fineMode) {
                for (int c = 0; c < nc; ++c) {
                    double d = std::abs(fs.base.angle - cleanAngs[c]);
                    if (d > PI) d = 2.0 * PI - d;
                    if (d <= 0.065) { keep = true; break; }
                }
            }
            if (!keep) continue;
            double w = fs.base.box.maxX, h = fs.base.box.maxY;
            if (w > prob.L - 1.0 || h > prob.W - 1.0) continue;
            opts.push_back({t, a, &fs, w, h, ar, ar / std::max(1.0, w * h), fs.isCleanAngle});
        }
    }
    return opts;
}

inline void updateSkyX(std::vector<double>& skyX, const FastShape& sh, double dx, double dy, int Wint) {
    double rx = dx + sh.base.box.maxX;
    int y0 = std::max(0, (int)std::floor(dy + 0.05));
    int y1 = std::min(Wint - 1, (int)std::floor(dy + sh.base.box.maxY - 0.05));
    for (int yy = y0; yy <= y1; ++yy) {
        if (rx > skyX[yy]) skyX[yy] = rx;
    }
}

inline bool findSkyLeftExact(const FastShape& sh, double y, double minAllowX, double useL, double W,
                             const std::vector<FastPlaced>& placed, const XBuckets& grid,
                             const std::vector<double>& skyX, std::vector<int>& seen, int& stamp,
                             double& outX, bool allowDeepSlide = true) {
    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
    if (sw > useL + 1e-9 || shh > W + 1e-9) return false;
    if (y < -1e-9 || y + shh > W + 1e-9) return false;
    y = std::max(0.0, std::min(W - shh, y));
    int Wint = (int)skyX.size();
    int y0 = std::max(0, (int)std::ceil(y));
    int y1 = std::min(Wint - 1, (int)std::floor(y + shh));
    double xSky = 0.0;
    for (int yy = y0; yy <= y1; ++yy) xSky = std::max(xSky, skyX[yy]);
    double xTry = std::max(minAllowX, (xSky > 0.0) ? (xSky + V9_GAP) : 0.0);
    if (xTry + sw > useL + 1e-9) {
        xTry = useL - sw;
        if (xTry < minAllowX - 1e-9) return false;
    }
    if (!grid.valid(sh, xTry, y, placed, useL, W, V9_GAP, seen, stamp)) {
        bool ok = false;
        for (int step = 1; step <= 10; ++step) {
            double nx = xTry + step * 5.0;
            if (nx + sw > useL + 1e-9) break;
            if (grid.valid(sh, nx, y, placed, useL, W, V9_GAP, seen, stamp)) { xTry = nx; ok = true; break; }
        }
        if (!ok) return false;
    }
    double cur = xTry;
    if (allowDeepSlide) {
        double slideLim = std::max(minAllowX, xTry - std::min(sw * 0.72, 185.0));
        while (cur - 6.0 >= slideLim && grid.valid(sh, cur - 6.0, y, placed, useL, W, V9_GAP, seen, stamp)) {
            cur -= 6.0;
        }
        double lo = std::max(slideLim, cur - 6.0), hi = cur;
        for (int it = 0; it < 9; ++it) {
            double mid = 0.5 * (lo + hi);
            if (grid.valid(sh, mid, y, placed, useL, W, V9_GAP, seen, stamp)) hi = mid; else lo = mid;
        }
        cur = hi;
    }
    outX = cur;
    return (outX >= -1e-9 && outX + sw <= useL + 1e-9);
}

inline bool packPooledResidualTopoff(const Problem& prob, const FastCache& cache,
                                     std::vector<FastPlaced>& placed, std::vector<int>& rem,
                                     int& totalRem, double useL,
                                     std::chrono::steady_clock::time_point dl) {
    if (totalRem <= 0) return true;
    int capRem = std::min(10, std::max(4, prob.totalPiecesPerSet));
    if (totalRem > capRem || std::chrono::steady_clock::now() >= dl) return false;

    compact4(prob, cache, placed, 1, false, dl, useL);
    BitCanvas1mm canvas((int)std::ceil(useL) + 72);
    XBuckets grid;
    grid.rebuild(placed);
    std::vector<int> seen(placed.size() + totalRem + 50, 0);
    int stamp = 0;
    for (const auto& p : placed) canvas.stampCoreScanline(*p.shape, p.dx, p.dy);

    std::vector<int> leftList;
    for (int t = 0; t < (int)prob.types.size(); ++t)
        for (int q = 0; q < rem[t]; ++q) leftList.push_back(t);
    std::sort(leftList.begin(), leftList.end(), [&](int a, int b) {
        return prob.types[a].area > prob.types[b].area;
    });

    for (int t : leftList) {
        if (std::chrono::steady_clock::now() >= dl) return false;
        double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
        int blim = (int)std::ceil(useL);
        for (size_t a = 0; a < std::min<size_t>(28, cache.shapes[t].size()); ++a) {
            const auto& sh = cache.shapes[t][a];
            double tx, ty; int st0 = 0;
            if (findSubMmPosFast(sh, canvas, placed, grid, seen, stamp, useL, prob.W, st0, blim, dl, tx, ty)) {
                double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, 3, false);
                if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min((int)std::ceil(useL), (int)std::ceil(bsc) + 2); }
            }
        }
        if (!bsh) return false;
        int pid = (int)placed.size();
        AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
        placed.push_back({1, t, bx, by, bsh, wb});
        grid.add(pid, wb);
        canvas.stampCoreScanline(*bsh, bx, by);
        rem[t]--; totalRem--;
    }
    return (totalRem == 0);
}

// V11 Pooled Dynamic Column-Fit & Skyline-Column Strip Engine
// Combines cross-type & same-type concave interlocking Pairs with Ortho/Free Singles on BitCanvas1mm + lazy invalidation + compact4!
struct PooledChoiceV11 {
    bool isPair = false;
    int tA = -1, tB = -1;
    double area = 0.0;
    double pairDensity = 0.0;
    std::vector<MetaVariant> vars;
};

inline std::vector<PooledChoiceV11> buildPooledChoicesV11(const Problem& prob, FastCache& cache, bool allowPairs,
                                                          bool cleanSinglesOnly, int maxSingleAng, int maxPairs) {
    std::vector<PooledChoiceV11> pool;
    int T = (int)prob.types.size();

    if (allowPairs) {
        std::vector<RawPairCandidate> cands;
        double maxA = 0.0;
        for (int t = 0; t < T; ++t) maxA = std::max(maxA, prob.types[t].area);
        for (int tA = 0; tA < T; ++tA) {
            if (prob.types[tA].area < 0.08 * maxA) continue;
            for (int tB = tA; tB < T; ++tB) {
                if (prob.types[tB].area < 0.05 * maxA) continue;
                auto rc = findTightestPair(prob, cache, tA, tB, 0, prob.W);
                if (rc.score > 0.50) cands.push_back(rc);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const RawPairCandidate& a, const RawPairCandidate& b) {
            return a.score > b.score;
        });
        for (int i = 0; i < std::min(maxPairs, (int)cands.size()); ++i) {
            const auto& rc = cands[i];
            MetaItem mi = makeMetaFromPair(prob, cache, rc, prob.L * 1.25, prob.W);
            if (mi.vars.empty()) continue;
            PooledChoiceV11 pc;
            pc.isPair = true;
            pc.tA = rc.tA;
            pc.tB = rc.tB;
            pc.area = mi.totalArea;
            pc.pairDensity = rc.score;
            pc.vars = std::move(mi.vars);
            pool.push_back(std::move(pc));
        }
    }

    for (int t = 0; t < T; ++t) {
        PooledChoiceV11 pc;
        pc.isPair = false;
        pc.tA = t;
        pc.tB = -1;
        pc.area = prob.types[t].area;
        int lim = std::min<int>(maxSingleAng, (int)cache.shapes[t].size());
        for (int a = 0; a < lim; ++a) {
            const auto& sh = cache.shapes[t][a];
            if (cleanSinglesOnly && !sh.isCleanAngle) continue;
            pc.vars.push_back(buildMetaVariantFromSubs({{t, 0, &sh, 0.0, 0.0}}, sh.isCleanAngle));
        }
        if (pc.vars.empty() && !cache.shapes[t].empty()) {
            const auto& sh = cache.shapes[t][0];
            pc.vars.push_back(buildMetaVariantFromSubs({{t, 0, &sh, 0.0, 0.0}}, sh.isCleanAngle));
        }
        if (!pc.vars.empty()) pool.push_back(std::move(pc));
    }
    return pool;
}

inline bool findMetaVariantBit1mmV11(const MetaVariant& mv, BitCanvas1mm& canvas,
                                     double L, double W, int& monoGx, int maxGxLimit,
                                     int stepScan, bool topDown, double& fx, double& fy) {
    if (mv.w > L + 1e-9 || mv.h > W + 1e-9) return false;
    int maxGx = std::min(maxGxLimit, (int)std::floor(L - mv.w));
    int maxGy = (int)std::floor(W - mv.h);
    if (maxGx < monoGx || maxGy < 0) return false;

    for (int gx = monoGx; gx <= maxGx; gx += stepScan) {
        if (canvas.rangeFreeCells(gx, gx + mv.pw) < mv.ones1mm) continue;
        if (!topDown) {
            for (int gy = 0; gy <= maxGy; gy += stepScan) {
                if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx, gy)) {
                    int bgx = gx, bgy = gy;
                    if (stepScan > 1) {
                        for (int rx = std::max(monoGx, gx - stepScan + 1); rx < gx; ++rx) {
                            if (canvas.rangeFreeCells(rx, rx + mv.pw) < mv.ones1mm) continue;
                            for (int ry = 0; ry <= maxGy; ++ry) {
                                if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, rx, ry)) { bgx = rx; bgy = ry; goto fmv_dn11; }
                            }
                        }
                        fmv_dn11:;
                        while (bgy > 0 && !canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, bgx, bgy - 1)) bgy--;
                    }
                    monoGx = (stepScan == 1) ? bgx : std::max(monoGx, bgx - stepScan + 1);
                    fx = bgx; fy = bgy;
                    return true;
                }
            }
        } else {
            for (int gy = maxGy; gy >= 0; gy -= stepScan) {
                if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, gx, gy)) {
                    int bgx = gx, bgy = gy;
                    if (stepScan > 1) {
                        for (int rx = std::max(monoGx, gx - stepScan + 1); rx < gx; ++rx) {
                            if (canvas.rangeFreeCells(rx, rx + mv.pw) < mv.ones1mm) continue;
                            for (int ry = maxGy; ry >= 0; --ry) {
                                if (!canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, rx, ry)) { bgx = rx; bgy = ry; goto fmv_up11; }
                            }
                        }
                        fmv_up11:;
                        while (bgy < maxGy && !canvas.collidesMask(mv.rows1mm, mv.sample1mm, mv.nw, bgx, bgy + 1)) bgy++;
                    }
                    monoGx = (stepScan == 1) ? bgx : std::max(monoGx, bgx - stepScan + 1);
                    fx = bgx; fy = bgy;
                    return true;
                }
            }
        }
    }
    monoGx = (stepScan == 1) ? (maxGx + 1) : std::max(monoGx, maxGx - stepScan + 1);
    return false;
}

// Modes: 0=Cross0/colfit_ortho_bot, 1=colbest_ortho_bot, 2=colfit_cross_ortho_bot, 3=Cross3, 4=Cross4(SkylineColFit)
inline bool packCrossDynColFitV11(const Problem& prob, const FastCache& cache, int targetN,
                                  const std::vector<PooledChoiceV11>& pool,
                                  int mode, double useL, const std::vector<double>& typeWeights,
                                  std::chrono::steady_clock::time_point dl,
                                  std::vector<FastPlaced>& placedOut, double& outMaxX) {
    placedOut.clear();
    outMaxX = 0.0;
    if (targetN <= 0 || pool.empty()) return false;
    int gwLimit = (int)std::ceil(useL) + 4;
    BitCanvas1mm canvas(gwLimit + 72);

    int T = (int)prob.types.size();
    int P = (int)pool.size();
    std::vector<int> rem(T, 0);
    int totalRem = 0;
    double maxArea = 0.0;
    for (int t = 0; t < T; ++t) {
        rem[t] = targetN * prob.types[t].quantity;
        totalRem += rem[t];
        maxArea = std::max(maxArea, prob.types[t].area);
    }
    int totalOrig = std::max(1, totalRem);
    placedOut.reserve(totalRem);

    std::vector<std::vector<int>> startGx(P);
    for (int p = 0; p < P; ++p) startGx[p].assign(pool[p].vars.size(), 0);

    struct CachedBest {
        bool valid = false;
        bool hasPos = false;
        int limTested = -1;
        double bx = 0, by = 0, sc = 1e18;
        const MetaVariant* mv = nullptr;
        AABB box{0,0,0,0};
    };
    std::vector<CachedBest> cbest(P);

    int colLimit = 0;
    double curMaxX = 0.0;
    bool didMidCompact = false;

    int stepScan = (mode == 1) ? 2 : 3;
    int om = (mode == 1) ? 0 : ((mode == 4) ? 2 : 3);
    double quotaPow = (mode == 2) ? 0.35 : ((mode == 4) ? 0.55 : 0.70);

    auto canUseChoice = [&](int p) -> bool {
        const auto& pc = pool[p];
        if (!pc.isPair) return rem[pc.tA] > 0;
        if (pc.tA == pc.tB) return rem[pc.tA] >= 2;
        return rem[pc.tA] > 0 && rem[pc.tB] > 0;
    };

    auto openNextColumn = [&](int prevFailLim) -> bool {
        if (mode == 4) {
            if (prevFailLim > 0) return false;
            colLimit = gwLimit;
            for (auto& cb : cbest) cb.valid = false;
            return true;
        }
        int minColStart = (prevFailLim > 0) ? std::max(0, (int)std::floor(curMaxX) - 80) : 0;
        int bestCW = 0;
        double bestKey = -1e18;
        for (int p = 0; p < P; ++p) {
            if (!canUseChoice(p)) continue;
            const auto& pc = pool[p];
            if (!pc.isPair && pc.area < 0.20 * maxArea && totalRem > 8) continue;
            for (const auto& mv : pc.vars) {
                if (minColStart + mv.w > gwLimit + 1e-6) continue;
                int kVert = (int)std::floor((prob.W + 1.0) / (mv.h + 1.0));
                double vertWaste = (kVert > 0) ? (prob.W - kVert * mv.h) : prob.W;
                double key = (pc.isPair ? 1.30 : 1.0) * pc.area * (1.0 - 0.15 * (vertWaste / prob.W));
                if (mode == 1) key += 0.2 * pc.area - 2.0 * mv.w;
                if (key > bestKey) { bestKey = key; bestCW = (int)std::ceil(mv.w); }
            }
        }
        if (bestCW <= 0) bestCW = 180;
        int nextLim = std::max(prevFailLim + std::max(60, bestCW / 2), (int)std::floor(curMaxX) + bestCW + 8);
        if (prevFailLim <= 0) nextLim = std::min(gwLimit, bestCW + 12);
        else nextLim = std::min(gwLimit, std::max(prevFailLim + 64, nextLim));
        if (nextLim <= prevFailLim) return false;
        colLimit = nextLim;
        for (auto& cb : cbest) cb.valid = false;
        return true;
    };

    if (!openNextColumn(0)) return false;

    while (totalRem > 0 && std::chrono::steady_clock::now() < dl) {
        double avgRemRatio = (double)totalRem / (double)totalOrig;
        int bestP = -1;
        double bestGlobalScore = -1e18;

        for (int p = 0; p < P; ++p) {
            if (!canUseChoice(p)) continue;
            const auto& pc = pool[p];
            if (!cbest[p].valid || cbest[p].limTested != colLimit) {
                cbest[p].valid = true;
                cbest[p].hasPos = false;
                cbest[p].limTested = colLimit;
                double bsc = 1e18, bx = 0, by = 0;
                const MetaVariant* bmv = nullptr;
                int blim = colLimit;

                for (size_t v = 0; v < pc.vars.size(); ++v) {
                    const auto& mv = pc.vars[v];
                    if (mv.w > (double)colLimit + 1e-6) continue;
                    int st = startGx[p][v];
                    int curBlim = std::min(blim, (int)std::floor((double)colLimit - mv.w));
                    if (st > curBlim) continue;
                    double tx, ty;
                    bool hitFullLim = (blim >= colLimit);
                    if (findMetaVariantBit1mmV11(mv, canvas, (double)colLimit, prob.W, st, blim, stepScan, false, tx, ty)) {
                        startGx[p][v] = std::max(startGx[p][v], std::max(0, (int)tx - stepScan));
                        double sc = evalBitObj(tx, ty, mv.w, mv.h, prob.W, om, false);
                        if (sc < bsc) {
                            bsc = sc; bx = tx; by = ty; bmv = &mv;
                            blim = std::min(colLimit, (int)std::ceil(bsc) + 2);
                        }
                    } else if (hitFullLim) {
                        startGx[p][v] = std::max(startGx[p][v], st);
                    }
                }
                if (bmv) {
                    cbest[p].hasPos = true;
                    cbest[p].bx = bx; cbest[p].by = by; cbest[p].mv = bmv; cbest[p].sc = bsc;
                    cbest[p].box = {bx, by, bx + bmv->w, by + bmv->h};
                }
            }
            if (!cbest[p].hasPos) continue;

            const auto& cb = cbest[p];
            double rx = cb.box.maxX;
            double wt = pc.isPair ? 0.5 * ((typeWeights.empty() ? 1.0 : typeWeights[pc.tA]) + (typeWeights.empty() ? 1.0 : typeWeights[pc.tB]))
                                  : (typeWeights.empty() ? 1.0 : typeWeights[pc.tA]);
            double rA = (double)rem[pc.tA] / std::max(1, targetN * prob.types[pc.tA].quantity);
            double r = pc.isPair ? std::min(rA, (double)rem[pc.tB] / std::max(1, targetN * prob.types[pc.tB].quantity)) : rA;
            double qFactor = std::min(1.6, (1.0 - quotaPow) + quotaPow * (r / std::max(0.05, avgRemRatio)));

            double rightOver = std::max(0.0, rx - curMaxX);
            double alignBonus = (rx <= curMaxX + 2.0) ? 2500.0 : (1200.0 - 20.0 * rightOver);
            if (mode == 2 && (pc.isPair || pc.area >= 0.30 * maxArea) && cb.bx <= curMaxX + 30.0) alignBonus += 1500.0;
            double pairBoost = pc.isPair ? (1.15 + 0.35 * pc.pairDensity) : 1.0;

            double score = (pc.area * 0.12 * wt * qFactor * pairBoost) + alignBonus - 28.0 * cb.bx - 22.0 * rx - 0.5 * cb.by;
            if (score > bestGlobalScore) { bestGlobalScore = score; bestP = p; }
        }

        if (bestP < 0) {
            if (colLimit < gwLimit) {
                if (!openNextColumn(colLimit)) break;
                continue;
            }
            if (!didMidCompact && placedOut.size() >= 10 && totalRem <= std::max(12, prob.totalPiecesPerSet + 6)) {
                didMidCompact = true;
                compact4(prob, cache, placedOut, 1, false, dl, useL);
                canvas.clear();
                for (const auto& p : placedOut) canvas.stampPlaced1mm(p);
                for (auto& v : startGx) std::fill(v.begin(), v.end(), 0);
                for (auto& cb : cbest) cb.valid = false;
                curMaxX = 0.0;
                for (const auto& p : placedOut) curMaxX = std::max(curMaxX, p.box.maxX);
                continue;
            }
            break;
        }

        const auto& win = cbest[bestP];
        AABB placedBox{1e18, 1e18, -1e18, -1e18};
        for (const auto& s : win.mv->subs) {
            double sx = win.bx + s.relX, sy = win.by + s.relY;
            AABB sb{sx, sy, sx + s.shape->base.box.maxX, sy + s.shape->base.box.maxY};
            placedOut.push_back({1, s.typeIdx, sx, sy, s.shape, sb});
            canvas.stampPlaced1mm(placedOut.back());
            placedBox.minX = std::min(placedBox.minX, sb.minX);
            placedBox.minY = std::min(placedBox.minY, sb.minY);
            placedBox.maxX = std::max(placedBox.maxX, sb.maxX);
            placedBox.maxY = std::max(placedBox.maxY, sb.maxY);
            rem[s.typeIdx]--;
            totalRem--;
        }
        curMaxX = std::max(curMaxX, placedBox.maxX);

        cbest[bestP].valid = false;
        for (int p = 0; p < P; ++p) {
            if (cbest[p].valid && cbest[p].hasPos && cbest[p].box.overlapsGap(placedBox, 3.0)) {
                cbest[p].valid = false;
            }
        }
    }

    if (totalRem > 0) return false;
    compact4(prob, cache, placedOut, 1, (mode == 3), dl, useL);
    outMaxX = 0.0;
    for (const auto& p : placedOut) outMaxX = std::max(outMaxX, p.box.maxX);
    if (outMaxX > useL + 1e-6) return false;
    reassignSetIds(prob, placedOut);
    return true;
}

// Mode: 0=grouped_horiz_ortho_bot, 1=grouped_lock_horiz_bot, 2=colfit_horiz_bot, 3=grouped_topoff_ortho_wall
inline bool packHorizLanesV11(const Problem& prob, const FastCache& cache, int targetN, int mode,
                              double useL, const std::vector<double>& typeWeights,
                              std::chrono::steady_clock::time_point dl,
                              std::vector<FastPlaced>& placedOut, double& outMaxX) {
    placedOut.clear();
    outMaxX = 0.0;
    if (targetN <= 0) return false;
    auto opts = buildOrientPool(prob, cache, false);
    if (opts.empty()) return false;

    std::vector<int> rem(prob.types.size(), 0);
    int totalRem = 0;
    for (size_t t = 0; t < prob.types.size(); ++t) {
        rem[t] = targetN * prob.types[t].quantity;
        totalRem += rem[t];
    }
    placedOut.reserve(totalRem);
    XBuckets grid;
    std::vector<int> seen(totalRem + 64, 0);
    int stamp = 0;

    if (mode != 2) {
        // Grouped horizontal lanes: pack identical types in flush horizontal rows (with 180-deg lock)!
        struct Lane { double y0, y1, curX; bool topAlign; };
        std::vector<Lane> lanes;
        double botY = 0.0, topY = prob.W;
        bool altWall = (mode == 3);

        std::vector<int> ord(prob.types.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            double wa = prob.types[a].area * (typeWeights.empty() ? 1.0 : typeWeights[a]);
            double wb = prob.types[b].area * (typeWeights.empty() ? 1.0 : typeWeights[b]);
            return wa > wb;
        });

        for (int t : ord) {
            if (std::chrono::steady_clock::now() >= dl) break;
            if (rem[t] <= 0) continue;

            // Find best clean orientation pair (a0, a180) for horizontal chaining
            std::vector<int> tOpts;
            for (int oi = 0; oi < (int)opts.size(); ++oi) if (opts[oi].typeIdx == t) tOpts.push_back(oi);
            if (tOpts.empty()) continue;
            std::sort(tOpts.begin(), tOpts.end(), [&](int a, int b) { return opts[a].h < opts[b].h; });

            while (rem[t] > 0 && std::chrono::steady_clock::now() < dl) {
                int bestLane = -1, bestOi = -1;
                double bestSc = -1e18;
                for (int li = 0; li < (int)lanes.size(); ++li) {
                    double lh = lanes[li].y1 - lanes[li].y0;
                    for (int oi : tOpts) {
                        if (opts[oi].h > lh + 1e-9 || lanes[li].curX + opts[oi].w > useL + 1e-9) continue;
                        double slack = lh - opts[oi].h;
                        double sc = opts[oi].density * 100.0 - 0.15 * slack - 0.02 * lanes[li].curX;
                        if (sc > bestSc) { bestSc = sc; bestLane = li; bestOi = oi; }
                    }
                }
                if (bestLane < 0) {
                    // Open new lane using tallest/densest orientation fitting remaining [botY..topY]
                    double avail = topY - botY;
                    int newOi = -1;
                    double bNewSc = -1e18;
                    for (int oi : tOpts) {
                        if (opts[oi].h > avail + 1e-9 || opts[oi].w > useL + 1e-9) continue;
                        double sc = opts[oi].density * 100.0 + ((mode == 1) ? 0.02 * opts[oi].h : 0.0);
                        if (sc > bNewSc) { bNewSc = sc; newOi = oi; }
                    }
                    if (newOi < 0) break;
                    double lh = opts[newOi].h;
                    bool onTop = altWall && (lanes.size() % 2 == 1);
                    if (!onTop) {
                        lanes.push_back({botY, botY + lh, 0.0, false});
                        botY += lh + V9_GAP;
                    } else {
                        lanes.push_back({topY - lh, topY, 0.0, true});
                        topY -= (lh + V9_GAP);
                    }
                    bestLane = (int)lanes.size() - 1;
                    bestOi = newOi;
                }

                // Pack consecutive copies of type t (alternating with 180-deg partner if lock mode) in bestLane!
                Lane& ln = lanes[bestLane];
                int partnerOi = bestOi;
                if (mode == 1) {
                    double targetAng = opts[bestOi].sh->base.angle + PI;
                    while (targetAng >= 2.0 * PI) targetAng -= 2.0 * PI;
                    double bestD = 1e9;
                    for (int oi : tOpts) {
                        if (opts[oi].h > (ln.y1 - ln.y0) + 1e-9) continue;
                        double d = std::abs(opts[oi].sh->base.angle - targetAng);
                        if (d > PI) d = 2.0 * PI - d;
                        if (d < bestD) { bestD = d; partnerOi = oi; }
                    }
                }
                int flipCnt = 0;
                bool placedAny = false;
                while (rem[t] > 0) {
                    int useOi = ((flipCnt++ % 2) == 0) ? bestOi : partnerOi;
                    const auto& op = opts[useOi];
                    double py = ln.topAlign ? (ln.y1 - op.h) : ln.y0;
                    double px = (ln.curX > 0.0) ? (ln.curX + V9_GAP) : 0.0;
                    if (px + op.w > useL + 1e-9) break;
                    if (!grid.valid(*op.sh, px, py, placedOut, useL, prob.W, V9_GAP, seen, stamp)) {
                        double nx = px; bool ok = false;
                        for (int s = 1; s <= 12; ++s) {
                            if (px + s * 4.0 + op.w > useL + 1e-9) break;
                            if (grid.valid(*op.sh, px + s * 4.0, py, placedOut, useL, prob.W, V9_GAP, seen, stamp)) { nx = px + s * 4.0; ok = true; break; }
                        }
                        if (!ok) break;
                        px = nx;
                    }
                    double lo = std::max(0.0, px - std::min(op.w * 0.65, 160.0)), hi = px;
                    for (int it = 0; it < 9; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (grid.valid(*op.sh, mid, py, placedOut, useL, prob.W, V9_GAP, seen, stamp)) hi = mid; else lo = mid;
                    }
                    px = hi;
                    exactContactSlide(*op.sh, px, py, placedOut, grid, useL, prob.W, seen, stamp, ln.topAlign);
                    int pid = (int)placedOut.size();
                    AABB wb{px, py, px + op.w, py + op.h};
                    placedOut.push_back({1, t, px, py, op.sh, wb});
                    grid.add(pid, wb);
                    ln.curX = std::max(ln.curX, wb.maxX);
                    rem[t]--; totalRem--;
                    placedAny = true;
                }
                if (!placedAny) break;
            }
        }
    } else {
        // Pure colfit_horiz_bot: allocate horizontal shelves along y=0..W and fill end-to-end with height-matching pooled pieces!
        double yCur = 0.0;
        while (totalRem > 0 && yCur < prob.W - 2.0 && std::chrono::steady_clock::now() < dl) {
            double remW = prob.W - yCur;
            int ancOi = -1; double bestAnc = -1e18;
            for (int oi = 0; oi < (int)opts.size(); ++oi) {
                if (rem[opts[oi].typeIdx] <= 0 || opts[oi].h > remW + 1e-9) continue;
                double wt = typeWeights.empty() ? 1.0 : typeWeights[opts[oi].typeIdx];
                double sc = opts[oi].area * wt;
                if (remW <= 550.0 && opts[oi].h >= 0.7 * remW) sc *= 1.5;
                if (sc > bestAnc) { bestAnc = sc; ancOi = oi; }
            }
            if (ancOi < 0) break;
            double laneH = opts[ancOi].h;
            double curX = 0.0;
            bool anyInLane = false;
            while (totalRem > 0 && curX < useL - 2.0) {
                int bestOi = -1; double bestSc = -1e18; double bx = 0.0;
                for (int oi = 0; oi < (int)opts.size(); ++oi) {
                    const auto& op = opts[oi];
                    if (rem[op.typeIdx] <= 0 || op.h > laneH + 1e-9) continue;
                    double px = (curX > 0.0) ? (curX + V9_GAP) : 0.0;
                    if (px + op.w > useL + 1e-9) continue;
                    double lo = std::max(0.0, px - std::min(op.w * 0.6, 140.0)), hi = px;
                    if (!grid.valid(*op.sh, hi, yCur, placedOut, useL, prob.W, V9_GAP, seen, stamp)) continue;
                    for (int it = 0; it < 8; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (grid.valid(*op.sh, mid, yCur, placedOut, useL, prob.W, V9_GAP, seen, stamp)) hi = mid; else lo = mid;
                    }
                    double slackH = laneH - op.h;
                    double wt = typeWeights.empty() ? 1.0 : typeWeights[op.typeIdx];
                    double sc = op.density * 100.0 * wt - 0.16 * slackH - 0.01 * (hi + op.w);
                    if (sc > bestSc) { bestSc = sc; bestOi = oi; bx = hi; }
                }
                if (bestOi < 0) break;
                const auto& op = opts[bestOi];
                double py = yCur;
                exactContactSlide(*op.sh, bx, py, placedOut, grid, useL, prob.W, seen, stamp, false);
                int pid = (int)placedOut.size();
                AABB wb{bx, py, bx + op.w, py + op.h};
                placedOut.push_back({1, op.typeIdx, bx, py, op.sh, wb});
                grid.add(pid, wb);
                curX = std::max(curX, wb.maxX);
                rem[op.typeIdx]--; totalRem--;
                anyInLane = true;
            }
            if (!anyInLane) break;
            yCur += laneH + V9_GAP;
        }
    }

    if (totalRem > 0) {
        if (!packPooledResidualTopoff(prob, cache, placedOut, rem, totalRem, useL, dl)) return false;
    }
    compact4(prob, cache, placedOut, 1, false, dl, useL);
    outMaxX = 0.0;
    for (const auto& p : placedOut) outMaxX = std::max(outMaxX, p.box.maxX);
    if (outMaxX > useL + 1e-6) return false;
    reassignSetIds(prob, placedOut);
    return true;
}

// Sandwich Wall-Lock + Corridor Topoff (sandwich_lock_horiz_bot / sandwich_topoff_ortho_bot)
inline bool packSandwichV11(const Problem& prob, const FastCache& cache, int targetN, bool lockFlip,
                            double useL, std::chrono::steady_clock::time_point dl,
                            std::vector<FastPlaced>& placedOut, double& outMaxX) {
    placedOut.clear();
    outMaxX = 0.0;
    if (targetN <= 0) return false;
    auto opts = buildOrientPool(prob, cache, false);
    if (opts.empty()) return false;

    std::vector<int> rem(prob.types.size(), 0);
    int totalRem = 0;
    for (size_t t = 0; t < prob.types.size(); ++t) {
        rem[t] = targetN * prob.types[t].quantity;
        totalRem += rem[t];
    }
    placedOut.reserve(totalRem);
    XBuckets grid;
    std::vector<int> seen(totalRem + 64, 0);
    int stamp = 0;

    std::vector<int> ordArea(prob.types.size());
    std::iota(ordArea.begin(), ordArea.end(), 0);
    std::sort(ordArea.begin(), ordArea.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });

    // Step 1: Place top heavy types along y=0 (bottom rail) and y=W (top rail)
    double botX = 0.0, topX = 0.0;
    bool nextTop = false;
    int railBudget = std::max(2, (int)std::ceil(totalRem * 0.42));
    int railCount = 0;
    for (int t : ordArea) {
        if (railCount >= railBudget || std::chrono::steady_clock::now() >= dl) break;
        std::vector<int> tOpts;
        for (int oi = 0; oi < (int)opts.size(); ++oi) if (opts[oi].typeIdx == t) tOpts.push_back(oi);
        if (tOpts.empty()) continue;
        // Prefer wide-flat clean orientation for sandwich rails!
        std::sort(tOpts.begin(), tOpts.end(), [&](int a, int b) { return opts[a].h < opts[b].h; });
        int flip = 0;
        while (rem[t] > 0 && railCount < railBudget) {
            int baseOi = tOpts[0];
            int oi = baseOi;
            if (lockFlip && (flip++ % 2) == 1 && tOpts.size() > 1) {
                double want = opts[baseOi].sh->base.angle + PI;
                while (want >= 2.0 * PI) want -= 2.0 * PI;
                double bd = 1e9;
                for (int cand : tOpts) {
                    double d = std::abs(opts[cand].sh->base.angle - want);
                    if (d > PI) d = 2.0 * PI - d;
                    if (d < bd) { bd = d; oi = cand; }
                }
            }
            const auto& op = opts[oi];
            bool onTop = nextTop;
            double px = onTop ? (topX > 0.0 ? topX + V9_GAP : 0.0) : (botX > 0.0 ? botX + V9_GAP : 0.0);
            double py = onTop ? (prob.W - op.h) : 0.0;
            if (px + op.w > useL + 1e-9) {
                onTop = !onTop;
                px = onTop ? (topX > 0.0 ? topX + V9_GAP : 0.0) : (botX > 0.0 ? botX + V9_GAP : 0.0);
                py = onTop ? (prob.W - op.h) : 0.0;
                if (px + op.w > useL + 1e-9) break;
            }
            if (!grid.valid(*op.sh, px, py, placedOut, useL, prob.W, V9_GAP, seen, stamp)) break;
            double lo = std::max(0.0, px - std::min(op.w * 0.65, 160.0)), hi = px;
            for (int it = 0; it < 9; ++it) {
                double mid = 0.5 * (lo + hi);
                if (grid.valid(*op.sh, mid, py, placedOut, useL, prob.W, V9_GAP, seen, stamp)) hi = mid; else lo = mid;
            }
            px = hi;
            exactContactSlide(*op.sh, px, py, placedOut, grid, useL, prob.W, seen, stamp, onTop);
            int pid = (int)placedOut.size();
            AABB wb{px, py, px + op.w, py + op.h};
            placedOut.push_back({1, t, px, py, op.sh, wb});
            grid.add(pid, wb);
            if (onTop) topX = std::max(topX, wb.maxX);
            else botX = std::max(botX, wb.maxX);
            nextTop = (topX < botX);
            rem[t]--; totalRem--; railCount++;
        }
    }

    // Step 2: Fill inner corridor cleanly via SubMm exact contact search!
    BitCanvas1mm canvas((int)std::ceil(useL) + 72);
    for (const auto& p : placedOut) canvas.stampCoreScanline(*p.shape, p.dx, p.dy);
    std::vector<std::vector<int>> startGx(prob.types.size());
    for (size_t t = 0; t < prob.types.size(); ++t) startGx[t].assign(cache.shapes[t].size(), 0);
    std::vector<int> remList;
    for (int t : ordArea) for (int q = 0; q < rem[t]; ++q) remList.push_back(t);

    bool didCompact = false;
    for (size_t ri = 0; ri < remList.size(); ++ri) {
        if (std::chrono::steady_clock::now() >= dl) return false;
        int t = remList[ri];
        auto placeInner = [&]() -> bool {
            double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
            int blim = (int)std::ceil(useL);
            for (size_t a = 0; a < std::min<size_t>(26, cache.shapes[t].size()); ++a) {
                const auto& sh = cache.shapes[t][a];
                double tx, ty;
                if (findSubMmPosFast(sh, canvas, placedOut, grid, seen, stamp, useL, prob.W, startGx[t][a], blim, dl, tx, ty)) {
                    double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, 3, false);
                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min((int)std::ceil(useL), (int)std::ceil(bsc) + 2); }
                }
            }
            if (!bsh) return false;
            int pid = (int)placedOut.size();
            AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
            placedOut.push_back({1, t, bx, by, bsh, wb});
            grid.add(pid, wb);
            canvas.stampCoreScanline(*bsh, bx, by);
            rem[t]--; totalRem--;
            return true;
        };
        if (!placeInner()) {
            if (!didCompact && placedOut.size() >= 10) {
                didCompact = true;
                compact4(prob, cache, placedOut, 1, false, dl, useL);
                canvas.clear(); grid.rebuild(placedOut);
                for (const auto& p : placedOut) canvas.stampCoreScanline(*p.shape, p.dx, p.dy);
                for (auto& v : startGx) std::fill(v.begin(), v.end(), 0);
                if (!placeInner()) return false;
            } else return false;
        }
    }

    compact4(prob, cache, placedOut, 1, false, dl, useL);
    outMaxX = 0.0;
    for (const auto& p : placedOut) outMaxX = std::max(outMaxX, p.box.maxX);
    if (outMaxX > useL + 1e-6) return false;
    reassignSetIds(prob, placedOut);
    return true;
}

// True Skyline Frontier Strip Packer with Pre-Matched Pairs + Singles (skyline_pair_cross_bot)
inline bool packSkylineV11(const Problem& prob, const FastCache& cache, int targetN,
                           const std::vector<MetaItem>& pairBank, double useL,
                           std::chrono::steady_clock::time_point dl,
                           std::vector<FastPlaced>& placedOut, double& outMaxX) {
    placedOut.clear();
    outMaxX = 0.0;
    if (targetN <= 0) return false;
    auto opts = buildOrientPool(prob, cache, true);
    if (opts.empty()) return false;

    int Wint = (int)std::ceil(prob.W);
    std::vector<int> rem(prob.types.size(), 0);
    int totalRem = 0;
    for (size_t t = 0; t < prob.types.size(); ++t) {
        rem[t] = targetN * prob.types[t].quantity;
        totalRem += rem[t];
    }
    placedOut.reserve(totalRem);
    XBuckets grid;
    std::vector<double> skyX(Wint, 0.0);
    std::vector<int> seen(totalRem + 64, 0);
    int stamp = 0;

    while (totalRem > 0 && std::chrono::steady_clock::now() < dl) {
        // Locate lowest contiguous valley [y0, y1] in skyX
        int minY = 0;
        for (int yy = 1; yy < Wint; ++yy) if (skyX[yy] < skyX[minY]) minY = yy;
        double baseVal = skyX[minY];
        if (baseVal >= useL - 1.0) break;
        int y0 = minY, y1 = minY;
        while (y0 > 0 && skyX[y0 - 1] <= baseVal + 10.0) y0--;
        while (y1 + 1 < Wint && skyX[y1 + 1] <= baseVal + 10.0) y1++;
        double gapH = (double)(y1 - y0 + 1);

        // Try fitting best Pair from pairBank (if >=2 copies available) OR best Single OrientOpt in [y0..y1]!
        double bestSc = -1e18;
        int bestPairIdx = -1, bestPairVar = -1; double bpX = 0.0;
        int bestOptIdx = -1; double boX = 0.0;

        for (size_t pi = 0; pi < pairBank.size(); ++pi) {
            const auto& mi = pairBank[pi];
            if (!mi.isPair || mi.vars.empty()) continue;
            bool okCnt = true;
            std::vector<int> need(prob.types.size(), 0);
            for (const auto& sp : mi.vars[0].subs) need[sp.typeIdx]++;
            for (size_t t = 0; t < prob.types.size(); ++t) if (rem[t] < need[t]) { okCnt = false; break; }
            if (!okCnt) continue;

            for (size_t vi = 0; vi < mi.vars.size(); ++vi) {
                const auto& mv = mi.vars[vi];
                if (mv.h > gapH + 1e-9 || mv.w > useL + 1e-9) continue;
                double px = std::max(0.0, (baseVal > 0.0 ? baseVal + V9_GAP : 0.0));
                if (px + mv.w > useL + 1e-9) continue;
                bool okV = true;
                for (const auto& sp : mv.subs) {
                    if (!grid.valid(*sp.shape, px + sp.relX, (double)y0 + sp.relY, placedOut, useL, prob.W, V9_GAP, seen, stamp)) { okV = false; break; }
                }
                if (!okV) continue;
                double pDens = mi.totalArea / std::max(1.0, mv.w * mv.h);
                double sc = pDens * 115.0 + 25.0 * (mv.h / std::max(1.0, gapH)) - 0.01 * (px + mv.w);
                if (sc > bestSc) { bestSc = sc; bestPairIdx = (int)pi; bestPairVar = (int)vi; bpX = px; bestOptIdx = -1; }
            }
        }

        for (size_t oi = 0; oi < opts.size(); ++oi) {
            const auto& op = opts[oi];
            if (rem[op.typeIdx] <= 0 || op.h > gapH + 1e-9) continue;
            double px = 0.0;
            if (!findSkyLeftExact(*op.sh, (double)y0, 0.0, useL, prob.W, placedOut, grid, skyX, seen, stamp, px, true))
                continue;
            double sc = op.density * 100.0 + 20.0 * (op.h / std::max(1.0, gapH)) - 0.015 * (px + op.w);
            if (op.h >= gapH - 12.0) sc += 25.0;
            if (sc > bestSc) { bestSc = sc; bestOptIdx = (int)oi; boX = px; bestPairIdx = -1; }
        }

        if (bestPairIdx >= 0) {
            const auto& mv = pairBank[bestPairIdx].vars[bestPairVar];
            for (const auto& sp : mv.subs) {
                double px = bpX + sp.relX, py = (double)y0 + sp.relY;
                AABB wb{px, py, px + sp.shape->base.box.maxX, py + sp.shape->base.box.maxY};
                int pid = (int)placedOut.size();
                placedOut.push_back({1, sp.typeIdx, px, py, sp.shape, wb});
                grid.add(pid, wb);
                updateSkyX(skyX, *sp.shape, px, py, Wint);
                rem[sp.typeIdx]--; totalRem--;
            }
        } else if (bestOptIdx >= 0) {
            const auto& op = opts[bestOptIdx];
            AABB wb{boX, (double)y0, boX + op.w, (double)y0 + op.h};
            int pid = (int)placedOut.size();
            placedOut.push_back({1, op.typeIdx, boX, (double)y0, op.sh, wb});
            grid.add(pid, wb);
            updateSkyX(skyX, *op.sh, boX, (double)y0, Wint);
            rem[op.typeIdx]--; totalRem--;
        } else {
            // Raise valley floor to lowest neighboring ridge
            double nextLv = useL + 10.0;
            if (y0 > 0) nextLv = std::min(nextLv, skyX[y0 - 1]);
            if (y1 + 1 < Wint) nextLv = std::min(nextLv, skyX[y1 + 1]);
            if (nextLv <= baseVal + 1.0) nextLv = baseVal + 5.0;
            for (int yy = y0; yy <= y1; ++yy) skyX[yy] = nextLv;
        }
    }

    if (totalRem > 0) {
        if (!packPooledResidualTopoff(prob, cache, placedOut, rem, totalRem, useL, dl)) return false;
    }
    compact4(prob, cache, placedOut, 1, false, dl, useL);
    outMaxX = 0.0;
    for (const auto& p : placedOut) outMaxX = std::max(outMaxX, p.box.maxX);
    if (outMaxX > useL + 1e-6) return false;
    reassignSetIds(prob, placedOut);
    return true;
}

// =========================================================================
// V11 MASTER PORTFOLIO SOLVER (colfit/colbest/grouped/sandwich/skyline/evo + core n+1)
// =========================================================================
inline std::vector<PlacedPiece> solveV11(const Problem& prob, FastCache& cache,
                                         std::chrono::steady_clock::time_point solveT0,
                                         double totalBudgetSec, std::string& chosenAlgo) {
    int nMax = (int)(prob.L * prob.W / prob.setArea);
    std::mt19937 rng(2029);
    auto phaseAt = [&](double frac) {
        return solveT0 + std::chrono::milliseconds((long long)(totalBudgetSec * frac * 1000.0));
    };

    struct Candidate {
        std::vector<PlacedPiece> sol;
        VerifyResult vr;
        double maxX = 1e18;
        std::string name;
    };
    std::vector<Candidate> cands;
    int curBestN = 0;

    auto pushCand = [&](std::vector<FastPlaced>&& fp, const std::string& nm) {
        if (fp.empty()) return;
        auto vp = toPlacedPieces(fp);
        auto vr = verifySolution(prob, vp);
        if (vr.valid) {
            double mx = 0.0;
            for (const auto& p : vp) mx = std::max(mx, p.box.maxX);
            curBestN = std::max(curBestN, vr.numSets);
            cands.push_back({std::move(vp), vr, mx, nm});
        }
#ifdef V9_DEBUG
        auto dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - solveT0).count();
        std::cerr << "  [DBG] t=" << std::fixed << std::setprecision(2) << dt << "s cand=" << nm << " valid=" << vr.valid << " n=" << vr.numSets << " err=" << vr.error << "\n";
#endif
    };

    std::vector<int> ordArea(prob.types.size()), ordMaxDim(prob.types.size()), ordBBox(prob.types.size());
    std::iota(ordArea.begin(), ordArea.end(), 0);
    ordMaxDim = ordArea; ordBBox = ordArea;
    std::sort(ordArea.begin(), ordArea.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });
    std::sort(ordMaxDim.begin(), ordMaxDim.end(), [&](int a, int b) {
        auto d = [&](int t) { return std::max(cache.shapes[t][0].base.box.width(), cache.shapes[t][0].base.box.height()); };
        return d(a) > d(b);
    });
    std::sort(ordBBox.begin(), ordBBox.end(), [&](int a, int b) {
        const auto& ba = cache.shapes[a][0].base.box;
        const auto& bb = cache.shapes[b][0].base.box;
        return ba.width() * ba.height() > bb.width() * bb.height();
    });

    auto buildSingleMetas = [&](const std::vector<int>& ord, int maxAng) {
        std::vector<MetaItem> res;
        for (int t : ord) {
            MetaItem sm = makeSingleMeta(prob, cache, t, maxAng);
            for (int q = 0; q < prob.types[t].quantity; ++q) res.push_back(sm);
        }
        return res;
    };

    auto extractFastPlaced = [&](const Candidate& c) {
        std::vector<FastPlaced> fp;
        fp.reserve(c.sol.size());
        for (const auto& p : c.sol) {
            const FastShape* ptr = nullptr;
            for (const auto& fs : cache.shapes[p.type_idx]) if (&fs.base == p.shape) { ptr = &fs; break; }
            if (!ptr) for (const auto& fs : cache.extraShapes) if (&fs.base == p.shape) { ptr = &fs; break; }
            if (ptr) fp.push_back({p.set_id, p.type_idx, p.dx, p.dy, ptr, p.box});
        }
        return fp;
    };

    std::vector<FastPlaced> bestStripSeedFP, bestPairSeedFP;
    double bestStripSeedMx = 1e18;

    // --- PAIR METAS BUILD (0% -> 5%) ---
    auto dlPairBuild = phaseAt(0.05);
    auto dlStrip0 = phaseAt(0.23);
    auto dlEvo = phaseAt(0.29);
    auto dl1 = phaseAt(0.38);
    auto dl1Contact = phaseAt(0.42);
    std::vector<MetaItem> samePairMetas, samePairFineMetas, crossPairMetas, doublePairMetas;
    std::vector<MetaItem> sameTypePairs(prob.types.size());
    {
        int topN = std::min<int>(14, (int)ordArea.size());
        double sameGain = 0.012;
        std::vector<MetaItem> fineTypePairs(prob.types.size());
        for (int ii = 0; ii < topN && std::chrono::steady_clock::now() < dlPairBuild; ++ii) {
            int t = ordArea[ii];
            if (prob.types[t].quantity >= 2) {
                auto rpc = findTightestPair(prob, cache, t, t, 0, prob.W);
                double singleDens = prob.types[t].area / std::max(1.0, cache.shapes[t][0].base.box.width() * cache.shapes[t][0].base.box.height());
                if (rpc.score > singleDens + sameGain) sameTypePairs[t] = makeMetaFromPair(prob, cache, rpc, prob.L, prob.W);
                if (rpc.score > singleDens + 0.004) fineTypePairs[t] = !sameTypePairs[t].vars.empty() ? sameTypePairs[t] : makeMetaFromPair(prob, cache, rpc, prob.L, prob.W);
            }
        }

        auto buildPairList = [&](const std::vector<MetaItem>& pairBank, bool byMaxDim) {
            std::vector<MetaItem> out;
            const auto& ord = byMaxDim ? ordMaxDim : ordArea;
            for (int t : ord) {
                int rem = prob.types[t].quantity;
                if (!pairBank[t].vars.empty()) {
                    while (rem >= 2) { out.push_back(pairBank[t]); rem -= 2; }
                }
                if (rem > 0) {
                    MetaItem sm = makeSingleMeta(prob, cache, t, 20);
                    for (int q = 0; q < rem; ++q) out.push_back(sm);
                }
            }
            std::sort(out.begin(), out.end(), [](const MetaItem& a, const MetaItem& b) {
                return a.totalArea > b.totalArea;
            });
            return out;
        };
        samePairMetas = buildPairList(sameTypePairs, false);
        samePairFineMetas = buildPairList(fineTypePairs, true);

        std::vector<int> remQ(prob.types.size());
        for (size_t t = 0; t < prob.types.size(); ++t) remQ[t] = prob.types[t].quantity;
        for (size_t i = 0; i < ordArea.size(); ++i) {
            int t1 = ordArea[i];
            while (remQ[t1] > 0) {
                if (remQ[t1] >= 2 && !sameTypePairs[t1].vars.empty()) {
                    crossPairMetas.push_back(sameTypePairs[t1]); remQ[t1] -= 2; continue;
                }
                if ((int)i < topN && std::chrono::steady_clock::now() < dlPairBuild) {
                    RawPairCandidate bestCross{-1.0, t1, -1, 0, 0, 0, 0, 0, 0};
                    for (size_t j = i + 1; j < std::min(ordArea.size(), i + 5); ++j) {
                        int t2 = ordArea[j];
                        if (remQ[t2] <= 0) continue;
                        auto rpc = findTightestPair(prob, cache, t1, t2, 0, prob.W);
                        if (rpc.score > bestCross.score) bestCross = rpc;
                    }
                    if (bestCross.score > 0.70 && bestCross.tB >= 0) {
                        auto pm = makeMetaFromPair(prob, cache, bestCross, prob.L, prob.W);
                        if (!pm.vars.empty()) {
                            crossPairMetas.push_back(std::move(pm));
                            remQ[t1]--; remQ[bestCross.tB]--; continue;
                        }
                    }
                }
                crossPairMetas.push_back(makeSingleMeta(prob, cache, t1, 20));
                remQ[t1]--;
            }
        }
        std::sort(crossPairMetas.begin(), crossPairMetas.end(), [](const MetaItem& a, const MetaItem& b) {
            return a.totalArea > b.totalArea;
        });

        for (int t : ordArea) {
            int qTot = 2 * prob.types[t].quantity;
            if (prob.types[t].quantity % 2 == 1 && std::chrono::steady_clock::now() < dlPairBuild) {
                auto rpc = findTightestPair(prob, cache, t, t, 1, prob.W);
                double singleDens = prob.types[t].area / std::max(1.0, cache.shapes[t][0].base.box.width() * cache.shapes[t][0].base.box.height());
                if (rpc.score > singleDens + sameGain) {
                    auto dp = makeMetaFromPair(prob, cache, rpc, prob.L, prob.W);
                    if (!dp.vars.empty()) {
                        if (!sameTypePairs[t].vars.empty()) {
                            int halfPairs = (prob.types[t].quantity - 1) / 2;
                            for (int d = 0; d < 2; ++d) {
                                for (int p = 0; p < halfPairs; ++p) {
                                    doublePairMetas.push_back(sameTypePairs[t]);
                                    for (auto& v : doublePairMetas.back().vars)
                                        for (auto& sp : v.subs) sp.setDelta = d;
                                }
                            }
                            doublePairMetas.push_back(std::move(dp));
                        } else {
                            for (int p = 0; p < prob.types[t].quantity; ++p) doublePairMetas.push_back(dp);
                        }
                        continue;
                    }
                }
            }
            MetaItem sm = makeSingleMeta(prob, cache, t, 20);
            for (int k = 0; k < qTot; ++k) {
                doublePairMetas.push_back(sm);
                for (auto& v : doublePairMetas.back().vars)
                    for (auto& sp : v.subs) sp.setDelta = (k >= prob.types[t].quantity) ? 1 : 0;
            }
        }
        std::sort(doublePairMetas.begin(), doublePairMetas.end(), [](const MetaItem& a, const MetaItem& b) {
            return a.totalArea > b.totalArea;
        });
    }

    // --- PHASE 0 (5% -> 29%): CROSS-DYNCOLFIT / COLBEST / HORIZ / GROUPED / SANDWICH / SKYLINE + EVO ---
    std::vector<PooledChoiceV11> poolCross, poolOrtho, poolFree;
    {
        if (std::chrono::steady_clock::now() < dlStrip0) {
            poolCross = buildPooledChoicesV11(prob, cache, true,  true, 14, 12);
            poolOrtho = buildPooledChoicesV11(prob, cache, false, true, 12, 0);
            poolFree  = buildPooledChoicesV11(prob, cache, true,  false, 20, 10);
        }
        std::vector<double> unitWeights(prob.types.size(), 1.0);
        auto runStripAlgo = [&](int stratId, int targetN, double useL, const std::vector<double>& wts,
                                std::chrono::steady_clock::time_point sdl,
                                std::vector<FastPlaced>& outFP, double& outMx, std::string& stratName) -> bool {
            if (stratId == 0) {
                stratName = "colfit_cross_skyline";
                return packCrossDynColFitV11(prob, cache, targetN, poolCross, 4, useL, wts, sdl, outFP, outMx);
            } else if (stratId == 1) {
                stratName = "colfit_cross_ortho_bot";
                return packCrossDynColFitV11(prob, cache, targetN, poolCross, 0, useL, wts, sdl, outFP, outMx);
            } else if (stratId == 2) {
                stratName = "colfit_ortho_bot";
                return packCrossDynColFitV11(prob, cache, targetN, poolOrtho, 4, useL, wts, sdl, outFP, outMx);
            } else if (stratId == 3) {
                stratName = "colbest_ortho_bot";
                return packCrossDynColFitV11(prob, cache, targetN, poolCross, 2, useL, wts, sdl, outFP, outMx);
            } else if (stratId <= 7) {
                static const char* NMS[4] = {"grouped_horiz_ortho_bot", "grouped_lock_horiz_bot", "colfit_horiz_bot", "grouped_topoff_ortho_wall"};
                stratName = NMS[stratId - 4];
                return packHorizLanesV11(prob, cache, targetN, stratId - 4, useL, wts, sdl, outFP, outMx);
            } else if (stratId == 8) {
                stratName = "skyline_pair_cross_bot";
                return packSkylineV11(prob, cache, targetN, crossPairMetas, useL, sdl, outFP, outMx);
            } else if (stratId <= 10) {
                bool flp = (stratId == 9);
                stratName = flp ? "sandwich_lock_horiz_bot" : "sandwich_topoff_ortho_bot";
                return packSandwichV11(prob, cache, targetN, flp, useL, sdl, outFP, outMx);
            } else {
                stratName = "colbest_fine_bot";
                return packCrossDynColFitV11(prob, cache, targetN, poolFree, 4, useL, wts, sdl, outFP, outMx);
            }
        };

        std::vector<int> activeStrats = {0, 1, 8, 5, 9, 2, 3, 4, 10, 6, 7, 11};
        std::vector<int> goodEvoStrats;
        for (size_t si = 0; si < activeStrats.size(); ++si) {
            int sid = activeStrats[si];
            auto nowP0 = std::chrono::steady_clock::now();
            if (curBestN >= nMax || nowP0 >= dlStrip0) break;
            long long remMs = std::chrono::duration_cast<std::chrono::milliseconds>(dlStrip0 - nowP0).count();
            long long remCount = (long long)(activeStrats.size() - si);
            long long sliceMs = std::max(700LL, (remMs * 3LL) / (2LL * std::max(1LL, remCount)));
            auto stratDL = std::min(dlStrip0, nowP0 + std::chrono::milliseconds(sliceMs));
            int lo = std::max(1, curBestN + 1), hi = nMax;
            int prevBest = curBestN;
            std::string lastNm;
            while (lo <= hi && std::chrono::steady_clock::now() < stratDL) {
                int mid = (lo + hi) / 2;
                std::vector<FastPlaced> sol; double mx = 0.0; std::string nm;
                if (runStripAlgo(sid, mid, prob.L, unitWeights, stratDL, sol, mx, nm)) {
                    lastNm = nm;
                    pushCand(std::move(sol), nm);
                    lo = mid + 1;
                } else {
                    lastNm = nm;
                    hi = mid - 1;
                }
            }
            if (curBestN > prevBest) { bestStripSeedFP.clear(); bestStripSeedMx = 1e18; }
            if (curBestN > prevBest || sid <= 5 || sid == 8) goodEvoStrats.push_back(sid);
            // Probe target = curBestN + 1 on extended [0..6850] for tight evo & core n+1 seeding!
            double extMxDbg = -1.0;
            if (curBestN < nMax && std::chrono::steady_clock::now() < stratDL) {
                std::vector<FastPlaced> extSol; double extMx = 0.0; std::string nm;
                if (runStripAlgo(sid, curBestN + 1, 6850.0, unitWeights, stratDL, extSol, extMx, nm)) {
                    extMxDbg = extMx;
                    if (extMx <= prob.L + 1e-6) {
                        pushCand(std::move(extSol), nm);
                        bestStripSeedFP.clear(); bestStripSeedMx = 1e18;
                    } else if (extMx < bestStripSeedMx || bestStripSeedFP.size() != (size_t)(curBestN + 1) * prob.totalPiecesPerSet) {
                        bestStripSeedMx = extMx;
                        bestStripSeedFP = std::move(extSol);
                    }
                }
            }
            (void)extMxDbg;
#ifdef V9_DEBUG
            std::cerr << "  [P0] strat=" << sid << " (" << lastNm << ") curBestN=" << curBestN << "/" << nMax << " extMx=" << extMxDbg << "\n";
#endif
        }

        // Evo Loop (dlStrip0 -> dlEvo): Evolve typeWeights & strategy mix for max N and tightest maxX!
        std::vector<double> bestWts = unitWeights;
        int evoIter = 0;
        if (goodEvoStrats.empty()) goodEvoStrats = {0, 1, 2, 3, 4, 5, 8};
        while (curBestN < nMax && std::chrono::steady_clock::now() < dlEvo) {
            evoIter++;
            auto wts = (evoIter % 5 == 0) ? unitWeights : bestWts;
            int nMut = 2 + (rng() % std::max(1, std::min<int>(5, (int)prob.types.size())));
            for (int m = 0; m < nMut; ++m) {
                int t = rng() % prob.types.size();
                wts[t] = std::max(0.50, std::min(1.80, wts[t] * std::uniform_real_distribution<double>(0.72, 1.38)(rng)));
            }
            int sid = goodEvoStrats[rng() % goodEvoStrats.size()];
            int targ = curBestN + 1;
            std::vector<FastPlaced> sol; double mx = 0.0; std::string nm;
            if (runStripAlgo(sid, targ, 6850.0, wts, dlEvo, sol, mx, nm)) {
                if (mx <= prob.L + 1e-6) {
                    pushCand(std::move(sol), nm + "(evo)");
                    bestWts = wts;
                    bestStripSeedFP.clear(); bestStripSeedMx = 1e18;
                } else if (mx < bestStripSeedMx || bestStripSeedFP.size() != (size_t)targ * prob.totalPiecesPerSet) {
                    bestStripSeedMx = mx;
                    bestStripSeedFP = std::move(sol);
                    bestWts = wts;
                }
            }
        }
    }

    // --- PHASE 1 (28% -> 43%): ALL-TYPE PAIR BLF/RIGHT/MID/CROSS/CONTACT ---
    {

        auto runPairRecipe = [&](const std::vector<MetaItem>& metas, int setsPerUnit, int om, bool cl, bool altY,
                                 std::chrono::steady_clock::time_point recDL, const std::string& nm,
                                 std::vector<FastPlaced>& bestPairFP, int& bestPairN, double& bestPairMx, std::string& bestPairName) {
            if (curBestN >= nMax || metas.empty() || std::chrono::steady_clock::now() >= recDL) return;
            double mx = 0.0;
            auto fp = packMetaBit1mm(prob, cache, metas, setsPerUnit, om, cl, recDL, mx, -1.0, -1, 2, altY);
            if (setsPerUnit == 2 && !fp.empty()) {
                BitCanvas1mm tailC;
                for (const auto& p : fp) tailC.stampPlaced1mm(p);
                int nextSid = 1; for (const auto& p : fp) nextSid = std::max(nextSid, p.set_id + 1);
                size_t szBefore = fp.size(); bool okTail = true; double nmx = mx;
                std::vector<std::vector<int>> sg(prob.types.size());
                int minGx = std::max(0, (int)std::floor(mx) - 400);
                for (size_t t = 0; t < prob.types.size(); ++t) sg[t].assign(cache.shapes[t].size(), minGx);
                for (int t : ordArea) {
                    for (int q = 0; q < prob.types[t].quantity && okTail; ++q) {
                        if (std::chrono::steady_clock::now() >= recDL) { okTail = false; break; }
                        double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = 6000;
                        for (size_t a = 0; a < std::min<size_t>(26, cache.shapes[t].size()); ++a) {
                            double tx, ty;
                            if (findBitset1mm(cache.shapes[t][a], tailC, prob.L, prob.W, sg[t][a], blim, 2, false, tx, ty)) {
                                double sc = evalBitObj(tx, ty, cache.shapes[t][a].base.box.maxX, cache.shapes[t][a].base.box.maxY, prob.W, om, false);
                                if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[t][a]; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                            }
                        }
                        if (!bsh) { okTail = false; break; }
                        tailC.stamp1mm(*bsh, (int)std::round(bx), (int)std::round(by));
                        AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                        fp.push_back({nextSid, t, bx, by, bsh, wb});
                        nmx = std::max(nmx, wb.maxX);
                    }
                }
                if (!okTail) fp.resize(szBefore); else mx = nmx;
            }
            if (!fp.empty()) {
                int nSets = 0; for (const auto& p : fp) nSets = std::max(nSets, p.set_id);
                if (nSets >= curBestN && std::chrono::steady_clock::now() < dl1) {
                    compact4(prob, cache, fp, 1, false, dl1);
                    mx = 0.0; for (const auto& p : fp) mx = std::max(mx, p.box.maxX);
                }
                if (nSets > bestPairN || (nSets == bestPairN && mx < bestPairMx)) {
                    bestPairN = nSets; bestPairMx = mx; bestPairFP = fp; bestPairName = nm;
                }
                pushCand(std::move(fp), nm);
            }
        };

        std::vector<FastPlaced> bestPairFP; int bestPairN = 0; double bestPairMx = 1e18; std::string bestPairName;
        runPairRecipe(samePairMetas, 1, 3, false, false, dl1, "V11-PairRight", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(samePairMetas, 1, 0, false, false, dl1, "V11-PairBLF", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(samePairMetas, 1, 0, true, false, dl1, "V11-PairCleanBLF", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(samePairMetas, 1, 4, false, false, dl1, "V11-PairMidRight", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(crossPairMetas, 1, 3, false, false, dl1, "V11-CrossRight", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(crossPairMetas, 1, 2, false, false, dl1, "V11-CrossPairBLF", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(samePairFineMetas, 1, 3, false, true, dl1, "V11-PairFineAltRight", bestPairFP, bestPairN, bestPairMx, bestPairName);
        runPairRecipe(doublePairMetas, 2, 3, false, false, dl1, "V11-DblPairRight", bestPairFP, bestPairN, bestPairMx, bestPairName);

        for (int om : {0, 3}) {
            if (curBestN >= nMax || std::chrono::steady_clock::now() >= dl1) break;
            int lo = curBestN + 1, hi = nMax;
            while (lo <= hi && std::chrono::steady_clock::now() < dl1) {
                int mid = (lo + hi) / 2;
                std::vector<FastPlaced> sol;
                if (packPairBigFirst1mm(prob, cache, mid, samePairMetas, om, false, dl1, sol)) {
                    compact4(prob, cache, sol, 1, false, dl1);
                    pushCand(std::move(sol), (om == 3) ? "V11-PairBigRight" : "V11-PairBig");
                    lo = mid + 1;
                } else hi = mid - 1;
            }
        }

        if (!bestPairFP.empty()) bestPairSeedFP = bestPairFP;
        if (!bestPairFP.empty() && curBestN < nMax && std::chrono::steady_clock::now() < dl1) {
            compact4(prob, cache, bestPairFP, 1, true, dl1);
            bestPairSeedFP = bestPairFP;
            auto tmp = bestPairFP; pushCand(std::move(tmp), bestPairName + "+compact4");
        }

        auto runPairContact = [&](const std::vector<MetaItem>& metas, int om, bool altY,
                                  std::chrono::steady_clock::time_point cdl, const std::string& nm) {
            if (curBestN >= nMax || metas.empty() || std::chrono::steady_clock::now() >= cdl) return;
            double mx = 0.0;
            auto fp = packMetaSeq(prob, cache, metas, 1, om, false, altY, cdl, mx);
            if (!fp.empty()) {
                compact4(prob, cache, fp, 1, false, cdl);
                pushCand(std::move(fp), nm);
            }
        };
        runPairContact(samePairMetas, 3, false, dl1Contact, "V11-PairContactRight");
        runPairContact(samePairMetas, 4, false, dl1Contact, "V11-PairContactMid");
        runPairContact(samePairMetas, 0, false, dl1Contact, "V11-PairContactBLF");
    }

    // --- PHASE 2 (42% -> 55%): Clean/Right/BigFirst + Exact SubMm + Multi-Start GRASP ---
    auto dlBF = phaseAt(0.49);
    auto dl2 = phaseAt(0.52);
    auto dlGrasp = phaseAt(0.55);
    int bestSeqMode = 0; std::vector<int> bestSeqOrd = ordArea; bool bestSeqClean = true;
    int bestSeqN = 0; double bestSeqMaxX = 1e18; std::vector<int> noBias;
    std::vector<FastPlaced> bestPartialBF;
    std::vector<int> bestLeftovers;
    {
        auto runFastSeq = [&](const std::vector<int>& ord, int om, bool cl, int nAng,
                              std::chrono::steady_clock::time_point sdl, const std::string& nm) {
            if (curBestN >= nMax || std::chrono::steady_clock::now() >= sdl) return;
            double mx = 0.0;
            auto fp = packBitSeq1mm(prob, cache, ord, om, 2, cl, false, noBias, sdl, mx, nAng);
            int nn = 0; for (const auto& p : fp) nn = std::max(nn, p.set_id);
            if (nn > bestSeqN || (nn == bestSeqN && mx < bestSeqMaxX)) {
                bestSeqN = nn; bestSeqMaxX = mx; bestSeqMode = om; bestSeqOrd = ord; bestSeqClean = cl;
            }
            pushCand(std::move(fp), nm);
        };
        runFastSeq(ordArea, 0, true, 20, dlBF, "V11-CleanArea1mm");
        runFastSeq(ordArea, 3, true, 20, dlBF, "V11-CleanRight1mm");

        struct BFCfg { int batchK; bool clean; const std::vector<int>* ord; int om; const char* nm; };
        BFCfg cfgs[4] = {
            {1000, true,  &ordArea,   3, "V11-CleanBigRight"},
            {4,    true,  &ordArea,   3, "V11-Wave4Clean"},
            {1000, true,  &ordArea,   0, "V11-CleanBig"},
            {4,    false, &ordMaxDim, 2, "V11-Wave4Full"},
        };
        for (const auto& cfg : cfgs) {
            if (curBestN >= nMax || std::chrono::steady_clock::now() >= dlBF) break;
            int lo = curBestN + 1, hi = nMax;
            while (lo <= hi && std::chrono::steady_clock::now() < dlBF) {
                int mid = (lo + hi) / 2;
                std::vector<FastPlaced> sol;
                std::vector<int> leftovers;
                if (packSubMmBigFirst(prob, cache, mid, *cfg.ord, cfg.om, cfg.clean, cfg.batchK,
                                      (mid <= curBestN + 2), 2, dlBF, sol,
                                      (mid == curBestN + 1 ? &leftovers : nullptr))) {
                    pushCand(std::move(sol), cfg.nm);
                    bestLeftovers.clear();
                    lo = mid + 1;
                } else {
                    if (mid == curBestN + 1 && !leftovers.empty() &&
                        (bestLeftovers.empty() || leftovers.size() < bestLeftovers.size())) {
                        bestPartialBF = std::move(sol);
                        bestLeftovers = std::move(leftovers);
                    }
                    hi = mid - 1;
                }
            }
        }
        for (bool cl : {true, false}) {
            if (curBestN >= nMax || std::chrono::steady_clock::now() >= dlBF) break;
            std::vector<FastPlaced> sol;
            if (packSubMmBigFirst(prob, cache, curBestN + 1, ordArea, 2, cl, 2, true, 1, dlBF, sol, nullptr)) {
                pushCand(std::move(sol), cl ? "V11-Wave2Step1Clean" : "V11-Wave2Step1Full");
            }
        }

        if (curBestN < nMax && std::chrono::steady_clock::now() < dl2) {
            double mx = 0.0;
            auto fp = packSubMmSeqFast(prob, cache, ordArea, 0, true, dl2, mx);
            int nn = 0; for (const auto& p : fp) nn = std::max(nn, p.set_id);
            if (nn > bestSeqN || (nn == bestSeqN && mx < bestSeqMaxX)) {
                bestSeqN = nn; bestSeqMaxX = mx; bestSeqMode = 0; bestSeqOrd = ordArea; bestSeqClean = true;
            }
            pushCand(std::move(fp), "V11-SubMm-CleanArea");
        }
        if (curBestN < nMax && std::chrono::steady_clock::now() < dl2) {
            double mx = 0.0;
            auto fp = packSubMmSeqFast(prob, cache, ordArea, 3, true, dl2, mx);
            int nn = 0; for (const auto& p : fp) nn = std::max(nn, p.set_id);
            if (nn > bestSeqN || (nn == bestSeqN && mx < bestSeqMaxX)) {
                bestSeqN = nn; bestSeqMaxX = mx; bestSeqMode = 3; bestSeqOrd = ordArea; bestSeqClean = true;
            }
            pushCand(std::move(fp), "V11-SubMm-CleanRight");
        }
        if (curBestN < nMax && std::chrono::steady_clock::now() < dl2) {
            double mx = 0.0;
            auto fp = packSubMmSeqFast(prob, cache, ordMaxDim, 4, false, dl2, mx);
            int nn = 0; for (const auto& p : fp) nn = std::max(nn, p.set_id);
            if (nn > bestSeqN || (nn == bestSeqN && mx < bestSeqMaxX)) {
                bestSeqN = nn; bestSeqMaxX = mx; bestSeqMode = 4; bestSeqOrd = ordMaxDim; bestSeqClean = false;
            }
            pushCand(std::move(fp), "V11-SubMm-FullDim");
        }

        // Phase 2b: Fast Multi-Start Randomized GRASP Meta/Single 1mm restarts!
        std::vector<MetaItem> singleMetas20(prob.types.size());
        for (size_t t = 0; t < prob.types.size(); ++t) singleMetas20[t] = makeSingleMeta(prob, cache, (int)t, 22);
        double bestGraspMx = 1e18;
        int graspTries = 0;
        while (curBestN < nMax && std::chrono::steady_clock::now() < dlGrasp && graspTries < 28) {
            graspTries++;
            std::vector<std::pair<double, int>> jOrd;
            for (size_t t = 0; t < prob.types.size(); ++t) {
                double sc = prob.types[t].area * std::uniform_real_distribution<double>(0.68, 1.42)(rng);
                jOrd.push_back({sc, (int)t});
            }
            std::sort(jOrd.rbegin(), jOrd.rend());
            std::vector<MetaItem> gMetas;
            bool allowPairs = (graspTries % 3 != 0);
            for (auto [sc, t] : jOrd) {
                int rem = prob.types[t].quantity;
                if (allowPairs && !sameTypePairs[t].vars.empty() && (rng() % 3 != 0)) {
                    while (rem >= 2) { gMetas.push_back(sameTypePairs[t]); rem -= 2; }
                }
                for (int q = 0; q < rem; ++q) gMetas.push_back(singleMetas20[t]);
            }
            static const int G_OMS[5] = {3, 0, 4, 1, 2};
            int gOm = G_OMS[rng() % 5];
            bool gClean = (rng() % 3 == 0);
            bool gAltY = (rng() % 3 == 0);
            double mx = 0.0;
            auto fp = packMetaBit1mm(prob, cache, gMetas, 1, gOm, gClean, dlGrasp, mx, -1.0, -1, 2, gAltY);
            int nn = 0; for (const auto& p : fp) nn = std::max(nn, p.set_id);
            if (nn > curBestN || (nn == curBestN && mx < bestGraspMx)) {
                bestGraspMx = mx;
                if (nn >= curBestN && std::chrono::steady_clock::now() < dlGrasp) {
                    compact4(prob, cache, fp, 1, true, dlGrasp);
                }
                pushCand(std::move(fp), allowPairs ? "V11-GRASP-Pair" : "V11-GRASP-Seq");
            }
        }
    }

    // --- PHASE 3 (55% -> 58%): Vector Periodic Block-1/2/3 + SA ---
    auto dl3 = phaseAt(0.58);
    if (curBestN < nMax && std::chrono::steady_clock::now() < dl3) {
        std::vector<int> baseOrder;
        for (int t : ordArea) for (int q = 0; q < prob.types[t].quantity; ++q) baseOrder.push_back(t);
        std::vector<std::vector<int>> blkOrders(3, baseOrder);
        blkOrders[1].clear(); for (int t : ordMaxDim) for (int q = 0; q < prob.types[t].quantity; ++q) blkOrders[1].push_back(t);
        blkOrders[2].clear(); for (int t : ordBBox) for (int q = 0; q < prob.types[t].quantity; ++q) blkOrders[2].push_back(t);

        double best1Step = 1e18, best2Step = 1e18, best3Step = 1e18;
        int best1Mode = 0, best2Mode = 0, best3Mode = 0;
        std::vector<FastPlaced> best1Blk, best2Blk, best3Blk;
        std::vector<std::pair<int, int>> best1Seq, best2Seq, best3Seq;
        for (int sm : {0, 1}) {
            for (int oi = 0; oi < 3 && std::chrono::steady_clock::now() < dl3; ++oi) {
                std::vector<FastPlaced> blk; std::vector<std::pair<int, int>> sq; bool ok = true;
                for (int t : blkOrders[oi]) {
                    if (std::chrono::steady_clock::now() >= dl3) { ok = false; break; }
                    double bsc = 1e18, bx = 0, by = 0; int ba = -1;
                    for (size_t a = 0; a < std::min<size_t>(16, cache.shapes[t].size()); ++a) {
                        double tx, ty;
                        if (findVecBlockPos(cache.shapes[t][a], blk, prob.L, prob.W, V9_GAP, sm, tx, ty)) {
                            double sc = (sm == 0 ? tx + cache.shapes[t][a].base.box.maxX : tx + 0.5 * cache.shapes[t][a].base.box.maxX) + 1e-4 * ty;
                            if (sc < bsc) { bsc = sc; bx = tx; by = ty; ba = (int)a; }
                        }
                    }
                    if (ba < 0) { ok = false; break; }
                    const auto& sh = cache.shapes[t][ba];
                    blk.push_back({1, t, bx, by, &sh, {bx, by, bx + sh.base.box.maxX, by + sh.base.box.maxY}});
                    sq.push_back({t, ba});
                }
                if (ok) {
                    double st = computeStepXVec(blk, V9_GAP);
                    if (st < best1Step) { best1Step = st; best1Mode = sm; best1Blk = std::move(blk); best1Seq = std::move(sq); }
                }
            }
            if (std::chrono::steady_clock::now() < dl3) {
                std::vector<FastPlaced> blk; std::vector<std::pair<int, int>> sq; bool ok = true;
                for (int s = 1; s <= 2 && ok; ++s) {
                    for (int t : blkOrders[0]) {
                        if (std::chrono::steady_clock::now() >= dl3) { ok = false; break; }
                        double bsc = 1e18, bx = 0, by = 0; int ba = -1;
                        for (size_t a = 0; a < std::min<size_t>(16, cache.shapes[t].size()); ++a) {
                            double tx, ty;
                            if (findVecBlockPos(cache.shapes[t][a], blk, prob.L, prob.W, V9_GAP, sm, tx, ty)) {
                                double sc = (sm == 0 ? tx + cache.shapes[t][a].base.box.maxX : tx + 0.5 * cache.shapes[t][a].base.box.maxX) + 1e-4 * ty;
                                if (sc < bsc) { bsc = sc; bx = tx; by = ty; ba = (int)a; }
                            }
                        }
                        if (ba < 0) { ok = false; break; }
                        const auto& sh = cache.shapes[t][ba];
                        blk.push_back({s, t, bx, by, &sh, {bx, by, bx + sh.base.box.maxX, by + sh.base.box.maxY}});
                        sq.push_back({t, ba});
                    }
                }
                if (ok) {
                    double st = computeStepXVec(blk, V9_GAP) / 2.0;
                    if (st < best2Step) { best2Step = st; best2Mode = sm; best2Blk = std::move(blk); best2Seq = std::move(sq); }
                }
            }
            if (nMax >= 9 && prob.totalPiecesPerSet <= 20 && std::chrono::steady_clock::now() < dl3) {
                std::vector<FastPlaced> blk; std::vector<std::pair<int, int>> sq; bool ok = true;
                for (int s = 1; s <= 3 && ok; ++s) {
                    for (int t : blkOrders[0]) {
                        if (std::chrono::steady_clock::now() >= dl3) { ok = false; break; }
                        double bsc = 1e18, bx = 0, by = 0; int ba = -1;
                        for (size_t a = 0; a < std::min<size_t>(14, cache.shapes[t].size()); ++a) {
                            double tx, ty;
                            if (findVecBlockPos(cache.shapes[t][a], blk, prob.L, prob.W, V9_GAP, sm, tx, ty)) {
                                double sc = (sm == 0 ? tx + cache.shapes[t][a].base.box.maxX : tx + 0.5 * cache.shapes[t][a].base.box.maxX) + 1e-4 * ty;
                                if (sc < bsc) { bsc = sc; bx = tx; by = ty; ba = (int)a; }
                            }
                        }
                        if (ba < 0) { ok = false; break; }
                        const auto& sh = cache.shapes[t][ba];
                        blk.push_back({s, t, bx, by, &sh, {bx, by, bx + sh.base.box.maxX, by + sh.base.box.maxY}});
                        sq.push_back({t, ba});
                    }
                }
                if (ok) {
                    double st = computeStepXVec(blk, V9_GAP) / 3.0;
                    if (st < best3Step) { best3Step = st; best3Mode = sm; best3Blk = std::move(blk); best3Seq = std::move(sq); }
                }
            }
        }
        if (!best1Blk.empty()) pushCand(tileBlockVec(prob, cache, best1Blk, 1, best1Step), "V11-Block1");
        if (!best2Blk.empty()) pushCand(tileBlockVec(prob, cache, best2Blk, 2, best2Step * 2.0), "V11-Block2");
        if (!best3Blk.empty()) pushCand(tileBlockVec(prob, cache, best3Blk, 3, best3Step * 3.0), "V11-Block3");

        int saK = 1; int saMode = best1Mode; auto curSeq = best1Seq; double saBest = best1Step; std::vector<FastPlaced> saBestBlk = best1Blk;
        if (best2Step < saBest) { saK = 2; saMode = best2Mode; curSeq = best2Seq; saBest = best2Step; saBestBlk = best2Blk; }
        if (best3Step < saBest) { saK = 3; saMode = best3Mode; curSeq = best3Seq; saBest = best3Step; saBestBlk = best3Blk; }
        if (!curSeq.empty() && std::chrono::steady_clock::now() < dl3) {
            double curCost = saBest, T = 8.0;
            while (std::chrono::steady_clock::now() < dl3) {
                auto nextSeq = curSeq;
                if ((rng() % 10) < 6) {
                    int i = rng() % nextSeq.size();
                    int numA = std::min<int>(20, (int)cache.shapes[nextSeq[i].first].size());
                    if (numA > 1) nextSeq[i].second = rng() % numA;
                } else if (nextSeq.size() >= 2) std::swap(nextSeq[rng() % nextSeq.size()], nextSeq[rng() % nextSeq.size()]);
                std::vector<FastPlaced> blk; std::vector<int> tc(prob.types.size(), 0); bool ok = true;
                for (const auto& pr : nextSeq) {
                    if (std::chrono::steady_clock::now() >= dl3) { ok = false; break; }
                    double tx, ty;
                    if (!findVecBlockPos(cache.shapes[pr.first][pr.second], blk, prob.L, prob.W, V9_GAP, saMode, tx, ty)) { ok = false; break; }
                    tc[pr.first]++;
                    int sid = (tc[pr.first] - 1) / prob.types[pr.first].quantity + 1;
                    const auto& sh = cache.shapes[pr.first][pr.second];
                    blk.push_back({sid, pr.first, tx, ty, &sh, {tx, ty, tx + sh.base.box.maxX, ty + sh.base.box.maxY}});
                }
                if (!ok) continue;
                double nc = computeStepXVec(blk, V9_GAP) / saK;
                if (nc < curCost || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-(nc - curCost) / std::max(0.05, T))) {
                    curSeq = std::move(nextSeq); curCost = nc;
                    if (nc < saBest) { saBest = nc; saBestBlk = std::move(blk); }
                }
                T *= 0.95;
            }
            if (!saBestBlk.empty()) pushCand(tileBlockVec(prob, cache, saBestBlk, saK, saBest * saK), "V11-BlockSA");
        }
    }

    // --- PHASE 4 (58% -> 91%): SA-SeqRot + MULTI-TOPOLOGY SPARROW (+ core n+1!) + GLS ---
    auto dl4a = phaseAt(0.61);
    auto dl4 = phaseAt(0.91);
    if (curBestN < nMax && std::chrono::steady_clock::now() < dl4a) {
        auto curOrd = bestSeqOrd; int curN = bestSeqN; double curMx = bestSeqMaxX;
        int curOm = bestSeqMode; bool curCl = bestSeqClean;
        std::vector<int> curBias(prob.types.size(), -1);
        int topBiasK = std::min<int>(6, (int)ordArea.size());
        while (curBestN < nMax && std::chrono::steady_clock::now() < dl4a) {
            auto candOrd = curOrd;
            int candOm = (rng() % 3 == 0) ? (int)(rng() % 5) : curOm;
            bool candCl = (rng() % 4 == 0) ? !curCl : curCl;
            auto candBias = curBias;
            if (rng() % 2 == 0) {
                int t = ordArea[rng() % topBiasK];
                candBias[t] = (rng() % 3 == 0) ? -1 : (int)(rng() % std::min<int>(24, (int)cache.shapes[t].size()));
            } else if (candOrd.size() >= 2) {
                int swaps = 1 + (rng() % 2);
                for (int s = 0; s < swaps; ++s) std::swap(candOrd[rng() % candOrd.size()], candOrd[rng() % candOrd.size()]);
            }
            double mx = 0.0;
            auto fp = packBitSeq1mm(prob, cache, candOrd, candOm, 2, candCl, (rng() % 4 == 0), candBias, dl4a, mx, 24);
            int nn = 0; for (const auto& p : fp) nn = std::max(nn, p.set_id);
            if (nn > curN || (nn == curN && mx < curMx)) {
                curOrd = candOrd; curN = nn; curMx = mx; curOm = candOm; curCl = candCl; curBias = candBias;
                pushCand(std::move(fp), "V11-SA-SeqRot");
            }
        }
    }

    // Phase 4b: Multi-Topology Sparrow Strip-Compress (+ core n+1!) + GLS fallback!
    if (curBestN < nMax && !cands.empty() && std::chrono::steady_clock::now() < dl4) {
        bool freshRetryUsed = false;
        std::vector<double> unitWeights4(prob.types.size(), 1.0);
        for (int pass = 0; pass < 3 && curBestN < nMax && std::chrono::steady_clock::now() < dl4; ++pass) {
            int bestI = 0;
            for (int i = 1; i < (int)cands.size(); ++i)
                if (cands[i].vr.numSets > cands[bestI].vr.numSets ||
                    (cands[i].vr.numSets == cands[bestI].vr.numSets && cands[i].maxX < cands[bestI].maxX)) bestI = i;
            auto seedFP = extractFastPlaced(cands[bestI]);
            if (seedFP.size() == cands[bestI].sol.size()) compact4(prob, cache, seedFP, 1, false, dl4);

            size_t needNext = (size_t)(curBestN + 1) * (size_t)prob.totalPiecesPerSet;
            if (bestStripSeedFP.size() != needNext && !poolCross.empty()) {
                auto dlSeed4 = std::min(dl4, std::chrono::steady_clock::now() + std::chrono::milliseconds(2000));
                bestStripSeedMx = 1e18; bestStripSeedFP.clear();
                {
                    std::vector<FastPlaced> es; double emx = 0.0;
                    if (packSkylineV11(prob, cache, curBestN + 1, crossPairMetas, 6850.0, dlSeed4, es, emx) && emx < bestStripSeedMx) {
                        bestStripSeedMx = emx; bestStripSeedFP = std::move(es);
                    }
                }
                for (int md : {4, 0, 2}) {
                    if (std::chrono::steady_clock::now() >= dlSeed4) break;
                    std::vector<FastPlaced> es; double emx = 0.0;
                    if (packCrossDynColFitV11(prob, cache, curBestN + 1, poolCross, md, 6850.0, unitWeights4, dlSeed4, es, emx) && emx < bestStripSeedMx) {
                        bestStripSeedMx = emx; bestStripSeedFP = std::move(es);
                    }
                }
            }

            std::vector<FastPlaced> fpStrip;
            bool okS = sparrowStripCompress(prob, cache, curBestN + 1, samePairMetas, ordArea,
                                            seedFP, bestPairSeedFP,
                                            (bestStripSeedFP.size() == needNext ? bestStripSeedFP : std::vector<FastPlaced>{}),
                                            (pass == 0 ? bestPartialBF : std::vector<FastPlaced>{}),
                                            (pass == 0 ? bestLeftovers : std::vector<int>{}),
                                            freshRetryUsed, rng, dl4, fpStrip);
            if (okS) {
                std::string tag = (bestStripSeedFP.size() == needNext)
                    ? (cands[bestI].name + " + core n+1") : "V11-SparrowStrip";
                pushCand(std::move(fpStrip), tag);
                bestStripSeedFP.clear(); bestStripSeedMx = 1e18;
                freshRetryUsed = false;
            } else {
                double remMs4 = std::chrono::duration<double, std::milli>(dl4 - std::chrono::steady_clock::now()).count();
                if (!freshRetryUsed && remMs4 > 4000.0) {
                    freshRetryUsed = true;
                    continue;
                }
                break;
            }
        }
        if (curBestN < nMax && std::chrono::steady_clock::now() < dl4) {
            int bestI = 0;
            for (int i = 1; i < (int)cands.size(); ++i)
                if (cands[i].vr.numSets > cands[bestI].vr.numSets ||
                    (cands[i].vr.numSets == cands[bestI].vr.numSets && cands[i].maxX < cands[bestI].maxX)) bestI = i;
            auto fp = extractFastPlaced(cands[bestI]);
            if (fp.size() == cands[bestI].sol.size()) {
                compact4(prob, cache, fp, 1, true, dl4);
                std::vector<int> extraTypes;
                for (int t : ordArea) for (int q = 0; q < prob.types[t].quantity; ++q) extraTypes.push_back(t);
                if (sparrowGLSRescue(prob, cache, fp, extraTypes, rng, dl4)) {
                    pushCand(std::move(fp), cands[bestI].name + "+SparrowGLS");
                }
            }
        }
    }

    // --- PHASE 5 (90% -> 100%): MULTI-SEED COMPACT4 + CONTACT RESCUE + UPGRADED WINLNS! ---
    auto dl5 = phaseAt(1.00);
    if (curBestN < nMax && !cands.empty()) {
        int bestI = 0;
        for (int i = 1; i < (int)cands.size(); ++i)
            if (cands[i].vr.numSets > cands[bestI].vr.numSets ||
                (cands[i].vr.numSets == cands[bestI].vr.numSets && cands[i].maxX < cands[bestI].maxX)) bestI = i;

        int altI = -1;
        for (int i = 0; i < (int)cands.size(); ++i) {
            if (i == bestI || cands[i].vr.numSets != curBestN) continue;
            if (cands[i].name != cands[bestI].name &&
                (altI < 0 || cands[i].maxX < cands[altI].maxX)) altI = i;
        }
        std::vector<int> seedIdxs = {bestI};
        if (altI >= 0) seedIdxs.push_back(altI);

        for (size_t si = 0; si < seedIdxs.size() && curBestN < nMax && std::chrono::steady_clock::now() < dl5; ++si) {
            int sIdx = seedIdxs[si];
            auto fp = extractFastPlaced(cands[sIdx]);
            if (fp.size() != cands[sIdx].sol.size()) continue;

            compact4(prob, cache, fp, (fp.size() > 350 ? 1 : 2), true, dl5);
            {
                auto fpSave = fp;
                pushCand(std::move(fpSave), cands[sIdx].name + "+compact4");
            }

            if (curBestN < nMax && std::chrono::steady_clock::now() < dl5) {
                BitCanvas1mm canvas; XBuckets grid; grid.rebuild(fp);
                std::vector<int> seen(fp.size() + 200, 0); int stp = 0;
                for (const auto& p : fp) canvas.stampCoreScanline(*p.shape, p.dx, p.dy);
                auto fpTry = fp; int sid = curBestN + 1;
                std::vector<int> extraOrder;
                for (int t : ordArea) for (int q = 0; q < prob.types[t].quantity; ++q) extraOrder.push_back(t);
                bool okExtra = true;
                for (int t : extraOrder) {
                    if (std::chrono::steady_clock::now() >= dl5) { okExtra = false; break; }
                    double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = 6000;
                    for (size_t a = 0; a < std::min<size_t>(32, cache.shapes[t].size()); ++a) {
                        const auto& sh = cache.shapes[t][a];
                        double tx, ty; int st0 = 0;
                        if (findSubMmPosFast(sh, canvas, fpTry, grid, seen, stp, prob.L, prob.W, st0, blim, dl5, tx, ty)) {
                            double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, 2, false);
                            if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!bsh) { okExtra = false; break; }
                    int idx = (int)fpTry.size();
                    AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                    fpTry.push_back({sid, t, bx, by, bsh, wb});
                    grid.add(idx, wb); canvas.stampCoreScanline(*bsh, bx, by);
                }
                if (okExtra) { reassignSetIds(prob, fpTry); pushCand(std::move(fpTry), cands[sIdx].name + "+Contact4Rescue"); }
            }

            auto subDL = (si == 0 && seedIdxs.size() > 1)
                ? std::min(dl5, std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::milliseconds>((dl5 - std::chrono::steady_clock::now()) * 6 / 10))
                : dl5;
            if (curBestN < nMax && std::chrono::steady_clock::now() < subDL) {
                double maxXAll = 0.0;
                for (const auto& p : fp) maxXAll = std::max(maxXAll, p.box.maxX);
                double avgSetLen = (curBestN > 0) ? (maxXAll / curBestN) : 1000.0;
                double baseSpan = std::max(1300.0, std::min(2700.0, 2.25 * avgSetLen));

                int lnsMaxRuined = std::max(90, 2 * prob.totalPiecesPerSet + 6);
                int lnsIter = 0;
                while (curBestN < nMax && std::chrono::steady_clock::now() < subDL && lnsIter < 44) {
                    bool isMiddleCut = (lnsIter % 3 == 2 && maxXAll > baseSpan + 600.0);
                    double curSpan = (lnsIter % 2 == 1) ? std::max(1000.0, 0.72 * baseSpan) : baseSpan;
                    double winR = isMiddleCut ? std::uniform_real_distribution<double>(curSpan, maxXAll - 300.0)(rng) : maxXAll;
                    double winL = std::max(0.0, winR - curSpan);

                    std::vector<FastPlaced> kept;
                    std::vector<int> ruined;
                    for (const auto& p : fp) {
                        bool inWin = isMiddleCut ? (p.box.minX >= winL && p.box.maxX <= winR) : (p.box.minX >= winL);
                        if (!inWin) kept.push_back(p);
                        else ruined.push_back(p.type_idx);
                    }
                    for (int t = 0; t < (int)prob.types.size(); ++t)
                        for (int q = 0; q < prob.types[t].quantity; ++q) ruined.push_back(t);

                    if (!ruined.empty() && (int)ruined.size() <= lnsMaxRuined) {
                        if (isMiddleCut && kept.size() >= 10) {
                            compact4(prob, cache, kept, 1, false, subDL);
                        }
                        std::sort(ruined.begin(), ruined.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });
                        if (lnsIter % 4 == 1) {
                            std::sort(ruined.begin(), ruined.end(), [&](int a, int b) {
                                auto d = [&](int t) { return std::max(cache.shapes[t][0].base.box.width(), cache.shapes[t][0].base.box.height()); };
                                return d(a) > d(b);
                            });
                        } else if (lnsIter % 4 >= 2) {
                            int bigCnt = (int)ruined.size() / 2;
                            std::shuffle(ruined.begin(), ruined.begin() + std::max(1, bigCnt), rng);
                            if (bigCnt < (int)ruined.size()) std::shuffle(ruined.begin() + bigCnt, ruined.end(), rng);
                        }

                        BitCanvas1mm cCopy;
                        XBuckets lnsGrid; lnsGrid.rebuild(kept);
                        std::vector<int> lnsSeen(kept.size() + ruined.size() + 50, 0);
                        int lnsStamp = 0;
                        for (const auto& p : kept) cCopy.stampCoreScanline(*p.shape, p.dx, p.dy);
                        auto fpTail = kept;
                        std::vector<std::vector<int>> stGx(prob.types.size());
                        int minGxHint = isMiddleCut ? 0 : std::max(0, (int)std::floor(winL) - 100);
                        for (size_t t = 0; t < prob.types.size(); ++t) stGx[t].assign(cache.shapes[t].size(), minGxHint);

                        static const int LNS_OMS[4] = {0, 3, 2, 4};
                        int om = LNS_OMS[lnsIter % 4];
                        bool clean = (lnsIter % 5 == 0);
                        bool okTail = true;
                        for (size_t ri = 0; ri < ruined.size(); ++ri) {
                            if (std::chrono::steady_clock::now() >= subDL) { okTail = false; break; }
                            int t = ruined[ri];
                            double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = 6000;
                            for (size_t a = 0; a < std::min<size_t>(22, cache.shapes[t].size()); ++a) {
                                if (clean && !cache.shapes[t][a].isCleanAngle) continue;
                                double tx, ty;
                                if (findSubMmPosFast(cache.shapes[t][a], cCopy, fpTail, lnsGrid, lnsSeen, lnsStamp,
                                                     prob.L, prob.W, stGx[t][a], blim, subDL, tx, ty)) {
                                    double sc = evalBitObj(tx, ty, cache.shapes[t][a].base.box.maxX, cache.shapes[t][a].base.box.maxY, prob.W, om, false);
                                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[t][a]; blim = std::min(6000, (int)std::ceil(bsc) + 2); }
                                }
                            }
                            if (!bsh) { okTail = false; break; }
                            int pid = (int)fpTail.size();
                            AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                            fpTail.push_back({1, t, bx, by, bsh, wb});
                            lnsGrid.add(pid, wb);
                            cCopy.stampCoreScanline(*bsh, bx, by);
                        }
                        if (okTail) {
                            reassignSetIds(prob, fpTail);
                            compact4(prob, cache, fpTail, 1, false, subDL);
                            pushCand(std::move(fpTail), cands[sIdx].name + "+WinLNS");
                            break;
                        }
                    }
                    lnsIter++;
                }
            }
        }
    }

    int bestIdx = -1;
    for (int i = 0; i < (int)cands.size(); ++i) {
        if (bestIdx < 0 || cands[i].vr.numSets > cands[bestIdx].vr.numSets ||
            (cands[i].vr.numSets == cands[bestIdx].vr.numSets && cands[i].maxX < cands[bestIdx].maxX)) {
            bestIdx = i;
        }
    }
    if (bestIdx < 0) return {};
    chosenAlgo = cands[bestIdx].name;
    return std::move(cands[bestIdx].sol);
}

struct FileReport {
    int idx = 0, n = 0, nMax = 0;
    double util = 0.0, wa = 0.0, ms = 0.0;
    bool valid = false;
    std::string algo;
};

#ifndef V11_NO_MAIN
int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: v11_solver <input_dir> <output_dir> <start_idx> <end_idx> [budget_sec]\n";
        return 1;
    }
    std::string inDir = argv[1];
    std::string outDir = argv[2];
    std::vector<int> ids;
    std::string arg3 = argv[3];
    if (arg3.find(',') != std::string::npos) {
        std::stringstream ss(arg3); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::stoi(tok));
    } else {
        int startIdx = std::stoi(argv[3]);
        int endIdx = (argc >= 5) ? std::stoi(argv[4]) : startIdx;
        for (int idx = startIdx; idx <= endIdx; ++idx) ids.push_back(idx);
    }
    int startIdx = ids.front(), endIdx = ids.back();
    double budgetSec = (argc >= 6) ? std::stod(argv[5]) : 45.0;
    if (arg3.find(',') != std::string::npos && argc >= 5) budgetSec = std::stod(argv[4]);
    fs::create_directories(outDir);

    int count = (int)ids.size();
    std::vector<FileReport> reports(count);
    auto wallT0 = std::chrono::steady_clock::now();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) {
        int idx = ids[k];
        std::ostringstream inName, outName;
        inName << inDir << "/set_" << std::setw(6) << std::setfill('0') << idx << ".json";
        outName << outDir << "/set_" << std::setw(6) << std::setfill('0') << idx << ".json";

        auto t0 = std::chrono::steady_clock::now();
        Problem prob = loadProblem(inName.str());
        FastCache cache;
        cache.build(prob);
        int nMax = (int)(prob.L * prob.W / prob.setArea);

        std::string algoName;
        auto sol = solveV11(prob, cache, t0, budgetSec, algoName);
        auto vr = verifySolution(prob, sol);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (vr.valid) writeSolutionJson(prob, sol, outName.str());
        else algoName = "INVALID(" + vr.error + ")";

        reports[k] = {idx, vr.numSets, nMax, vr.utilization * 100.0, vr.wasteArea, ms, vr.valid, algoName};
    }

    auto wallT1 = std::chrono::steady_clock::now();
    double wallSec = std::chrono::duration<double>(wallT1 - wallT0).count();

    long long totalSets = 0, totalNMax = 0;
    double totalWaste = 0.0, sumUtil = 0.0, sumMs = 0.0;
    double minUtil = 100.0, maxUtil = 0.0;
    int validCnt = 0;
    for (const auto& r : reports) {
        std::cout << "set_" << std::setw(6) << std::setfill('0') << r.idx
                  << " | n=" << std::setw(2) << std::setfill(' ') << r.n
                  << "/" << std::setw(2) << r.nMax
                  << " | Util=" << std::fixed << std::setprecision(2) << r.util << "%"
                  << " | WA=" << std::setprecision(0) << r.wa
                  << " | Algo=" << r.algo
                  << " | Time=" << std::setprecision(0) << r.ms << "ms\n";
        sumMs += r.ms; totalNMax += r.nMax;
        if (r.valid) {
            validCnt++; totalSets += r.n; totalWaste += r.wa; sumUtil += r.util;
            minUtil = std::min(minUtil, r.util); maxUtil = std::max(maxUtil, r.util);
        } else totalWaste += 9000000.0;
    }

    std::cout << "\n=== SUMMARY (" << startIdx << ".." << endIdx << ") ===\n";
    std::cout << "Valid: " << validCnt << "/" << count
              << " | Total n: " << totalSets << "/" << totalNMax
              << " (" << std::fixed << std::setprecision(2) << (100.0 * totalSets / std::max(1LL, totalNMax)) << "%)"
              << " | Util TB: " << (sumUtil / std::max(1, count)) << "%"
              << " | Min: " << minUtil << "% | Max: " << maxUtil << "%"
              << " | Avg Waste: " << std::setprecision(0) << (totalWaste / std::max(1, count))
              << " | Avg Time/file: " << std::setprecision(1) << (sumMs / std::max(1, count)) << " ms"
              << " | Wall Time: " << std::setprecision(2) << wallSec << " s\n";
    return 0;
}
#endif
