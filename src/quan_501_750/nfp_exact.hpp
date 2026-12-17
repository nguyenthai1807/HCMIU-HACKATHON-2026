#pragma once
// Exact Analytic NFP-Ray Horizontal X-Interval Engine, Y-Edge Acceleration,
// 1D Height-Knapsack Lookahead, and Exact Periodic Block Shift Calculator.

#ifndef V11_NO_MAIN
// Expects common.hpp + FastShape + XBuckets + fastPolySeparated to be included first.
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct XInterval {
    double lo = 0.0, hi = 0.0;
};

struct EdgeYAccel {
    static constexpr int NY = 16;
    double invBucketH = 1.0;
    double maxY = 0.0;
    std::vector<int> edgeBuckets[NY];
    std::vector<int> vertBuckets[NY];

    void build(const FastShape& sh) {
        for (int b = 0; b < NY; ++b) {
            edgeBuckets[b].clear();
            vertBuckets[b].clear();
        }
        maxY = std::max(1.0, sh.base.box.maxY);
        invBucketH = NY / maxY;
        for (int i = 0; i < (int)sh.edges.size(); ++i) {
            const auto& e = sh.edges[i];
            int b0 = std::max(0, std::min(NY - 1, (int)std::floor((e.minY - 1.5) * invBucketH)));
            int b1 = std::max(0, std::min(NY - 1, (int)std::floor((e.maxY + 1.5) * invBucketH)));
            for (int b = b0; b <= b1; ++b) edgeBuckets[b].push_back(i);
        }
        for (int i = 0; i < (int)sh.base.verts.size(); ++i) {
            int b = std::max(0, std::min(NY - 1, (int)std::floor(sh.base.verts[i].y * invBucketH)));
            vertBuckets[b].push_back(i);
        }
    }
};

struct NFPCache {
    std::vector<std::vector<EdgeYAccel>> accels;
    std::vector<const FastShape*> masterBases;
    std::vector<size_t> masterSizes;
    std::unordered_map<const FastShape*, EdgeYAccel> extraAccels;

    void build(const FastCache& cache) {
        accels.resize(cache.shapes.size());
        masterBases.resize(cache.shapes.size(), nullptr);
        masterSizes.resize(cache.shapes.size(), 0);
        for (size_t t = 0; t < cache.shapes.size(); ++t) {
            accels[t].resize(cache.shapes[t].size());
            masterBases[t] = cache.shapes[t].empty() ? nullptr : &cache.shapes[t][0];
            masterSizes[t] = cache.shapes[t].size();
            for (size_t a = 0; a < cache.shapes[t].size(); ++a) {
                accels[t][a].build(cache.shapes[t][a]);
            }
        }
    }
    void buildExtras(const FastCache& cache) {
        extraAccels.reserve(cache.extraShapes.size() * 2 + 16);
        for (const auto& es : cache.extraShapes) {
            auto it = extraAccels.find(&es);
            if (it == extraAccels.end()) {
                EdgeYAccel ea;
                ea.build(es);
                extraAccels.emplace(&es, std::move(ea));
            }
        }
    }
};

inline bool capsuleSliceX(double px, double pyw, const Pt& q0, const Pt& q1, double G, XInterval& out) {
    double minYq = std::min(q0.y, q1.y) - G;
    double maxYq = std::max(q0.y, q1.y) + G;
    if (pyw < minYq || pyw > maxYq) return false;

    double lo = 1e18, hi = -1e18;
    bool hasAny = false;
    double G2 = G * G;

    auto addDisk = [&](const Pt& q) {
        double dy = pyw - q.y;
        double d2 = G2 - dy * dy;
        if (d2 >= 0.0) {
            double rx = std::sqrt(d2);
            double c = q.x - px;
            lo = std::min(lo, c - rx);
            hi = std::max(hi, c + rx);
            hasAny = true;
        }
    };
    addDisk(q0);
    addDisk(q1);

    double dx = q1.x - q0.x;
    double dy = q1.y - q0.y;
    double len2 = dx * dx + dy * dy;
    if (len2 > 1e-16) {
        if (std::abs(dy) <= 1e-10) {
            if (std::abs(pyw - q0.y) <= G) {
                double s0 = std::min(q0.x, q1.x) - px;
                double s1 = std::max(q0.x, q1.x) - px;
                lo = std::min(lo, s0);
                hi = std::max(hi, s1);
                hasAny = true;
            }
        } else {
            double len = std::sqrt(len2);
            double u = (pyw - q0.y) / dy;
            double xc = q0.x + u * dx;
            double hw = G * len / std::abs(dy);
            double sx0 = xc - hw, sx1 = xc + hw;
            if (std::abs(dx) <= 1e-10) {
                double py0 = std::min(q0.y, q1.y), py1 = std::max(q0.y, q1.y);
                if (pyw >= py0 - 1e-9 && pyw <= py1 + 1e-9) {
                    lo = std::min(lo, sx0 - px);
                    hi = std::max(hi, sx1 - px);
                    hasAny = true;
                }
            } else {
                double C = (pyw - q0.y) * dy;
                double a0 = q0.x - C / dx;
                double a1 = q0.x + (len2 - C) / dx;
                double px0 = std::min(a0, a1);
                double px1 = std::max(a0, a1);
                double ilo = std::max(sx0, px0);
                double ihi = std::min(sx1, px1);
                if (ilo <= ihi + 1e-9) {
                    lo = std::min(lo, ilo - px);
                    hi = std::max(hi, ihi - px);
                    hasAny = true;
                }
            }
        }
    }
    if (!hasAny) return false;
    out = {lo - 1e-5, hi + 1e-5};
    return true;
}

inline void collectObstacleForbiddenX(const FastShape& A, const EdgeYAccel* accelA, double y,
                                      const FastShape& B, const EdgeYAccel* accelB, double bx, double by,
                                      double G, std::vector<XInterval>& out) {
    if (y + A.base.box.maxY + G < by || by + B.base.box.maxY + G < y) return;

    const auto& vA = A.base.verts;
    const auto& eA = A.edges;
    const auto& vB = B.base.verts;
    const auto& eB = B.edges;

    // 1. Vertex of A vs Edges of B (plus edge-edge crossings)
    double locMinY_B = y - by - G;
    double locMaxY_B = y + A.base.box.maxY - by + G;
    if (accelB && accelA) {
        for (int ia = 0; ia < (int)vA.size(); ++ia) {
            double pyw = vA[ia].y + y;
            double relY = pyw - by;
            if (relY < -G || relY > B.base.box.maxY + G) continue;
            int b = std::max(0, std::min(EdgeYAccel::NY - 1, (int)std::floor(relY * accelB->invBucketH)));
            for (int jb : accelB->edgeBuckets[b]) {
                const auto& eb = eB[jb];
                if (relY < eb.minY - G || relY > eb.maxY + G) continue;
                XInterval iv;
                if (capsuleSliceX(vA[ia].x, pyw, {eb.a.x + bx, eb.a.y + by}, {eb.b.x + bx, eb.b.y + by}, G, iv))
                    out.push_back(iv);
            }
        }
        // 2. Vertex of B vs Edges of A (negated shift)
        for (int ib = 0; ib < (int)vB.size(); ++ib) {
            double qyw = vB[ib].y + by;
            double relY = qyw - y;
            if (relY < -G || relY > A.base.box.maxY + G) continue;
            int b = std::max(0, std::min(EdgeYAccel::NY - 1, (int)std::floor(relY * accelA->invBucketH)));
            double qxw = vB[ib].x + bx;
            for (int ja : accelA->edgeBuckets[b]) {
                const auto& ea = eA[ja];
                if (relY < ea.minY - G || relY > ea.maxY + G) continue;
                XInterval iv;
                if (capsuleSliceX(qxw, relY, ea.a, ea.b, G, iv))
                    out.push_back({-iv.hi, -iv.lo});
            }
        }
        // 3. Transverse Edge-Edge Crossings
        int b0 = std::max(0, std::min(EdgeYAccel::NY - 1, (int)std::floor(locMinY_B * accelB->invBucketH)));
        int b1 = std::max(0, std::min(EdgeYAccel::NY - 1, (int)std::floor(locMaxY_B * accelB->invBucketH)));
        for (int ia = 0; ia < (int)eA.size(); ++ia) {
            const auto& ea = eA[ia];
            double ya0 = ea.minY + y, ya1 = ea.maxY + y;
            if (ya1 < by || ya0 > by + B.base.box.maxY) continue;
            if (std::abs(ea.a.y - ea.b.y) <= 1e-10) continue;
            double invDyA = 1.0 / (ea.b.y - ea.a.y);
            int ba0 = std::max(0, std::min(EdgeYAccel::NY - 1, (int)std::floor((ya0 - by) * accelB->invBucketH)));
            int ba1 = std::max(0, std::min(EdgeYAccel::NY - 1, (int)std::floor((ya1 - by) * accelB->invBucketH)));
            for (int b = ba0; b <= ba1; ++b) {
                for (int jb : accelB->edgeBuckets[b]) {
                    const auto& eb = eB[jb];
                    if (std::abs(eb.a.y - eb.b.y) <= 1e-10) continue;
                    double yLo = std::max(ya0, eb.minY + by);
                    double yHi = std::min(ya1, eb.maxY + by);
                    if (yLo > yHi + 1e-9) continue;
                    double invDyB = 1.0 / (eb.b.y - eb.a.y);
                    double xa0 = ea.a.x + (yLo - (ea.a.y + y)) * (ea.b.x - ea.a.x) * invDyA;
                    double xa1 = ea.a.x + (yHi - (ea.a.y + y)) * (ea.b.x - ea.a.x) * invDyA;
                    double xb0 = eb.a.x + bx + (yLo - (eb.a.y + by)) * (eb.b.x - eb.a.x) * invDyB;
                    double xb1 = eb.a.x + bx + (yHi - (eb.a.y + by)) * (eb.b.x - eb.a.x) * invDyB;
                    double d0 = xb0 - xa0, d1 = xb1 - xa1;
                    out.push_back({std::min(d0, d1) - 1e-4, std::max(d0, d1) + 1e-4});
                }
            }
        }
        (void)b0; (void)b1;
    } else {
        for (const auto& va : vA) {
            double pyw = va.y + y;
            for (const auto& eb : eB) {
                if (pyw < eb.minY + by - G || pyw > eb.maxY + by + G) continue;
                XInterval iv;
                if (capsuleSliceX(va.x, pyw, {eb.a.x + bx, eb.a.y + by}, {eb.b.x + bx, eb.b.y + by}, G, iv))
                    out.push_back(iv);
            }
        }
        for (const auto& vb : vB) {
            double qyw = vb.y + by - y;
            double qxw = vb.x + bx;
            for (const auto& ea : eA) {
                if (qyw < ea.minY - G || qyw > ea.maxY + G) continue;
                XInterval iv;
                if (capsuleSliceX(qxw, qyw, ea.a, ea.b, G, iv))
                    out.push_back({-iv.hi, -iv.lo});
            }
        }
        for (const auto& ea : eA) {
            if (std::abs(ea.a.y - ea.b.y) <= 1e-10) continue;
            double ya0 = ea.minY + y, ya1 = ea.maxY + y;
            double invDyA = 1.0 / (ea.b.y - ea.a.y);
            for (const auto& eb : eB) {
                if (std::abs(eb.a.y - eb.b.y) <= 1e-10) continue;
                double yLo = std::max(ya0, eb.minY + by);
                double yHi = std::min(ya1, eb.maxY + by);
                if (yLo > yHi + 1e-9) continue;
                double invDyB = 1.0 / (eb.b.y - eb.a.y);
                double xa0 = ea.a.x + (yLo - (ea.a.y + y)) * (ea.b.x - ea.a.x) * invDyA;
                double xa1 = ea.a.x + (yHi - (ea.a.y + y)) * (ea.b.x - ea.a.x) * invDyA;
                double xb0 = eb.a.x + bx + (yLo - (eb.a.y + by)) * (eb.b.x - eb.a.x) * invDyB;
                double xb1 = eb.a.x + bx + (yHi - (eb.a.y + by)) * (eb.b.x - eb.a.x) * invDyB;
                double d0 = xb0 - xa0, d1 = xb1 - xa1;
                out.push_back({std::min(d0, d1) - 1e-4, std::max(d0, d1) + 1e-4});
            }
        }
    }
}

inline void collectStaticYLevels(double shH, double W, double minX, double maxX, double gap,
                                 const std::vector<FastPlaced>& placed,
                                 std::vector<double>& yOut, double gridStep = 10.0) {
    yOut.clear();
    double maxY = W - shH;
    if (maxY < -1e-9) return;
    maxY = std::max(0.0, maxY);
    yOut.push_back(0.0);
    yOut.push_back(maxY);
    if (gridStep > 0.0) {
        for (double y = gridStep; y < maxY - 0.5; y += gridStep) yOut.push_back(y);
    }
    for (const auto& p : placed) {
        if (p.box.maxX < minX - gap - 2.0 || p.box.minX > maxX + gap + 2.0) continue;
        double yUp = p.box.maxY + gap;
        if (yUp > 0.01 && yUp < maxY - 0.01) yOut.push_back(yUp);
        double yDn = p.box.minY - shH - gap;
        if (yDn > 0.01 && yDn < maxY - 0.01) yOut.push_back(yDn);
    }
    std::sort(yOut.begin(), yOut.end());
    size_t w = 0;
    for (size_t i = 0; i < yOut.size(); ++i) {
        if (w == 0 || yOut[i] - yOut[w - 1] > 0.12) yOut[w++] = yOut[i];
    }
    yOut.resize(w);
}

inline bool findExactMinXAtY(const FastShape& sh, const EdgeYAccel* accelA, double y,
                             const std::vector<FastPlaced>& placed, const XBuckets& grid,
                             const NFPCache* nfpCache, int typeIdx,
                             double L, double W, double xMin, double xMax,
                             std::vector<int>& seen, int& stamp,
                             double& outX, int ignoreIdx = -1) {
    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
    xMin = std::max(0.0, xMin);
    xMax = std::min(xMax, L - sw);
    if (xMin > xMax + 1e-9 || y < -1e-9 || y + shh > W + 1e-9) return false;
    y = std::max(0.0, std::min(W - shh, y));

    thread_local std::vector<XInterval> ivs;
    ivs.clear();

    double gap = V9_GAP + 1.5e-4;
    int b0 = std::max(0, (int)std::floor((xMin - gap) / XBuckets::BUCKET_W));
    int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((xMax + sw + gap) / XBuckets::BUCKET_W));
    ++stamp;
    for (int b = b0; b <= b1; ++b) {
        for (int j : grid.buckets[b]) {
            if (j == ignoreIdx || seen[j] == stamp) continue;
            seen[j] = stamp;
            const auto& pj = placed[j];
            if (pj.box.maxY + gap < y || pj.box.minY - gap > y + shh) continue;
            if (pj.box.maxX + gap < xMin || pj.box.minX - gap > xMax + sw) continue;
            const EdgeYAccel* accelB = nullptr;
            if (nfpCache && pj.type_idx >= 0 && pj.type_idx < (int)nfpCache->accels.size()) {
                for (size_t a = 0; a < nfpCache->accels[pj.type_idx].size(); ++a) {
                    // shapes vector indices align with accels vector if standard shape
                    (void)a;
                }
            }
            (void)accelB;
            collectObstacleForbiddenX(sh, accelA, y, *pj.shape, nullptr, pj.dx, pj.dy, gap, ivs);
        }
    }
    (void)typeIdx;

    if (ivs.empty()) {
        if (grid.valid(sh, xMin, y, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) {
            outX = xMin; return true;
        }
    }

    std::sort(ivs.begin(), ivs.end(), [](const XInterval& a, const XInterval& b) {
        return a.lo < b.lo;
    });

    double curX = xMin;
    for (const auto& iv : ivs) {
        if (iv.hi <= curX) continue;
        if (iv.lo > xMax) break;
        if (iv.lo > curX + 1e-6) {
            double tryX = curX;
            if (tryX <= xMax && grid.valid(sh, tryX, y, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) {
                outX = tryX;
                return true;
            }
        }
        if (iv.hi + 2e-5 > curX) curX = iv.hi + 2e-5;
        if (curX > xMax + 1e-9) return false;
    }
    if (curX <= xMax + 1e-9) {
        curX = std::min(xMax, curX);
        if (grid.valid(sh, curX, y, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) {
            outX = curX;
            return true;
        }
    }
    return false;
}

// Fast lookup overload that extracts accelB directly via pointer difference from shapes vector!
inline const EdgeYAccel* findAccelPtr(const FastCache& cache, const NFPCache* nfpCache, int typeIdx, const FastShape* sh) {
    if (!nfpCache || typeIdx < 0 || typeIdx >= (int)nfpCache->accels.size() || !sh) return nullptr;
    if (typeIdx < (int)nfpCache->masterBases.size() && nfpCache->masterBases[typeIdx]) {
        const FastShape* mbase = nfpCache->masterBases[typeIdx];
        size_t msz = nfpCache->masterSizes[typeIdx];
        if (sh >= mbase && sh < mbase + msz) {
            return &nfpCache->accels[typeIdx][(size_t)(sh - mbase)];
        }
    }
    if (typeIdx < (int)cache.shapes.size() && !cache.shapes[typeIdx].empty()) {
        const auto& vec = cache.shapes[typeIdx];
        const FastShape* base = &vec[0];
        if (sh >= base && sh < base + vec.size()) {
            size_t idx = (size_t)(sh - base);
            if (idx < nfpCache->accels[typeIdx].size()) return &nfpCache->accels[typeIdx][idx];
        }
    }
    if (!nfpCache->extraAccels.empty()) {
        auto it = nfpCache->extraAccels.find(sh);
        if (it != nfpCache->extraAccels.end()) return &it->second;
    }
    return nullptr;
}

inline bool findExactMinXAtYFast(const FastShape& sh, const FastCache& cache, const NFPCache& nfpCache,
                                 int typeIdx, double y, const std::vector<FastPlaced>& placed,
                                 const XBuckets& grid, double L, double W, double xMin, double xMax,
                                 std::vector<int>& seen, int& stamp, double& outX, int ignoreIdx = -1) {
    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
    xMin = std::max(0.0, xMin);
    xMax = std::min(xMax, L - sw);
    if (xMin > xMax + 1e-9 || y < -1e-9 || y + shh > W + 1e-9) return false;
    y = std::max(0.0, std::min(W - shh, y));

    const EdgeYAccel* accelA = findAccelPtr(cache, &nfpCache, typeIdx, &sh);
    thread_local std::vector<XInterval> ivs;
    ivs.clear();

    double gap = V9_GAP + 1.5e-4;
    int b0 = std::max(0, (int)std::floor((xMin - gap) / XBuckets::BUCKET_W));
    int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((xMax + sw + gap) / XBuckets::BUCKET_W));
    ++stamp;
    for (int b = b0; b <= b1; ++b) {
        for (int j : grid.buckets[b]) {
            if (j == ignoreIdx || seen[j] == stamp) continue;
            seen[j] = stamp;
            const auto& pj = placed[j];
            if (pj.box.maxY + gap < y || pj.box.minY - gap > y + shh) continue;
            if (pj.box.maxX + gap < xMin || pj.box.minX - gap > xMax + sw) continue;
            const EdgeYAccel* accelB = findAccelPtr(cache, &nfpCache, pj.type_idx, pj.shape);
            collectObstacleForbiddenX(sh, accelA, y, *pj.shape, accelB, pj.dx, pj.dy, gap, ivs);
        }
    }

    if (ivs.empty()) {
        outX = xMin;
        return grid.valid(sh, xMin, y, placed, L, W, V9_GAP, seen, stamp, ignoreIdx);
    }

    std::sort(ivs.begin(), ivs.end(), [](const XInterval& a, const XInterval& b) {
        return a.lo < b.lo;
    });

    double curX = xMin;
    for (const auto& iv : ivs) {
        if (iv.hi <= curX) continue;
        if (iv.lo > xMax) break;
        if (iv.lo > curX + 1e-6) {
            if (grid.valid(sh, curX, y, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) {
                outX = curX;
                return true;
            }
        }
        if (iv.hi + 2e-5 > curX) curX = iv.hi + 2e-5;
        if (curX > xMax + 1e-9) return false;
    }
    if (curX <= xMax + 1e-9) {
        curX = std::min(xMax, curX);
        if (grid.valid(sh, curX, y, placed, L, W, V9_GAP, seen, stamp, ignoreIdx)) {
            outX = curX;
            return true;
        }
    }
    return false;
}

// Compute exact continuous horizontal period between two sets of FastPlaced pieces:
// Minimum delta >= 0 such that translating every piece in B by (+delta, 0) clears A by GAP!
inline double exactBlockShiftX(const std::vector<FastPlaced>& A, const std::vector<FastPlaced>& B,
                               double W, double gap) {
    if (A.empty() || B.empty()) return 0.0;
    double maxShift = 0.0;
    for (int pass = 0; pass < 32; ++pass) {
        bool bumped = false;
        for (const auto& a : A) {
            for (const auto& b : B) {
                if (a.box.maxY + gap <= b.box.minY || b.box.maxY + gap <= a.box.minY) continue;
                double safeUpper = std::max(0.0, a.box.maxX + gap + 0.02 - b.box.minX);
                if (safeUpper <= maxShift) continue;
                AABB sb = b.box; sb.minX += maxShift; sb.maxX += maxShift;
                if (!sb.overlapsGap(a.box, gap)) continue;
                if (fastPolySeparated(*a.shape, a.dx, a.dy, a.box, *b.shape, b.dx + maxShift, b.dy, sb, gap)) continue;
                // Binary search smallest shift in [maxShift, safeUpper] that clears, or advance past collision!
                double lo = maxShift, hi = safeUpper;
                for (int it = 0; it < 20; ++it) {
                    double mid = 0.5 * (lo + hi);
                    AABB mb{b.dx + mid, b.dy, b.dx + mid + b.shape->base.box.maxX, b.dy + b.shape->base.box.maxY};
                    if (!mb.overlapsGap(a.box, gap) ||
                        fastPolySeparated(*a.shape, a.dx, a.dy, a.box, *b.shape, b.dx + mid, b.dy, mb, gap)) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                if (hi > maxShift + 1e-6) {
                    maxShift = hi + 1e-4;
                    bumped = true;
                }
            }
        }
        if (!bumped) break;
    }
    (void)W;
    return maxShift;
}

// Fast 1D Height-Knapsack Bitset over [0..1500] quantized at 5mm bins (300 bins = 5 uint64_t words!)
// Tells ColFit in nanoseconds whether remaining vertical room (W - yEnd) can be cleanly filled by unused items!
struct HeightDP {
    static constexpr int STEP = 5;
    static constexpr int MAXB = 301; // up to 1505mm
    uint64_t reach[5] = {1ULL, 0ULL, 0ULL, 0ULL, 0ULL};

    inline void clear() {
        reach[0] = 1ULL; reach[1] = reach[2] = reach[3] = reach[4] = 0ULL;
    }
    inline void addHeight(int hMm, int maxCopies) {
        if (hMm <= 0 || hMm >= MAXB * STEP) return;
        int b = std::max(1, (hMm + STEP / 2) / STEP);
        int cap = std::min(maxCopies, MAXB / b);
        for (int c = 1; cap > 0; c *= 2) {
            int k = std::min(c, cap);
            cap -= k;
            int sh = k * b;
            if (sh >= MAXB) continue;
            int wShift = sh >> 6, bitShift = sh & 63;
            uint64_t nextW[5] = {reach[0], reach[1], reach[2], reach[3], reach[4]};
            for (int w = 0; w < 5; ++w) {
                if (w + wShift < 5) nextW[w + wShift] |= (reach[w] << bitShift);
                if (bitShift > 0 && w + wShift + 1 < 5) nextW[w + wShift + 1] |= (reach[w] >> (64 - bitShift));
            }
            for (int w = 0; w < 5; ++w) reach[w] |= nextW[w];
        }
    }
    // Returns minimum unfillable waste in mm inside vertical room remH (0..1500)
    inline double bestFillWaste(double remH) const {
        if (remH <= 1.0) return 0.0;
        int topBin = std::min(MAXB - 1, (int)std::floor(remH / STEP));
        for (int b = topBin; b >= 0; --b) {
            if (reach[b >> 6] & (1ULL << (b & 63))) {
                return std::max(0.0, remH - b * STEP);
            }
        }
        return remH;
    }
};

inline bool validMetaAt(const MetaVariant& mv, double dx, double dy,
                        const std::vector<FastPlaced>& placed, const XBuckets& grid,
                        double L, double W, std::vector<int>& seen, int& stamp,
                        int ignoreA = -1, int ignoreB = -1) {
    if (dx < -1e-9 || dy < -1e-9 || dx + mv.w > L + 1e-9 || dy + mv.h > W + 1e-9) return false;
    for (const auto& sp : mv.subs) {
        double sx = dx + sp.relX, sy = dy + sp.relY;
        const FastShape& sh = *sp.shape;
        double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
        if (sx < -1e-9 || sy < -1e-9 || sx + sw > L + 1e-9 || sy + shh > W + 1e-9) return false;
        AABB box{sx, sy, sx + sw, sy + shh};
        int b0 = std::max(0, (int)std::floor((sx - V9_GAP) / XBuckets::BUCKET_W));
        int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((sx + sw + V9_GAP) / XBuckets::BUCKET_W));
        ++stamp;
        for (int b = b0; b <= b1; ++b) {
            for (int idx : grid.buckets[b]) {
                if (idx == ignoreA || idx == ignoreB || seen[idx] == stamp) continue;
                seen[idx] = stamp;
                const auto& p = placed[idx];
                if (!box.overlapsGap(p.box, V9_GAP)) continue;
                if (!fastPolySeparated(sh, sx, sy, box, *p.shape, p.dx, p.dy, p.box, V9_GAP)) return false;
            }
        }
    }
    return true;
}

inline bool findExactMetaMinXAtY(const MetaVariant& mv, const FastCache& cache, const NFPCache& nfpCache,
                                 double y, const std::vector<FastPlaced>& placed, const XBuckets& grid,
                                 double L, double W, double xMin, double xMax,
                                 std::vector<int>& seen, int& stamp, double& outX) {
    if (mv.subs.size() == 1) {
        const auto& sp = mv.subs[0];
        return findExactMinXAtYFast(*sp.shape, cache, nfpCache, sp.typeIdx, y + sp.relY, placed, grid,
                                    L, W, xMin, xMax, seen, stamp, outX);
    }
    xMin = std::max(0.0, xMin);
    xMax = std::min(xMax, L - mv.w);
    if (xMin > xMax + 1e-9 || y < -1e-9 || y + mv.h > W + 1e-9) return false;
    y = std::max(0.0, std::min(W - mv.h, y));

    thread_local std::vector<XInterval> ivs, tmpIvs;
    ivs.clear();
    double gap = V9_GAP + 1.5e-4;

    for (const auto& sp : mv.subs) {
        const FastShape& sh = *sp.shape;
        double sy = y + sp.relY;
        double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
        const EdgeYAccel* accelA = findAccelPtr(cache, &nfpCache, sp.typeIdx, &sh);
        int b0 = std::max(0, (int)std::floor((xMin + sp.relX - gap) / XBuckets::BUCKET_W));
        int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((xMax + sp.relX + sw + gap) / XBuckets::BUCKET_W));
        ++stamp;
        for (int b = b0; b <= b1; ++b) {
            for (int j : grid.buckets[b]) {
                if (seen[j] == stamp) continue;
                seen[j] = stamp;
                const auto& pj = placed[j];
                if (pj.box.maxY + gap < sy || pj.box.minY - gap > sy + shh) continue;
                if (pj.box.maxX + gap < xMin + sp.relX || pj.box.minX - gap > xMax + sp.relX + sw) continue;
                const EdgeYAccel* accelB = findAccelPtr(cache, &nfpCache, pj.type_idx, pj.shape);
                tmpIvs.clear();
                collectObstacleForbiddenX(sh, accelA, sy, *pj.shape, accelB, pj.dx, pj.dy, gap, tmpIvs);
                for (const auto& iv : tmpIvs) {
                    ivs.push_back({iv.lo - sp.relX, iv.hi - sp.relX});
                }
            }
        }
    }

    if (ivs.empty()) {
        outX = xMin;
        return validMetaAt(mv, xMin, y, placed, grid, L, W, seen, stamp);
    }

    std::sort(ivs.begin(), ivs.end(), [](const XInterval& a, const XInterval& b) { return a.lo < b.lo; });
    double curX = xMin;
    for (const auto& iv : ivs) {
        if (iv.hi <= curX) continue;
        if (iv.lo > xMax) break;
        if (iv.lo > curX + 1e-6) {
            if (validMetaAt(mv, curX, y, placed, grid, L, W, seen, stamp)) {
                outX = curX;
                return true;
            }
        }
        if (iv.hi + 2e-5 > curX) curX = iv.hi + 2e-5;
        if (curX > xMax + 1e-9) return false;
    }
    if (curX <= xMax + 1e-9) {
        curX = std::min(xMax, curX);
        if (validMetaAt(mv, curX, y, placed, grid, L, W, seen, stamp)) {
            outX = curX;
            return true;
        }
    }
    return false;
}

inline void buildBandYLevels(double mvH, double yBandMin, double yBandMax, double xMin, double xMax, double gap,
                             const std::vector<FastPlaced>& placed, std::vector<double>& yOut,
                             bool topDown, double gridStep = 14.0) {
    yOut.clear();
    double loY = std::max(0.0, yBandMin);
    double hiY = std::max(loY, yBandMax - mvH);
    if (yBandMin + mvH > yBandMax + 1e-9) return;
    yOut.push_back(loY);
    if (hiY > loY + 0.05) yOut.push_back(hiY);
    if (gridStep > 0.0) {
        for (double y = loY + gridStep; y < hiY - 0.5; y += gridStep) yOut.push_back(y);
    }
    for (const auto& p : placed) {
        if (p.box.maxX < xMin - gap - 2.0 || p.box.minX > xMax + gap + 2.0) continue;
        double yUp = p.box.maxY + gap;
        if (yUp > loY + 0.01 && yUp < hiY - 0.01) yOut.push_back(yUp);
        double yDn = p.box.minY - mvH - gap;
        if (yDn > loY + 0.01 && yDn < hiY - 0.01) yOut.push_back(yDn);
    }
    std::sort(yOut.begin(), yOut.end());
    size_t w = 0;
    for (size_t i = 0; i < yOut.size(); ++i) {
        if (w == 0 || yOut[i] - yOut[w - 1] > 0.15) yOut[w++] = yOut[i];
    }
    yOut.resize(w);
    if (topDown) std::reverse(yOut.begin(), yOut.end());
}
