#pragma once
// IT Hackathon 2026 - V15 Wave-Push + Fast Y-Bucketed + GLS Sparrow Compressor
#include <atomic>
#include <mutex>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>

#ifndef SHARED_PLACED_V15_DEF
#define SHARED_PLACED_V15_DEF
struct SharedPlacedV15 { int set_id, type_idx; double dx, dy, angle; };
#endif

struct YSeg15 {
    double x0, y0, x1, y1; // y0 <= y1
    double minX, maxX;
};

struct FastShapeAccel15 {
    double w = 0.0, h = 0.0;
    double slabMinX[16], slabMaxX[16];
    bool slabHas[16];
    std::vector<YSeg15> segs;
    int bucketStart[17];
    double invBucketH = 1.0;

    static FastShapeAccel15 buildFrom(const RotatedShape& rs) {
        FastShapeAccel15 a;
        a.w = rs.box.maxX;
        a.h = rs.box.maxY;
        for (int s = 0; s < 16; ++s) { a.slabMinX[s] = 1e18; a.slabMaxX[s] = -1e18; a.slabHas[s] = false; }
        double sh = std::max(1e-6, a.h / 16.0);
        a.invBucketH = 16.0 / std::max(1e-6, a.h);

        const auto& pts = rs.verts;
        int nv = (int)pts.size();
        a.segs.reserve(nv);
        for (int i = 0; i < nv; ++i) {
            Pt p = pts[i], q = pts[(i + 1) % nv];
            if (p.y > q.y) std::swap(p, q);
            a.segs.push_back({p.x, p.y, q.x, q.y, std::min(p.x, q.x), std::max(p.x, q.x)});
        }
        std::sort(a.segs.begin(), a.segs.end(), [](const YSeg15& u, const YSeg15& v){ return u.y0 < v.y0; });

        std::vector<double> xs;
        for (int s = 0; s < 16; ++s) {
            double yLo = s * sh, yHi = (s + 1) * sh;
            for (double frac : {0.15, 0.5, 0.85}) {
                double sy = yLo + frac * sh;
                xs.clear();
                for (const auto& sg : a.segs) {
                    if (sg.y0 <= sy && sg.y1 > sy && std::abs(sg.y1 - sg.y0) > 1e-9)
                        xs.push_back(sg.x0 + (sy - sg.y0) * (sg.x1 - sg.x0) / (sg.y1 - sg.y0));
                }
                for (double x : xs) {
                    a.slabMinX[s] = std::min(a.slabMinX[s], x);
                    a.slabMaxX[s] = std::max(a.slabMaxX[s], x);
                    a.slabHas[s] = true;
                }
            }
            for (const auto& sg : a.segs) {
                if (sg.y0 >= yLo && sg.y0 <= yHi) { a.slabMinX[s] = std::min(a.slabMinX[s], sg.x0); a.slabMaxX[s] = std::max(a.slabMaxX[s], sg.x0); a.slabHas[s] = true; }
                if (sg.y1 >= yLo && sg.y1 <= yHi) { a.slabMinX[s] = std::min(a.slabMinX[s], sg.x1); a.slabMaxX[s] = std::max(a.slabMaxX[s], sg.x1); a.slabHas[s] = true; }
            }
            if (!a.slabHas[s]) { a.slabMinX[s] = 0.0; a.slabMaxX[s] = a.w; }
        }
        for (int s = 0; s < 16; ++s) {
            double yLo = s * sh;
            int firstIdx = (int)a.segs.size();
            for (int i = 0; i < (int)a.segs.size(); ++i) {
                if (a.segs[i].y1 >= yLo - 1e-6) { firstIdx = i; break; }
            }
            a.bucketStart[s] = firstIdx;
        }
        a.bucketStart[16] = (int)a.segs.size();
        return a;
    }
};

struct AccelBank15 {
    std::vector<std::vector<FastShapeAccel15>> accels;
    std::unordered_map<const FastShape*, const FastShapeAccel15*> ptrMap;

    void build(const FastCache& cache) {
        accels.resize(cache.shapes.size());
        for (size_t t = 0; t < cache.shapes.size(); ++t) {
            accels[t].resize(cache.shapes[t].size());
            for (size_t a = 0; a < cache.shapes[t].size(); ++a) {
                accels[t][a] = FastShapeAccel15::buildFrom(cache.shapes[t][a].base);
                ptrMap[&cache.shapes[t][a]] = &accels[t][a];
            }
        }
    }
    inline const FastShapeAccel15* get(const FastShape* sh) const {
        auto it = ptrMap.find(sh);
        return (it != ptrMap.end()) ? it->second : nullptr;
    }
};

inline bool exactPolySepFast15(const FastShape& A, const FastShapeAccel15* aAcc, double oxA, double oyA,
                               const FastShape& B, const FastShapeAccel15* bAcc, double oxB, double oyB,
                               double gap) {
    if (oxA + A.base.box.maxX + gap <= oxB || oxB + B.base.box.maxX + gap <= oxA ||
        oyA + A.base.box.maxY + gap <= oyB || oyB + B.base.box.maxY + gap <= oyA)
        return true;

    if (!aAcc || !bAcc) {
        AABB bA{oxA, oyA, oxA + A.base.box.maxX, oyA + A.base.box.maxY};
        AABB bB{oxB, oyB, oxB + B.base.box.maxX, oyB + B.base.box.maxY};
        return fastPolySeparated(A, oxA, oyA, bA, B, oxB, oyB, bB, gap);
    }

    const auto& vA = A.base.verts;
    const auto& vB = B.base.verts;
    if (!vA.empty() && pointInPoly({vA[0].x + oxA, vA[0].y + oyA}, vB, oxB, oyB)) return false;
    if (!vB.empty() && pointInPoly({vB[0].x + oxB, vB[0].y + oyB}, vA, oxA, oyA)) return false;

    double g2 = gap * gap;
    int nB = (int)bAcc->segs.size();
    for (const auto& sA : aAcc->segs) {
        double ay0 = sA.y0 + oyA, ay1 = sA.y1 + oyA;
        double ax0 = sA.x0 + oxA, ax1 = sA.x1 + oxA;
        double minAx = sA.minX + oxA - gap, maxAx = sA.maxX + oxA + gap;
        double minAy = ay0 - gap, maxAy = ay1 + gap;

        int bIdx = (int)std::floor((minAy - oyB) * bAcc->invBucketH);
        if (bIdx < 0) bIdx = 0; else if (bIdx > 15) continue;
        int startJ = bAcc->bucketStart[bIdx];

        for (int j = startJ; j < nB; ++j) {
            const auto& sB = bAcc->segs[j];
            double by0 = sB.y0 + oyB;
            if (by0 > maxAy) break;
            double by1 = sB.y1 + oyB;
            if (by1 < minAy) continue;
            if (sB.maxX + oxB < minAx || sB.minX + oxB > maxAx) continue;

            Pt p1{ax0, ay0}, p2{ax1, ay1}, q1{sB.x0 + oxB, by0}, q2{sB.x1 + oxB, by1};
            if (segsIntersect(p1, p2, q1, q2)) return false;
            if (distSqPointSeg(p1, q1, q2) < g2) return false;
            if (distSqPointSeg(p2, q1, q2) < g2) return false;
            if (distSqPointSeg(q1, p1, p2) < g2) return false;
            if (distSqPointSeg(q2, p1, p2) < g2) return false;
        }
    }
    return true;
}

inline double fastSlabOverlapProxy(const FastShapeAccel15& A, double oxA, double oyA,
                                   const FastShapeAccel15& B, double oxB, double oyB, double gap) {
    if (oxA + A.w + gap <= oxB || oxB + B.w + gap <= oxA ||
        oyA + A.h + gap <= oyB || oyB + B.h + gap <= oyA)
        return 0.0;

    double shA = std::max(1e-6, A.h / 16.0);
    double shB = std::max(1e-6, B.h / 16.0);
    double pen = 0.0;

    int sbMin = std::max(0, (int)std::floor((oyA - gap - oyB) / shB));
    int sbMax = std::min(15, (int)std::floor((oyA + A.h + gap - oyB) / shB));

    for (int sa = 0; sa < 16; ++sa) {
        double ay0 = oyA + sa * shA - gap, ay1 = oyA + (sa + 1) * shA + gap;
        if (ay1 <= oyB || ay0 >= oyB + B.h) continue;
        double ax0 = oxA + A.slabMinX[sa] - gap, ax1 = oxA + A.slabMaxX[sa] + gap;

        int b0 = std::max(sbMin, (int)std::floor((ay0 - oyB) / shB));
        int b1 = std::min(sbMax, (int)std::floor((ay1 - oyB) / shB));
        for (int sb = b0; sb <= b1; ++sb) {
            double bx0 = oxB + B.slabMinX[sb], bx1 = oxB + B.slabMaxX[sb];
            double ox = std::min(ax1, bx1) - std::max(ax0, bx0);
            if (ox <= 0.0) continue;
            double oy = std::min(ay1, oyB + (sb + 1) * shB) - std::max(ay0, oyB + sb * shB);
            if (oy <= 0.0) continue;
            pen += std::min(ox, oy) * (0.25 + 0.05 * std::max(ox, oy));
        }
    }
    return pen;
}

inline bool sparrowStripCompressV15(const Problem& prob, FastCache& cache, const NFPCache& nfpCache,
                                    int targetN, const std::vector<FastPlaced>& startFP,
                                    std::mt19937& rng, std::chrono::steady_clock::time_point dl,
                                    std::vector<FastPlaced>& outFP, double& ioBestMx,
                                    std::vector<SharedPlacedV15>* sharedPOD, std::mutex* mtx,
                                    std::atomic<bool>* stopFlag, long long* outIters = nullptr) {
    if (startFP.empty() || std::chrono::steady_clock::now() >= dl) return false;

    AccelBank15 bank;
    bank.build(cache);

    int M = (int)startFP.size();
    struct Item {
        int typeIdx, setId;
        double x, y;
        int angIdx;
        const FastShape* sh;
        const FastShapeAccel15* acc;
        double w, h;
    };

    std::vector<Item> items(M);
    double curMaxX = 0.0;
    for (int i = 0; i < M; ++i) {
        const auto& fp = startFP[i];
        int t = fp.type_idx;
        int bestA = 0; double bd = 1e9;
        for (int a = 0; a < (int)cache.shapes[t].size(); ++a) {
            double d = std::abs(cache.shapes[t][a].base.angle - (fp.shape ? fp.shape->base.angle : 0.0));
            if (d > PI) d = 2.0 * PI - d;
            if (d < bd) { bd = d; bestA = a; }
        }
        const FastShape* sh = &cache.shapes[t][bestA];
        items[i] = {t, fp.set_id, fp.dx, fp.dy, bestA, sh, bank.get(sh), sh->base.box.maxX, sh->base.box.maxY};
        curMaxX = std::max(curMaxX, items[i].x + items[i].w);
    }

    auto buildFP = [&](const std::vector<Item>& cur) {
        std::vector<FastPlaced> fp; fp.reserve(M);
        for (const auto& it : cur) fp.push_back({it.setId, it.typeIdx, it.x, it.y, it.sh, {it.x, it.y, it.x + it.w, it.y + it.h}});
        return fp;
    };

    struct GridX15 {
        enum { NB = 64 };
        std::vector<int> cols[NB];
        void rebuild(const std::vector<Item>& its) {
            for (int c = 0; c < NB; ++c) cols[c].clear();
            for (int i = 0; i < (int)its.size(); ++i) {
                int c0 = std::max(0, std::min(NB - 1, (int)(its[i].x * 0.005)));
                int c1 = std::max(0, std::min(NB - 1, (int)((its[i].x + its[i].w) * 0.005)));
                for (int c = c0; c <= c1; ++c) cols[c].push_back(i);
            }
        }
    } gx;
    gx.rebuild(items);

    std::vector<int> seen(M + 8, 0); int stamp = 0;
    std::vector<double> glsWt(M, 1.0);
    std::vector<std::vector<int>> adjOv(M);
    int totalOvEdges = 0;

    auto rebuildConflicts = [&]() {
        for (int i = 0; i < M; ++i) adjOv[i].clear();
        totalOvEdges = 0;
        for (int i = 0; i < M; ++i) {
            const auto& A = items[i];
            int c0 = std::max(0, std::min(GridX15::NB - 1, (int)((A.x - 2.0) * 0.005)));
            int c1 = std::max(0, std::min(GridX15::NB - 1, (int)((A.x + A.w + 2.0) * 0.005)));
            stamp++;
            for (int c = c0; c <= c1; ++c) {
                for (int j : gx.cols[c]) {
                    if (j <= i || seen[j] == stamp) continue;
                    seen[j] = stamp;
                    if (!exactPolySepFast15(*A.sh, A.acc, A.x, A.y, *items[j].sh, items[j].acc, items[j].x, items[j].y, V9_GAP)) {
                        adjOv[i].push_back(j);
                        adjOv[j].push_back(i);
                        totalOvEdges++;
                    }
                }
            }
        }
    };
    rebuildConflicts();

    auto moveItem = [&](int idx, double nx, double ny, int nAng, const FastShape* nSh, const FastShapeAccel15* nAcc) {
        for (int nb : adjOv[idx]) {
            auto& v = adjOv[nb];
            v.erase(std::remove(v.begin(), v.end(), idx), v.end());
            totalOvEdges--;
        }
        adjOv[idx].clear();

        items[idx].x = nx; items[idx].y = ny;
        items[idx].angIdx = nAng; items[idx].sh = nSh; items[idx].acc = nAcc;
        items[idx].w = nSh->base.box.maxX; items[idx].h = nSh->base.box.maxY;
        gx.rebuild(items);

        int c0 = std::max(0, std::min(GridX15::NB - 1, (int)((nx - 2.0) * 0.005)));
        int c1 = std::max(0, std::min(GridX15::NB - 1, (int)((nx + items[idx].w + 2.0) * 0.005)));
        stamp++;
        for (int c = c0; c <= c1; ++c) {
            for (int j : gx.cols[c]) {
                if (j == idx || seen[j] == stamp) continue;
                seen[j] = stamp;
                if (!exactPolySepFast15(*nSh, nAcc, nx, ny, *items[j].sh, items[j].acc, items[j].x, items[j].y, V9_GAP)) {
                    adjOv[idx].push_back(j);
                    adjOv[j].push_back(idx);
                    totalOvEdges++;
                }
            }
        }
    };

    // Strict hardCap check: NEVER allow nx + w > xCap!
    auto evalCandidateStrict = [&](int idx, double nx, double ny, const FastShape* sh, const FastShapeAccel15* acc,
                                   double xCap, int& outExactOv, double cutPen = 1e18) -> double {
        double w = sh->base.box.maxX, h = sh->base.box.maxY;
        if (nx < 0.0 || ny < 0.0 || nx + w > xCap + 1e-6 || ny + h > prob.W + 1e-6) {
            outExactOv = 99; return 1e18;
        }
        int c0 = std::max(0, std::min(GridX15::NB - 1, (int)((nx - 2.0) * 0.005)));
        int c1 = std::max(0, std::min(GridX15::NB - 1, (int)((nx + w + 2.0) * 0.005)));
        stamp++;
        double slabPen = 0.0;
        int ex = 0;
        for (int c = c0; c <= c1; ++c) {
            for (int j : gx.cols[c]) {
                if (j == idx || seen[j] == stamp) continue;
                seen[j] = stamp;
                const auto& o = items[j];
                if (nx + w + V9_GAP <= o.x || o.x + o.w + V9_GAP <= nx ||
                    ny + h + V9_GAP <= o.y || o.y + o.h + V9_GAP <= ny) continue;
                double sp = (acc && o.acc) ? fastSlabOverlapProxy(*acc, nx, ny, *o.acc, o.x, o.y, V9_GAP) : 100.0;
                double wt = 0.5 * (glsWt[idx] + glsWt[j]);
                if (sp > 0.0) {
                    slabPen += sp * wt;
                    if (slabPen > cutPen) { outExactOv = ex + 1; return 1e18; }
                    if (!exactPolySepFast15(*sh, acc, nx, ny, *o.sh, o.acc, o.x, o.y, V9_GAP)) ex++;
                } else if (!exactPolySepFast15(*sh, acc, nx, ny, *o.sh, o.acc, o.x, o.y, V9_GAP)) {
                    ex++;
                    slabPen += 2.0 * wt;
                }
            }
        }
        outExactOv = ex;
        return slabPen + 0.004 * (nx + w);
    };

    double bestFeasibleMx = curMaxX;
    std::vector<Item> bestFeasibleItems = items;
    bool everImproved = false;
    long long iter = 0;

    auto commitBest = [&]() {
        auto fp = buildFP(items);
        compact4(prob, cache, fp, 2, true, dl, bestFeasibleMx);
        double cmx = 0.0; for (const auto& p : fp) cmx = std::max(cmx, p.box.maxX);
        if (cmx < bestFeasibleMx - 0.02) {
            Problem checkProb = prob;
            checkProb.L = std::max(prob.L, cmx + 1.0);
            auto vr = verifySolution(checkProb, toPlacedPieces(fp));
            if (vr.valid && vr.numSets >= targetN) {
                bestFeasibleMx = cmx;
                everImproved = true;
                for (int i = 0; i < M; ++i) {
                    items[i].x = fp[i].dx; items[i].y = fp[i].dy;
                    items[i].sh = fp[i].shape; items[i].acc = bank.get(fp[i].shape);
                    items[i].w = fp[i].shape->base.box.maxX; items[i].h = fp[i].shape->base.box.maxY;
                }
                bestFeasibleItems = items;
                gx.rebuild(items);
                rebuildConflicts();
                if (sharedPOD && mtx) {
                    std::lock_guard<std::mutex> lk(*mtx);
                    if (cmx < ioBestMx) {
                        ioBestMx = cmx;
                        sharedPOD->clear(); sharedPOD->reserve(M);
                        for (const auto& p : fp) sharedPOD->push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape ? p.shape->base.angle : 0.0});
                    }
                    if (cmx <= prob.L + 1e-6 && stopFlag) {
                        auto vrStrict = verifySolution(prob, toPlacedPieces(fp));
                        if (vrStrict.valid && vrStrict.numSets >= targetN) stopFlag->store(true);
                    }
                }
                return true;
            }
        }
        return false;
    };

    double stepMm = 3.5;
    int wavesDone = 0;
    int consecutiveFails = 0;

    auto pullSharedIfBetter = [&]() {
        if (!sharedPOD || !mtx) return;
        std::vector<SharedPlacedV15> snap;
        double smx = 1e18;
        {
            std::lock_guard<std::mutex> lk(*mtx);
            if (ioBestMx < bestFeasibleMx - 0.5 && (int)sharedPOD->size() == M) {
                smx = ioBestMx;
                snap = *sharedPOD;
            }
        }
        if (snap.empty()) return;
        std::vector<Item> nextItems(M);
        for (int i = 0; i < M; ++i) {
            const auto& sp = snap[i];
            int t = sp.type_idx;
            int bestA = 0; double bd = 1e9;
            for (int a = 0; a < (int)cache.shapes[t].size(); ++a) {
                double d = std::abs(cache.shapes[t][a].base.angle - sp.angle);
                if (d > PI) d = 2.0 * PI - d;
                if (d < bd) { bd = d; bestA = a; }
            }
            const FastShape* sh = &cache.shapes[t][bestA];
            nextItems[i] = {t, sp.set_id, sp.dx, sp.dy, bestA, sh, bank.get(sh), sh->base.box.maxX, sh->base.box.maxY};
        }
        bestFeasibleMx = smx;
        bestFeasibleItems = nextItems;
        items = std::move(nextItems);
        gx.rebuild(items);
        rebuildConflicts();
        everImproved = true;
    };

    while (std::chrono::steady_clock::now() < dl && bestFeasibleMx > prob.L + 1e-6) {
        if (stopFlag && stopFlag->load()) break;
        wavesDone++;
        if (consecutiveFails >= 2) { pullSharedIfBetter(); consecutiveFails = 0; }

        // Phase 0: Briefly shake free-to-move pieces (0 overlap ONLY!) in right half so internal slack opens up!
        if (wavesDone % 2 == 1) {
            for (int s = 0; s < 140 && std::chrono::steady_clock::now() < dl; ++s) {
                iter++;
                int idx = rng() % M;
                if (items[idx].x < bestFeasibleMx * 0.35 && (rng() % 3 != 0)) continue;
                const auto& curIt = items[idx];
                int nAng = (int)cache.shapes[curIt.typeIdx].size();
                for (int p = 0; p < 6; ++p) {
                    int ai = (p < 4) ? curIt.angIdx : (rng() % nAng);
                    const auto& sh = cache.shapes[curIt.typeIdx][ai];
                    const auto* acc = bank.get(&sh);
                    double nx = curIt.x + std::normal_distribution<double>(-4.0, 22.0)(rng);
                    double ny = curIt.y + std::normal_distribution<double>(0.0, 22.0)(rng);
                    nx = std::max(0.0, std::min(bestFeasibleMx - sh.base.box.maxX, nx));
                    ny = std::max(0.0, std::min(prob.W - sh.base.box.maxY, ny));
                    int ex = 0;
                    double sc = evalCandidateStrict(idx, nx, ny, &sh, acc, bestFeasibleMx, ex, 0.5);
                    if (ex == 0 && sc < 1e17) { moveItem(idx, nx, ny, ai, &sh, acc); break; }
                }
            }
            if (totalOvEdges == 0) commitBest();
        }

        // Phase 1: PUSH overhanging items strictly left inside targetCap!
        double curStep = std::min(bestFeasibleMx - prob.L, stepMm);
        if (curStep < 0.25) curStep = std::min(bestFeasibleMx - prob.L, 1.0);
        double targetCap = bestFeasibleMx - curStep;

        for (int i = 0; i < M; ++i) {
            if (items[i].x + items[i].w > targetCap) {
                const auto& curIt = items[i];
                double bestSc = 1e18, bx = std::max(0.0, targetCap - curIt.w), by = curIt.y;
                int bAng = curIt.angIdx; const FastShape* bSh = curIt.sh; const FastShapeAccel15* bAcc = curIt.acc;
                int nAng = (int)cache.shapes[curIt.typeIdx].size();
                for (int p = 0; p < 16; ++p) {
                    int ai = (p < 8) ? curIt.angIdx : (rng() % nAng);
                    const auto& sh = cache.shapes[curIt.typeIdx][ai];
                    if (sh.base.box.maxX > targetCap || sh.base.box.maxY > prob.W) continue;
                    const auto* acc = bank.get(&sh);
                    double nx = (p < 6) ? (targetCap - sh.base.box.maxX - std::uniform_real_distribution<double>(0.0, 8.0)(rng))
                                        : std::uniform_real_distribution<double>(std::max(0.0, targetCap - 650.0), std::max(1.0, targetCap - sh.base.box.maxX))(rng);
                    double ny = (p < 4) ? std::max(0.0, std::min(prob.W - sh.base.box.maxY, curIt.y + std::normal_distribution<double>(0.0, 20.0)(rng)))
                                        : std::uniform_real_distribution<double>(0.0, std::max(0.0, prob.W - sh.base.box.maxY))(rng);
                    int ex = 0;
                    double sc = evalCandidateStrict(i, nx, ny, &sh, acc, targetCap, ex, bestSc);
                    if (sc < bestSc) { bestSc = sc; bx = nx; by = ny; bAng = ai; bSh = &sh; bAcc = acc; }
                }
                moveItem(i, bx, by, bAng, bSh, bAcc);
            }
        }

        // Phase 2: RESOLVE wave! Only pick colliding items or 1-hop neighbors, keep nx+w <= targetCap strict!
        for (double& gw : glsWt) gw = 1.0;
        bool resolved = (totalOvEdges == 0);
        int waveBudget = 1600;
        for (int wi = 0; wi < waveBudget && !resolved && std::chrono::steady_clock::now() < dl; ++wi) {
            if (stopFlag && stopFlag->load()) break;
            iter++;
            double saTemp = 2.8 * std::pow(0.015, (double)wi / waveBudget);

            std::vector<int> ovList;
            for (int i = 0; i < M; ++i) if (!adjOv[i].empty()) ovList.push_back(i);
            if (ovList.empty()) { resolved = true; break; }

            int pickIdx = ovList[rng() % ovList.size()];
            // 30% chance to pick a non-colliding immediate neighbor of a colliding piece (wave cascade!)
            if ((rng() % 100) < 30) {
                const auto& P = items[pickIdx];
                std::vector<int> near;
                int c0 = std::max(0, std::min(GridX15::NB - 1, (int)((P.x - 60.0) * 0.005)));
                int c1 = std::max(0, std::min(GridX15::NB - 1, (int)((P.x + P.w + 20.0) * 0.005)));
                for (int c = c0; c <= c1; ++c) for (int nb : gx.cols[c]) if (nb != pickIdx && items[nb].x < P.x + 15.0) near.push_back(nb);
                if (!near.empty()) pickIdx = near[rng() % near.size()];
            }

            const auto& curIt = items[pickIdx];
            int dummyEx = 0;
            double curSc = evalCandidateStrict(pickIdx, curIt.x, curIt.y, curIt.sh, curIt.acc, targetCap, dummyEx);

            double bestSc = 1e18;
            double bX = curIt.x, bY = curIt.y; int bAng = curIt.angIdx;
            const FastShape* bSh = curIt.sh; const FastShapeAccel15* bAcc = curIt.acc;
            int bEx = 99;
            int nAng = (int)cache.shapes[curIt.typeIdx].size();
            double cutB = curSc + saTemp * 5.0;

            for (int p = 0; p < 16; ++p) {
                int ai = (p < 10) ? curIt.angIdx : (rng() % nAng);
                const auto& sh = cache.shapes[curIt.typeIdx][ai];
                const auto* acc = bank.get(&sh);
                if (sh.base.box.maxX > targetCap || sh.base.box.maxY > prob.W) continue;
                double nx = curIt.x, ny = curIt.y;
                if (p < 6) {
                    nx += std::normal_distribution<double>(-3.0, 9.0)(rng);
                    ny += std::normal_distribution<double>(0.0, 12.0)(rng);
                } else if (p < 12) {
                    nx += std::normal_distribution<double>(-10.0, 40.0)(rng);
                    ny += std::normal_distribution<double>(0.0, 55.0)(rng);
                } else {
                    nx = std::uniform_real_distribution<double>(std::max(0.0, curIt.x - 450.0), std::max(1.0, targetCap - sh.base.box.maxX))(rng);
                    ny = std::uniform_real_distribution<double>(0.0, std::max(0.0, prob.W - sh.base.box.maxY))(rng);
                }
                nx = std::max(0.0, std::min(targetCap - sh.base.box.maxX, nx));
                ny = std::max(0.0, std::min(prob.W - sh.base.box.maxY, ny));

                int ex = 0;
                double sc = evalCandidateStrict(pickIdx, nx, ny, &sh, acc, targetCap, ex, cutB);
                if (sc < bestSc) {
                    bestSc = sc; bX = nx; bY = ny; bAng = ai; bSh = &sh; bAcc = acc; bEx = ex;
                    cutB = std::min(cutB, bestSc + saTemp * 3.5);
                    if (bEx == 0) break;
                }
            }

            // If 1..2 overlaps remain, also try NFP exact zero-overlap slot!
            if (bEx > 0 && ovList.size() <= 4) {
                auto fpSnap = buildFP(items);
                fpSnap[pickIdx].box = {-10000, -10000, -10000, -10000}; fpSnap[pickIdx].dx = -10000;
                XBuckets tGrid; tGrid.rebuild(fpSnap);
                std::vector<int> sTmp(M + 8, 0); int stTmp = 0;
                for (int ys = 0; ys < 6; ++ys) {
                    double ty = std::min(prob.W - curIt.h, std::max(0.0, curIt.y - 75.0 + ys * 30.0));
                    double tx = 0.0;
                    if (findExactMinXAtYFast(*curIt.sh, cache, nfpCache, curIt.typeIdx, ty, fpSnap, tGrid, targetCap, prob.W, std::max(0.0, curIt.x - 240.0), targetCap - curIt.w, sTmp, stTmp, tx)) {
                        if (tx + curIt.w <= targetCap + 1e-6) {
                            bX = tx; bY = ty; bSh = curIt.sh; bAcc = curIt.acc; bAng = curIt.angIdx; bestSc = 0.0; bEx = 0;
                            break;
                        }
                    }
                }
            }

            bool accept = (bestSc < curSc);
            if (!accept && bestSc < 1e17 && saTemp > 0.04) {
                if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-(bestSc - curSc) / saTemp))
                    accept = true;
            }
            if (accept && (bX != curIt.x || bY != curIt.y || bAng != curIt.angIdx)) {
                moveItem(pickIdx, bX, bY, bAng, bSh, bAcc);
            } else {
                for (int nb : adjOv[pickIdx]) glsWt[nb] = std::min(12.0, glsWt[nb] * 1.15);
                glsWt[pickIdx] = std::min(12.0, glsWt[pickIdx] * 1.15);
            }
            if (totalOvEdges == 0) { resolved = true; break; }
        }

        if (resolved && totalOvEdges == 0) {
            commitBest();
            stepMm = std::min(10.0, stepMm * 1.15);
            consecutiveFails = 0;
        } else {
            // Rollback cleanly to bestFeasible and try smaller step!
            items = bestFeasibleItems;
            gx.rebuild(items);
            rebuildConflicts();
            stepMm = (stepMm > 1.2) ? (stepMm * 0.6) : 3.5;
            consecutiveFails++;
        }
    }

    if (outIters) *outIters = iter;
    if (everImproved) {
        outFP = buildFP(bestFeasibleItems);
        return true;
    }
    return false;
}
