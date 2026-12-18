// IT Hackathon 2026 - V12 Collaborative Multi-Engine Strip-Compaction Solver
// Combines:
//   1. Cascade SubMm Micro-LNS (k=1..5) + Tail-Jump + Compact4
//   2. Branch-and-Bound Sparse-Window OverflowRuin (Pair-Locks + Bit1mm + Pure SubMm)
//   3. AbsorbSmallOverflow (targeted sparse-window & tail ruin for 1..10 leftover pieces)
//   4. Bidirectional Jostle Heuristic
//   5. Collaborative 8-Thread SparrowV12 (M<=1500 Pocket Ruin + Proportional Squeeze + Shared Best Board)
//   6. Multi-Stage Target Escalation (keeps pushing targetN -> targetN+1 until budget expires)
//
// Build: g++ -O3 -std=c++17 -fopenmp solver/v12_solver.cpp -o v12_solver
// Run:   ./v12_solver <in_dir> <out_dir> <warm_best_dir|none> <ids_spec|@file> [budget_sec=90]

#define V11_NO_MAIN
#include "v11_solver.cpp"
#include "sparrow_v12.hpp"

#include <atomic>
#include <mutex>
#include <omp.h>
#include <filesystem>

namespace fs = std::filesystem;

inline std::vector<SharedPlacedV12> fpToPODV12(const std::vector<FastPlaced>& fp) {
    std::vector<SharedPlacedV12> res; res.reserve(fp.size());
    for (const auto& p : fp) res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape ? p.shape->base.angle : 0.0});
    return res;
}

inline std::vector<FastPlaced> podToFPV12(const Problem& prob, FastCache& cache, const std::vector<SharedPlacedV12>& pod) {
    std::vector<FastPlaced> res; res.reserve(pod.size());
    std::unordered_map<uint64_t, const FastShape*> extraMap;
    for (const auto& sp : pod) {
        const FastShape* sh = nullptr;
        if (prob.types[sp.type_idx].isCircle) {
            sh = &cache.shapes[sp.type_idx][0];
        } else {
            double a = sp.angle;
            while (a < 0.0) a += 2.0 * PI;
            while (a >= 2.0 * PI) a -= 2.0 * PI;
            for (const auto& fs : cache.shapes[sp.type_idx]) {
                double d = std::abs(fs.base.angle - a);
                if (d > PI) d = 2.0 * PI - d;
                if (d < 0.008) { sh = &fs; break; }
            }
            if (!sh) {
                int hk = ((int)std::round(a * 360.0 / PI)) % 720;
                uint64_t key = ((uint64_t)sp.type_idx << 16) | (uint32_t)hk;
                auto it = extraMap.find(key);
                if (it != extraMap.end()) sh = it->second;
                else if (cache.extraShapes.size() < 900) {
                    sh = cache.addExtra(makeRotatedShape(prob.types[sp.type_idx], a), false);
                    extraMap[key] = sh;
                } else sh = &cache.shapes[sp.type_idx][0];
            }
        }
        AABB wb{sp.dx, sp.dy, sp.dx + sh->base.box.maxX, sp.dy + sh->base.box.maxY};
        res.push_back({sp.set_id, sp.type_idx, sp.dx, sp.dy, sh, wb});
    }
    return res;
}

inline bool loadWarmBestV12(const Problem& prob, FastCache& cache, const std::string& jsonPath,
                            std::vector<FastPlaced>& outFP, int& outNumSets) {
    outFP.clear(); outNumSets = 0;
    std::ifstream ifs(jsonPath);
    if (!ifs.is_open()) return false;
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::unordered_map<std::string, int> idMap;
    for (int t = 0; t < (int)prob.types.size(); ++t) idMap[prob.types[t].id] = t;

    std::unordered_map<uint64_t, const FastShape*> extraMap;
    size_t pos = s.find("\"placements\"");
    if (pos == std::string::npos) return false;
    while (pos < s.size()) {
        size_t o1 = s.find('{', pos + 1);
        if (o1 == std::string::npos) break;
        size_t o2 = s.find('}', o1);
        if (o2 == std::string::npos) break;
        std::string obj = s.substr(o1, o2 - o1 + 1);
        pos = o2;

        size_t ps = obj.find("\"set_id\"");
        size_t pp = obj.find("\"piece_id\"");
        if (ps == std::string::npos || pp == std::string::npos) continue;
        int sid = std::stoi(obj.substr(obj.find(':', ps) + 1));
        size_t q1 = obj.find('"', obj.find(':', pp)) + 1;
        size_t q2 = obj.find('"', q1);
        std::string pidStr = obj.substr(q1, q2 - q1);
        auto it = idMap.find(pidStr);
        if (it == idMap.end()) continue;
        int t = it->second;

        size_t pc = obj.find("\"center\"");
        if (prob.types[t].isCircle && pc != std::string::npos) {
            size_t b1 = obj.find('[', pc) + 1, cm = obj.find(',', b1);
            double cx = std::stod(obj.substr(b1, cm - b1));
            double cy = std::stod(obj.substr(cm + 1));
            double r_out = prob.types[t].radius / std::cos(PI / 32.0);
            const FastShape* sh = &cache.shapes[t][0];
            outFP.push_back({sid, t, cx - r_out, cy - r_out, sh, {cx - r_out, cy - r_out, cx - r_out + sh->base.box.maxX, cy - r_out + sh->base.box.maxY}});
        } else {
            size_t pv = obj.find("\"vertices\"");
            if (pv == std::string::npos) continue;
            size_t v0 = obj.find('[', pv) + 1;
            std::vector<Pt> pts;
            size_t cur = v0;
            while (cur < obj.size()) {
                size_t a = obj.find('[', cur);
                if (a == std::string::npos) break;
                size_t cm = obj.find(',', a);
                size_t b = obj.find(']', cm);
                if (cm == std::string::npos || b == std::string::npos) break;
                pts.push_back({std::stod(obj.substr(a + 1, cm - a - 1)), std::stod(obj.substr(cm + 1, b - cm - 1))});
                cur = b + 1;
            }
            if (pts.size() < 3) continue;
            double mnX = 1e18, mnY = 1e18, mxX = -1e18, mxY = -1e18;
            for (const auto& p : pts) {
                mnX = std::min(mnX, p.x); mnY = std::min(mnY, p.y);
                mxX = std::max(mxX, p.x); mxY = std::max(mxY, p.y);
            }
            for (auto& p : pts) { p.x -= mnX; p.y -= mnY; }
            Pt e0 = prob.types[t].origVerts[1] - prob.types[t].origVerts[0];
            Pt e1 = pts[1] - pts[0];
            double ang = std::atan2(e1.y, e1.x) - std::atan2(e0.y, e0.x);
            while (ang < 0.0) ang += 2.0 * PI;
            while (ang >= 2.0 * PI) ang -= 2.0 * PI;

            const FastShape* sh = nullptr;
            for (const auto& fs : cache.shapes[t]) {
                double d = std::abs(fs.base.angle - ang);
                if (d > PI) d = 2.0 * PI - d;
                if (d < 1e-4 && std::abs(fs.base.box.maxX - (mxX - mnX)) < 0.05) { sh = &fs; break; }
            }
            if (!sh) {
                int angKey = ((int)std::round(ang * 1000.0)) % 6284;
                uint64_t key = ((uint64_t)t << 16) | (uint32_t)angKey;
                auto eit = extraMap.find(key);
                if (eit != extraMap.end()) sh = eit->second;
                else {
                    RotatedShape rs;
                    rs.verts = std::move(pts);
                    rs.box = {0.0, 0.0, mxX - mnX, mxY - mnY};
                    rs.angle = ang;
                    polygonAreaAndCentroid(rs.verts, rs.centroidOffset);
                    sh = cache.addExtra(std::move(rs), false);
                    extraMap[key] = sh;
                }
            }
            outFP.push_back({sid, t, mnX, mnY, sh, {mnX, mnY, mxX, mxY}});
        }
    }
    if (outFP.empty()) return false;
    auto vr = verifySolution(prob, toPlacedPieces(outFP));
    if (!vr.valid) { outFP.clear(); return false; }
    outNumSets = vr.numSets;
    return true;
}

inline bool findBitsetReverse1mm(const FastShape& sh, BitCanvas1mm& canvas,
                                 double L, double W, int gxHiLimit, int stepScan,
                                 bool topDown, double& outX, double& outY) {
    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
    if (sw > L + 1e-9 || shh > W + 1e-9) return false;
    int maxGx = std::min(gxHiLimit, (int)std::floor(L - sw));
    int maxGy = (int)std::floor(W - shh);
    if (maxGx < 0 || maxGy < 0) return false;

    for (int gx = maxGx; gx >= 0; gx -= stepScan) {
        if (canvas.rangeFreeCells(gx, gx + sh.pw) < sh.ones1mm) continue;
        if (!topDown) {
            for (int gy = 0; gy <= maxGy; gy += stepScan) {
                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, gx, gy)) {
                    int bgx = gx, bgy = gy;
                    if (stepScan > 1) {
                        for (int rx = std::min(maxGx, gx + stepScan - 1); rx > gx; --rx) {
                            if (canvas.rangeFreeCells(rx, rx + sh.pw) < sh.ones1mm) continue;
                            for (int ry = 0; ry <= maxGy; ++ry) {
                                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, rx, ry)) { bgx = rx; bgy = ry; goto rev_dn; }
                            }
                        }
                        rev_dn:;
                        while (bgy > 0 && !canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, bgx, bgy - 1)) bgy--;
                    }
                    outX = bgx; outY = bgy;
                    return true;
                }
            }
        } else {
            for (int gy = maxGy; gy >= 0; gy -= stepScan) {
                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, gx, gy)) {
                    int bgx = gx, bgy = gy;
                    if (stepScan > 1) {
                        for (int rx = std::min(maxGx, gx + stepScan - 1); rx > gx; --rx) {
                            if (canvas.rangeFreeCells(rx, rx + sh.pw) < sh.ones1mm) continue;
                            for (int ry = maxGy; ry >= 0; --ry) {
                                if (!canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, rx, ry)) { bgx = rx; bgy = ry; goto rev_up; }
                            }
                        }
                        rev_up:;
                        while (bgy < maxGy && !canvas.collidesMask(sh.rows1mm, sh.sample1mm, sh.nw, bgx, bgy + 1)) bgy++;
                    }
                    outX = bgx; outY = bgy;
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool runJostleV12(const Problem& prob, const FastCache& cache, int targetN,
                         std::vector<FastPlaced> seed, std::mt19937& rng,
                         std::chrono::steady_clock::time_point dl,
                         std::vector<FastPlaced>& bestOut, double& bestMx) {
    if (seed.empty()) return false;
    bestMx = 0.0; for (const auto& p : seed) bestMx = std::max(bestMx, p.box.maxX);
    bestOut = seed;
    if (bestMx <= prob.L + 1e-6) {
        compact4(prob, cache, bestOut, 1, true, dl, prob.L);
        bestMx = 0.0; for (const auto& p : bestOut) bestMx = std::max(bestMx, p.box.maxX);
        if (bestMx <= prob.L + 1e-6) { reassignSetIds(prob, bestOut); return true; }
    }

    auto cur = seed;
    double curMx = bestMx;
    double L_wall = std::max(prob.L + 1.0, std::min(7800.0, curMx + 30.0));
    int M = (int)cur.size();

    for (int round = 0; round < 32 && std::chrono::steady_clock::now() < dl; ++round) {
        bool toRight = (round % 2 == 0);
        double noiseScale = (round % 4 == 0) ? 180.0 : 45.0;
        std::vector<int> ord(M);
        std::iota(ord.begin(), ord.end(), 0);
        std::vector<double> key(M);
        std::uniform_real_distribution<double> nDist(-noiseScale, noiseScale);
        for (int i = 0; i < M; ++i) {
            key[i] = (toRight ? cur[i].box.maxX : cur[i].box.minX) + nDist(rng);
        }
        if (toRight) std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] > key[b]; });
        else         std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] < key[b]; });

        double packLim = toRight ? L_wall : std::max(prob.L, curMx + 120.0);
        int gw = (int)std::ceil(packLim) + 12;
        BitCanvas1mm canvas(gw + 72);
        std::vector<FastPlaced> nextP;
        nextP.reserve(M);
        std::vector<std::vector<int>> startGx(prob.types.size());
        if (!toRight) for (size_t t = 0; t < prob.types.size(); ++t) startGx[t].assign(cache.shapes[t].size(), 0);

        bool ok = true;
        int nAngMax = (round % 3 == 0) ? 28 : 16;
        bool altY = (round % 5 == 0);
        for (size_t idx = 0; idx < ord.size(); ++idx) {
            if (std::chrono::steady_clock::now() >= dl) { ok = false; break; }
            int pid = ord[idx];
            int t = cur[pid].type_idx;
            bool td = altY && ((idx & 1) == 1);
            double bsc = toRight ? -1e18 : 1e18, bx = 0, by = 0;
            const FastShape* bsh = nullptr;
            int nA = std::min<int>(nAngMax, (int)cache.shapes[t].size());
            int blim = gw - 12;

            for (int a = 0; a < nA; ++a) {
                const auto& sh = cache.shapes[t][a];
                double tx = 0, ty = 0;
                if (toRight) {
                    int stHi = (int)std::floor(L_wall - sh.base.box.maxX);
                    if (bsc > -1e17 && stHi < (int)std::floor(bsc) - 2) continue;
                    if (findBitsetReverse1mm(sh, canvas, L_wall, prob.W, stHi, 2, td, tx, ty)) {
                        double sc = tx + 0.1 * (tx + sh.base.box.maxX) - 0.0002 * (td ? (prob.W - ty) : ty);
                        if (sc > bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; }
                    }
                } else {
                    if (findBitset1mm(sh, canvas, packLim, prob.W, startGx[t][a], blim, 2, td, tx, ty)) {
                        double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, (round % 3 == 1 ? 3 : 0), td);
                        if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min(gw - 12, (int)std::ceil(bsc) + 2); }
                    }
                }
            }
            if (!bsh) { ok = false; break; }
            AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
            nextP.push_back({1, t, bx, by, bsh, wb});
            canvas.stampPlaced1mm(nextP.back());
        }
        if (!ok) continue;

        double mnX = 1e18, mxX = 0.0;
        for (const auto& p : nextP) { mnX = std::min(mnX, p.box.minX); mxX = std::max(mxX, p.box.maxX); }
        if (toRight && mnX > 0.5) {
            for (auto& p : nextP) { p.dx -= mnX; p.box.minX -= mnX; p.box.maxX -= mnX; }
            mxX -= mnX;
            L_wall = std::max(prob.L, mxX + 8.0);
        }
        if (!toRight) {
            compact4(prob, cache, nextP, 1, (mxX <= prob.L + 160.0), dl, std::max(prob.L, mxX));
            mxX = 0.0; for (const auto& p : nextP) mxX = std::max(mxX, p.box.maxX);
        }
        cur = nextP;
        curMx = mxX;
        if (!toRight) L_wall = std::max(prob.L, std::min(L_wall, curMx + 12.0));
        if (mxX < bestMx) {
            bestMx = mxX; bestOut = nextP;
            if (bestMx <= prob.L + 1e-6) {
                compact4(prob, cache, bestOut, 1, true, dl, prob.L);
                bestMx = 0.0; for (const auto& p : bestOut) bestMx = std::max(bestMx, p.box.maxX);
                if (bestMx <= prob.L + 1e-6) { reassignSetIds(prob, bestOut); return true; }
            }
        }
    }
    return false;
}

inline bool runOverflowRuinV12(const Problem& prob, const FastCache& cache, int targetN,
                               const std::vector<PooledChoiceV11>& pool,
                               int recipe, const std::vector<FastPlaced>* warmPrefix,
                               std::mt19937& rng, std::chrono::steady_clock::time_point dl,
                               std::vector<FastPlaced>& solOut,
                               std::vector<FastPlaced>* bestExtOut = nullptr,
                               double* bestExtMxOut = nullptr,
                               const std::atomic<bool>* abortFlag = nullptr) {
    int T = (int)prob.types.size();
    int P = (int)pool.size();
    std::vector<int> orig(T, 0), rem(T, 0);
    for (int t = 0; t < T; ++t) orig[t] = rem[t] = targetN * prob.types[t].quantity;

    std::vector<FastPlaced> placed;
    BitCanvas1mm canvas((int)std::ceil(prob.L) + 72);
    double curMaxX = 0.0;

    if ((recipe % 4 == 1) && warmPrefix && !warmPrefix->empty()) {
        for (const auto& p : *warmPrefix) {
            if (p.box.maxX <= prob.L - 1e-4 && rem[p.type_idx] > 0) {
                placed.push_back(p);
                rem[p.type_idx]--;
            }
        }
        compact4(prob, cache, placed, 1, false, dl, prob.L);
        for (const auto& p : placed) { canvas.stampPlaced1mm(p); curMaxX = std::max(curMaxX, p.box.maxX); }
    }

    std::vector<double> randW(T, 1.0);
    if (recipe >= 4) {
        std::uniform_real_distribution<double> uDist(0.70, 1.40);
        for (int t = 0; t < T; ++t) randW[t] = uDist(rng);
    }
    int om0 = (recipe % 2 == 0) ? 3 : 0;
    bool useQuota = (recipe % 3 != 0);
    std::vector<std::vector<int>> startGx(P);
    for (int p = 0; p < P; ++p) startGx[p].assign(pool[p].vars.size(), 0);
    struct CB { bool valid = false, has = false; double bx = 0, by = 0; const MetaVariant* mv = nullptr; AABB box{0,0,0,0}; };
    std::vector<CB> cbest(P);

    while (std::chrono::steady_clock::now() < dl) {
        int bestP = -1; double bestSc = -1e18;
        for (int p = 0; p < P; ++p) {
            const auto& pc = pool[p];
            if (!pc.isPair) { if (rem[pc.tA] <= 0) continue; }
            else if (pc.tA == pc.tB) { if (rem[pc.tA] < 2) continue; }
            else { if (rem[pc.tA] <= 0 || rem[pc.tB] <= 0) continue; }

            if (!cbest[p].valid) {
                cbest[p].valid = true; cbest[p].has = false;
                double lbsc = 1e18, lbx = 0, lby = 0; const MetaVariant* lbmv = nullptr;
                int blim = (int)std::floor(prob.L);
                for (size_t v = 0; v < pc.vars.size(); ++v) {
                    const auto& mv = pc.vars[v];
                    int st = startGx[p][v];
                    int curBlim = std::min(blim, (int)std::floor(prob.L - mv.w));
                    if (st > curBlim) continue;
                    bool full = (blim >= (int)std::floor(prob.L));
                    double tx, ty;
                    if (findMetaVariantBit1mmV11(mv, canvas, prob.L, prob.W, st, blim, 2, false, tx, ty)) {
                        startGx[p][v] = std::max(startGx[p][v], std::max(0, (int)tx - 2));
                        double sc = evalBitObj(tx, ty, mv.w, mv.h, prob.W, om0, false);
                        if (sc < lbsc) { lbsc = sc; lbx = tx; lby = ty; lbmv = &mv; blim = std::min((int)prob.L, (int)std::ceil(lbsc) + 2); }
                    } else if (full) {
                        startGx[p][v] = (int)prob.L + 1;
                    }
                }
                if (lbmv) {
                    cbest[p].has = true; cbest[p].bx = lbx; cbest[p].by = lby; cbest[p].mv = lbmv;
                    cbest[p].box = {lbx, lby, lbx + lbmv->w, lby + lbmv->h};
                }
            }
            if (!cbest[p].has) continue;
            const auto& cb = cbest[p];
            double r = (double)rem[pc.tA] / std::max(1, orig[pc.tA]);
            if (pc.isPair) r = std::min(r, (double)rem[pc.tB] / std::max(1, orig[pc.tB]));
            double qw = useQuota ? (0.35 + 1.15 * r) : 1.0;
            double wt = pc.isPair ? 0.5 * (randW[pc.tA] + randW[pc.tB]) : randW[pc.tA];
            int kVert = std::max(1, (int)std::floor((prob.W + 1.0) / (cb.mv->h + 1.0)));
            double vf = (kVert * cb.mv->h) / prob.W;
            double sc = (pc.area * 0.15 * qw * wt) + 1200.0 * vf + ((cb.box.maxX <= curMaxX + 2.0) ? 3000.0 : 0.0)
                        - 35.0 * cb.bx - 25.0 * cb.box.maxX;
            if (sc > bestSc) { bestSc = sc; bestP = p; }
        }
        if (bestP < 0) break;
        const auto& win = cbest[bestP];
        AABB pbox{1e18, 1e18, -1e18, -1e18};
        for (const auto& s : win.mv->subs) {
            double sx = win.bx + s.relX, sy = win.by + s.relY;
            AABB sb{sx, sy, sx + s.shape->base.box.maxX, sy + s.shape->base.box.maxY};
            placed.push_back({1, s.typeIdx, sx, sy, s.shape, sb});
            canvas.stampPlaced1mm(placed.back());
            rem[s.typeIdx]--;
            curMaxX = std::max(curMaxX, sb.maxX);
            pbox.minX = std::min(pbox.minX, sb.minX); pbox.minY = std::min(pbox.minY, sb.minY);
            pbox.maxX = std::max(pbox.maxX, sb.maxX); pbox.maxY = std::max(pbox.maxY, sb.maxY);
        }
        cbest[bestP].valid = false;
        for (int p = 0; p < P; ++p) if (cbest[p].valid && cbest[p].has && cbest[p].box.overlapsGap(pbox, 3.0)) cbest[p].valid = false;
    }

    std::vector<int> overflow;
    for (int t = 0; t < T; ++t) for (int q = 0; q < rem[t]; ++q) overflow.push_back(t);
    if (overflow.empty()) {
        compact4(prob, cache, placed, 1, true, dl, prob.L);
        double mx = 0; for (const auto& p : placed) mx = std::max(mx, p.box.maxX);
        if (mx <= prob.L + 1e-6) { reassignSetIds(prob, placed); solOut = std::move(placed); return true; }
    }
    if (placed.empty()) return false;

    compact4(prob, cache, placed, 1, false, dl, prob.L);
    curMaxX = 0.0; for (const auto& p : placed) curMaxX = std::max(curMaxX, p.box.maxX);

    if (bestExtOut && overflow.size() <= 40) {
        auto extP = placed;
        BitCanvas1mm extC(8300);
        for (const auto& p : extP) extC.stampPlaced1mm(p);
        auto ovOrd = overflow;
        std::sort(ovOrd.begin(), ovOrd.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });
        int stTail = std::max(0, (int)std::floor(curMaxX) - 550);
        double emx = curMaxX;
        bool okExt = true;
        for (int pt : ovOrd) {
            double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = 8180;
            for (size_t a = 0; a < std::min<size_t>(20, cache.shapes[pt].size()); ++a) {
                double tx, ty; int st0 = stTail;
                if (findBitset1mm(cache.shapes[pt][a], extC, 8180.0, prob.W, st0, blim, 2, false, tx, ty)) {
                    double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 3, false);
                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[pt][a]; blim = std::min(8180, (int)std::ceil(bsc) + 2); }
                }
            }
            if (!bsh) { okExt = false; break; }
            AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
            extP.push_back({1, pt, bx, by, bsh, wb});
            extC.stampPlaced1mm(extP.back());
            emx = std::max(emx, wb.maxX);
        }
        if (okExt && bestExtMxOut && emx < *bestExtMxOut) {
            *bestExtMxOut = emx; *bestExtOut = std::move(extP);
        }
    }

    if (overflow.size() > 64) return false;
    double ovArea = 0.0; for (int t : overflow) ovArea += prob.types[t].area;

    std::vector<const PooledChoiceV11*> pairPtrs;
    for (const auto& pc : pool) if (pc.isPair && pc.pairDensity >= 0.72) pairPtrs.push_back(&pc);

    int iter = 0;
    while (!overflow.empty() && std::chrono::steady_clock::now() < dl) {
        if (abortFlag && abortFlag->load()) return false;
        iter++;
        double winW = std::uniform_real_distribution<double>(700.0, 1650.0)(rng);
        double winX0 = std::uniform_real_distribution<double>(0.0, std::max(1.0, prob.L - winW))(rng);
        bool fullCol = (iter % 2 == 0);
        double winH = fullCol ? prob.W : std::uniform_real_distribution<double>(700.0, 1200.0)(rng);
        double winY0 = fullCol ? 0.0 : std::uniform_real_distribution<double>(0.0, std::max(1.0, prob.W - winH))(rng);
        if (iter % 3 == 0) {
            double minFill = 1e18;
            for (int bx0 = 0; bx0 <= (int)prob.L - 1000; bx0 += 200) {
                double a = 0.0;
                for (const auto& p : placed) if (p.box.maxX >= bx0 && p.box.minX <= bx0 + 1000.0) a += prob.types[p.type_idx].area;
                double f = a + std::uniform_real_distribution<double>(0.0, 120000.0)(rng);
                if (f < minFill) { minFill = f; winX0 = (double)bx0; winW = 1100.0; winY0 = 0.0; winH = prob.W; }
            }
        }

        std::vector<FastPlaced> fixed;
        std::vector<int> bag = overflow;
        double minPx = winX0, maxPx = std::min(prob.L, winX0 + winW);
        for (const auto& p : placed) {
            double cx = 0.5 * (p.box.minX + p.box.maxX), cy = 0.5 * (p.box.minY + p.box.maxY);
            bool inW = (cx >= winX0 && cx <= winX0 + winW && cy >= winY0 && cy <= winY0 + winH);
            if (inW && bag.size() < overflow.size() + 30) {
                bag.push_back(p.type_idx);
                minPx = std::min(minPx, p.box.minX);
                maxPx = std::max(maxPx, p.box.maxX);
            } else {
                fixed.push_back(p);
            }
        }
        if (bag.size() == overflow.size()) continue;

        BitCanvas1mm subC((int)std::ceil(prob.L) + 72);
        for (const auto& p : fixed) subC.stampPlaced1mm(p);
        int stBound = std::max(0, (int)std::floor(minPx) - 100);
        int hiBound = std::min((int)std::floor(prob.L), (int)std::ceil(maxPx) + 220);

        for (int tr = 0; tr < 4 && std::chrono::steady_clock::now() < dl; ++tr) {
            BitCanvas1mm c2 = subC;
            auto trial = fixed;
            std::vector<int> bRem(T, 0);
            for (int t : bag) bRem[t]++;

            int om = (tr == 1) ? 0 : ((tr == 2) ? 4 : 3);
            bool td = (tr == 2);

            if ((tr == 0 || tr == 3) && !pairPtrs.empty()) {
                for (const auto* pc : pairPtrs) {
                    while (std::chrono::steady_clock::now() < dl) {
                        if (pc->tA == pc->tB ? (bRem[pc->tA] < 2) : (bRem[pc->tA] <= 0 || bRem[pc->tB] <= 0)) break;
                        double bsc = 1e18, pbx = 0, pby = 0; const MetaVariant* bmv = nullptr;
                        int blim = hiBound;
                        for (const auto& mv : pc->vars) {
                            double tx, ty; int st0 = stBound;
                            if (findMetaVariantBit1mmV11(mv, c2, prob.L, prob.W, st0, blim, 2, td, tx, ty)) {
                                double sc = evalBitObj(tx, ty, mv.w, mv.h, prob.W, om, td);
                                if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bmv = &mv; blim = std::min(hiBound, (int)std::ceil(bsc) + 2); }
                            }
                        }
                        if (!bmv) break;
                        for (const auto& s : bmv->subs) {
                            double sx = pbx + s.relX, sy = pby + s.relY;
                            AABB wb{sx, sy, sx + s.shape->base.box.maxX, sy + s.shape->base.box.maxY};
                            trial.push_back({1, s.typeIdx, sx, sy, s.shape, wb});
                            c2.stampPlaced1mm(trial.back());
                            bRem[s.typeIdx]--;
                        }
                    }
                }
            }

            std::vector<int> ord;
            for (int t = 0; t < T; ++t) for (int q = 0; q < bRem[t]; ++q) ord.push_back(t);
            if (tr <= 1) std::sort(ord.begin(), ord.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });
            else std::shuffle(ord.begin(), ord.end(), rng);

            std::vector<int> remBag;
            int maxAng = (tr == 0) ? 20 : 12;
            bool aborted = false;
            double missArea = 0.0;
            if (tr == 3 && bag.size() <= 26) {
                BitCanvas1mm ec((int)std::ceil(prob.L) + 72);
                XBuckets eg; eg.rebuild(trial);
                for (const auto& p : trial) ec.stampCoreScanline(*p.shape, p.dx, p.dy);
                std::vector<int> eseen(trial.size() + bag.size() + 32, 0); int estamp = 0;
                std::vector<std::vector<int>> stGx(T);
                for (int t = 0; t < T; ++t) stGx[t].assign(cache.shapes[t].size(), stBound);
                for (size_t k = 0; k < ord.size(); ++k) {
                    int pt = ord[k];
                    double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                    bool isTiny = (prob.types[pt].area < 8000.0);
                    int s1 = isTiny ? (int)std::floor(prob.L) : hiBound, blim = s1;
                    for (size_t a = 0; a < std::min<size_t>(14, cache.shapes[pt].size()); ++a) {
                        double tx, ty; int st0 = isTiny ? 0 : stGx[pt][a];
                        if (findSubMmPosFast(cache.shapes[pt][a], ec, trial, eg, eseen, estamp, prob.L, prob.W, st0, blim, dl, tx, ty)) {
                            if (!isTiny) stGx[pt][a] = std::max(stGx[pt][a], std::max(stBound, (int)tx - 2));
                            double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 0, false);
                            if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = &cache.shapes[pt][a]; blim = std::min(s1, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!bsh) {
                        remBag.push_back(pt);
                        missArea += prob.types[pt].area;
                        if (missArea > ovArea + 1e-3 && (rng() % 4 != 0)) { aborted = true; break; }
                    } else {
                        int pid = (int)trial.size();
                        AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                        trial.push_back({1, pt, pbx, pby, bsh, wb});
                        eg.add(pid, wb); ec.stampCoreScanline(*bsh, pbx, pby);
                    }
                }
            } else {
                for (size_t k = 0; k < ord.size(); ++k) {
                    int pt = ord[k];
                    double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                    bool isTiny = (prob.types[pt].area < 8000.0);
                    int s0 = isTiny ? 0 : stBound;
                    int s1 = isTiny ? (int)std::floor(prob.L) : hiBound;
                    int blim = s1;
                    for (size_t a = 0; a < std::min<size_t>((size_t)maxAng, cache.shapes[pt].size()); ++a) {
                        double tx, ty; int st0 = s0;
                        if (findBitset1mm(cache.shapes[pt][a], c2, prob.L, prob.W, st0, blim, 2, (td && (k & 1)), tx, ty)) {
                            double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, om, (td && (k & 1)));
                            if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = &cache.shapes[pt][a]; blim = std::min(s1, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!bsh) {
                        remBag.push_back(pt);
                        missArea += prob.types[pt].area;
                        if (missArea > ovArea + 1e-3 && remBag.size() > 5 && (rng() % 4 != 0)) { aborted = true; break; }
                    } else {
                        AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                        trial.push_back({1, pt, pbx, pby, bsh, wb});
                        c2.stampPlaced1mm(trial.back());
                    }
                }
                if (!aborted && !remBag.empty() && remBag.size() <= 5) {
                    compact4(prob, cache, trial, 1, true, dl, prob.L);
                    BitCanvas1mm ec((int)std::ceil(prob.L) + 72);
                    XBuckets eg; eg.rebuild(trial);
                    for (const auto& p : trial) ec.stampCoreScanline(*p.shape, p.dx, p.dy);
                    std::vector<int> eseen(trial.size() + 32, 0); int estamp = 0;
                    std::vector<int> stillRem;
                    for (int pt : remBag) {
                        double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                        int blim = hiBound;
                        for (size_t a = 0; a < std::min<size_t>(16, cache.shapes[pt].size()); ++a) {
                            double tx, ty; int st0 = stBound;
                            if (findSubMmPosFast(cache.shapes[pt][a], ec, trial, eg, eseen, estamp, prob.L, prob.W, st0, blim, dl, tx, ty)) {
                                double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 0, false);
                                if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = &cache.shapes[pt][a]; blim = std::min(hiBound, (int)std::ceil(bsc) + 2); }
                            }
                        }
                        if (!bsh) stillRem.push_back(pt);
                        else {
                            int pid = (int)trial.size();
                            AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                            trial.push_back({1, pt, pbx, pby, bsh, wb});
                            eg.add(pid, wb); ec.stampCoreScanline(*bsh, pbx, pby);
                        }
                    }
                    remBag.swap(stillRem);
                }
            }
            if (aborted) continue;
            double newOvArea = 0.0; for (int t : remBag) newOvArea += prob.types[t].area;
            if (remBag.empty()) {
                compact4(prob, cache, trial, 1, true, dl, prob.L);
                double mx = 0; for (const auto& p : trial) mx = std::max(mx, p.box.maxX);
                if (mx <= prob.L + 1e-6) {
                    reassignSetIds(prob, trial);
                    auto vr = verifySolution(prob, toPlacedPieces(trial));
                    if (vr.valid && vr.numSets >= targetN) {
                        solOut = std::move(trial);
                        return true;
                    }
                }
            } else if (newOvArea < ovArea - 1e-3 || (newOvArea <= ovArea + 1e-3 && (rng() % 4 == 0))) {
                bool improved = (newOvArea < ovArea - 1e-3);
                ovArea = newOvArea;
                placed = std::move(trial);
                overflow = std::move(remBag);
                if (improved) compact4(prob, cache, placed, 1, false, dl, prob.L);
                break;
            }
        }
    }
    return false;
}

inline bool absorbSmallOverflowV12(const Problem& prob, const FastCache& cache,
                                   const std::vector<PooledChoiceV11>& pool,
                                   std::vector<FastPlaced> placed, std::vector<int> overflow,
                                   int targetN, std::mt19937& rng,
                                   std::chrono::steady_clock::time_point dl,
                                   std::vector<FastPlaced>& winOut, int* remOut = nullptr) {
    int T = (int)prob.types.size();
    if (overflow.empty()) {
        compact4(prob, cache, placed, 1, true, dl, prob.L);
        double mx = 0; for (const auto& p : placed) mx = std::max(mx, p.box.maxX);
        if (mx <= prob.L + 1e-6) { reassignSetIds(prob, placed); winOut = std::move(placed); return true; }
    }
    double ovArea = 0; for (int t : overflow) ovArea += prob.types[t].area;
    std::vector<const PooledChoiceV11*> pairPtrs;
    for (const auto& pc : pool) if (pc.isPair && pc.pairDensity >= 0.72) pairPtrs.push_back(&pc);

    int maxIters = (overflow.size() <= 4) ? 55 : 32;
    for (int iter = 0; iter < maxIters && !overflow.empty() && std::chrono::steady_clock::now() < dl; ++iter) {
        double winW = std::uniform_real_distribution<double>(550.0, 1450.0)(rng);
        double winX0 = std::uniform_real_distribution<double>(0.0, std::max(1.0, prob.L - winW))(rng);
        if (iter % 2 == 0) {
            if (iter % 4 == 0) {
                winW = std::uniform_real_distribution<double>(950.0, 1750.0)(rng);
                winX0 = std::max(0.0, prob.L - winW);
            } else {
                double minFill = 1e18;
                for (int bx0 = 0; bx0 <= (int)prob.L - 1000; bx0 += 200) {
                    double a = 0.0;
                    for (const auto& p : placed) if (p.box.maxX >= bx0 && p.box.minX <= bx0 + 1000.0) a += prob.types[p.type_idx].area;
                    double f = a + std::uniform_real_distribution<double>(0.0, 90000.0)(rng);
                    if (f < minFill) { minFill = f; winX0 = (double)bx0; winW = 1050.0; }
                }
            }
        }
        bool fullH = (iter % 3 != 0);
        double winH = fullH ? prob.W : std::uniform_real_distribution<double>(650.0, 1150.0)(rng);
        double winY0 = fullH ? 0.0 : std::uniform_real_distribution<double>(0.0, std::max(1.0, prob.W - winH))(rng);

        std::vector<int> idxIn;
        for (int attempt = 0; attempt < 3; ++attempt) {
            idxIn.clear();
            for (int i = 0; i < (int)placed.size(); ++i) {
                double cx = 0.5 * (placed[i].box.minX + placed[i].box.maxX);
                double cy = 0.5 * (placed[i].box.minY + placed[i].box.maxY);
                if (cx >= winX0 && cx <= winX0 + winW && cy >= winY0 && cy <= winY0 + winH) idxIn.push_back(i);
            }
            if (idxIn.size() <= 28) break;
            winW *= 0.62;
        }
        if (idxIn.size() < 4 || idxIn.size() > 32) continue;

        std::vector<bool> inFlag(placed.size(), false);
        double minPx = winX0, maxPx = std::min(prob.L, winX0 + winW);
        std::vector<int> bag = overflow;
        for (int i : idxIn) {
            inFlag[i] = true; bag.push_back(placed[i].type_idx);
            minPx = std::min(minPx, placed[i].box.minX);
            maxPx = std::max(maxPx, placed[i].box.maxX);
        }
        std::vector<FastPlaced> fixed;
        fixed.reserve(placed.size() - idxIn.size());
        for (int i = 0; i < (int)placed.size(); ++i) if (!inFlag[i]) fixed.push_back(placed[i]);

        BitCanvas1mm subC((int)std::ceil(prob.L) + 72);
        for (const auto& p : fixed) subC.stampPlaced1mm(p);
        int stBound = std::max(0, (int)std::floor(minPx) - 120);
        int hiBound = std::min((int)std::floor(prob.L), (int)std::ceil(maxPx) + 220);

        for (int tr = 0; tr < 3 && std::chrono::steady_clock::now() < dl; ++tr) {
            BitCanvas1mm c2 = subC;
            auto trial = fixed;
            std::vector<int> bRem(T, 0);
            for (int t : bag) bRem[t]++;

            if (tr == 0 && !pairPtrs.empty()) {
                for (const auto* pc : pairPtrs) {
                    while (true) {
                        if (pc->tA == pc->tB ? (bRem[pc->tA] < 2) : (bRem[pc->tA] <= 0 || bRem[pc->tB] <= 0)) break;
                        double bsc = 1e18, pbx = 0, pby = 0; const MetaVariant* bmv = nullptr;
                        int blim = hiBound;
                        for (const auto& mv : pc->vars) {
                            double tx, ty; int st0 = stBound;
                            if (findMetaVariantBit1mmV11(mv, c2, prob.L, prob.W, st0, blim, 2, false, tx, ty)) {
                                double sc = evalBitObj(tx, ty, mv.w, mv.h, prob.W, 0, false);
                                if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bmv = &mv; blim = std::min(hiBound, (int)std::ceil(bsc) + 2); }
                            }
                        }
                        if (!bmv) break;
                        for (const auto& s : bmv->subs) {
                            double sx = pbx + s.relX, sy = pby + s.relY;
                            AABB wb{sx, sy, sx + s.shape->base.box.maxX, sy + s.shape->base.box.maxY};
                            trial.push_back({1, s.typeIdx, sx, sy, s.shape, wb});
                            c2.stampPlaced1mm(trial.back());
                            bRem[s.typeIdx]--;
                        }
                    }
                }
            }

            std::vector<int> ord;
            for (int t = 0; t < T; ++t) for (int q = 0; q < bRem[t]; ++q) ord.push_back(t);
            if (tr <= 1) std::sort(ord.begin(), ord.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });
            else std::shuffle(ord.begin(), ord.end(), rng);

            std::vector<int> remB;
            double missArea = 0.0;
            bool aborted = false;
            if (tr == 2 && ord.size() <= 18) {
                BitCanvas1mm ec((int)std::ceil(prob.L) + 72);
                XBuckets eg; eg.rebuild(trial);
                for (const auto& p : trial) ec.stampCoreScanline(*p.shape, p.dx, p.dy);
                std::vector<int> eseen(trial.size() + ord.size() + 32, 0); int estamp = 0;
                std::vector<std::vector<int>> stGx(T);
                for (int t = 0; t < T; ++t) stGx[t].assign(cache.shapes[t].size(), stBound);
                for (int pt : ord) {
                    if (std::chrono::steady_clock::now() >= dl) { aborted = true; break; }
                    double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                    bool isTiny = (prob.types[pt].area < 8000.0);
                    int s1 = isTiny ? (int)std::floor(prob.L) : hiBound, blim = s1;
                    for (size_t a = 0; a < std::min<size_t>(10, cache.shapes[pt].size()); ++a) {
                        double tx, ty; int st0 = isTiny ? 0 : stGx[pt][a];
                        if (findSubMmPosFast(cache.shapes[pt][a], ec, trial, eg, eseen, estamp, prob.L, prob.W, st0, blim, dl, tx, ty)) {
                            if (!isTiny) stGx[pt][a] = std::max(stGx[pt][a], std::max(stBound, (int)tx - 2));
                            double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 0, false);
                            if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = &cache.shapes[pt][a]; blim = std::min(s1, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!bsh) {
                        remB.push_back(pt);
                        missArea += prob.types[pt].area;
                        if (missArea >= ovArea - 1e-3) { aborted = true; break; }
                    } else {
                        int pid = (int)trial.size();
                        AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                        trial.push_back({1, pt, pbx, pby, bsh, wb});
                        eg.add(pid, wb); ec.stampCoreScanline(*bsh, pbx, pby);
                    }
                }
            } else if (tr != 2) {
                int om = (tr == 1) ? 3 : 0;
                std::vector<std::vector<int>> stGx(T);
                for (int t = 0; t < T; ++t) stGx[t].assign(cache.shapes[t].size(), stBound);
                for (int pt : ord) {
                    if (std::chrono::steady_clock::now() >= dl) { aborted = true; break; }
                    double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                    bool isTiny = (prob.types[pt].area < 8000.0);
                    int s1 = isTiny ? (int)std::floor(prob.L) : hiBound, blim = s1;
                    for (size_t a = 0; a < std::min<size_t>(16, cache.shapes[pt].size()); ++a) {
                        double tx, ty; int st0 = isTiny ? 0 : stGx[pt][a];
                        if (findBitset1mm(cache.shapes[pt][a], c2, prob.L, prob.W, st0, blim, 2, false, tx, ty)) {
                            if (!isTiny) stGx[pt][a] = std::max(stGx[pt][a], std::max(stBound, (int)tx - 2));
                            double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, om, false);
                            if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = &cache.shapes[pt][a]; blim = std::min(s1, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!bsh) {
                        remB.push_back(pt);
                        missArea += prob.types[pt].area;
                        if (missArea >= ovArea - 1e-3 && remB.size() > 4) { aborted = true; break; }
                    } else {
                        AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                        trial.push_back({1, pt, pbx, pby, bsh, wb});
                        c2.stampPlaced1mm(trial.back());
                    }
                }
                if (!aborted && !remB.empty() && remB.size() <= 4) {
                    BitCanvas1mm ec((int)std::ceil(prob.L) + 72);
                    XBuckets eg; eg.rebuild(trial);
                    for (const auto& p : trial) ec.stampCoreScanline(*p.shape, p.dx, p.dy);
                    std::vector<int> eseen(trial.size() + 32, 0); int estamp = 0;
                    std::vector<int> still;
                    double stillMissArea = 0.0;
                    for (int pt : remB) {
                        double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                        int blim = hiBound;
                        for (size_t a = 0; a < std::min<size_t>(14, cache.shapes[pt].size()); ++a) {
                            double tx, ty; int st0 = stBound;
                            if (findSubMmPosFast(cache.shapes[pt][a], ec, trial, eg, eseen, estamp, prob.L, prob.W, st0, blim, dl, tx, ty)) {
                                double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 0, false);
                                if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = &cache.shapes[pt][a]; blim = std::min(hiBound, (int)std::ceil(bsc) + 2); }
                            }
                        }
                        if (!bsh) {
                            still.push_back(pt);
                            stillMissArea += prob.types[pt].area;
                            if (stillMissArea >= ovArea - 1e-3) { aborted = true; break; }
                        } else {
                            int pid = (int)trial.size();
                            AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                            trial.push_back({1, pt, pbx, pby, bsh, wb});
                            eg.add(pid, wb); ec.stampCoreScanline(*bsh, pbx, pby);
                        }
                    }
                    remB.swap(still);
                }
            } else {
                aborted = true;
            }
            if (aborted) continue;

            double newOvArea = 0; for (int t : remB) newOvArea += prob.types[t].area;
            if (remB.empty()) {
                compact4(prob, cache, trial, 1, true, dl, prob.L);
                double mx = 0; for (const auto& p : trial) mx = std::max(mx, p.box.maxX);
                if (mx <= prob.L + 1e-6) {
                    reassignSetIds(prob, trial);
                    auto vr = verifySolution(prob, toPlacedPieces(trial));
                    if (vr.valid && vr.numSets >= targetN) {
                        winOut = std::move(trial);
                        if (remOut) *remOut = 0;
                        return true;
                    }
                }
            } else if (newOvArea < ovArea - 1e-3) {
                ovArea = newOvArea;
                placed = std::move(trial);
                overflow = std::move(remB);
                compact4(prob, cache, placed, 1, false, dl, prob.L);
                break;
            }
        }
    }
    if (remOut) *remOut = std::min(remOut ? *remOut : 999, (int)overflow.size());
    return false;
}

inline bool tryInjectOneSetIntoWarm(const Problem& prob, const FastCache& cache,
                                    const std::vector<PooledChoiceV11>& pool,
                                    const std::vector<FastPlaced>& baseFP, int targetN,
                                    std::mt19937& rng,
                                    std::chrono::steady_clock::time_point dl,
                                    std::vector<FastPlaced>& winOut,
                                    int* remOut = nullptr) {
    int T = (int)prob.types.size();
    std::vector<int> rem(T, 0);
    for (int t = 0; t < T; ++t) rem[t] = prob.types[t].quantity;

    BitCanvas1mm canvas((int)std::ceil(prob.L) + 72);
    for (const auto& p : baseFP) canvas.stampPlaced1mm(p);
    auto placed = baseFP;

    std::vector<int> ord;
    for (int t = 0; t < T; ++t) for (int q = 0; q < rem[t]; ++q) ord.push_back(t);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });

    std::vector<int> miss;
    for (int pt : ord) {
        if (std::chrono::steady_clock::now() >= dl) { miss.push_back(pt); continue; }
        double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
        int blim = (int)std::floor(prob.L);
        for (size_t a = 0; a < std::min<size_t>(20, cache.shapes[pt].size()); ++a) {
            double tx, ty; int st = 0;
            if (findBitset1mm(cache.shapes[pt][a], canvas, prob.L, prob.W, st, blim, 2, false, tx, ty)) {
                double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 0, false);
                if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[pt][a]; blim = std::min((int)prob.L, (int)std::ceil(bsc) + 2); }
            }
        }
        if (!bsh) { miss.push_back(pt); }
        else {
            AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
            placed.push_back({targetN, pt, bx, by, bsh, wb});
            canvas.stampPlaced1mm(placed.back());
        }
    }
    if (!miss.empty() && miss.size() <= 14) {
        BitCanvas1mm ec((int)std::ceil(prob.L) + 72);
        XBuckets eg; eg.rebuild(placed);
        for (const auto& p : placed) ec.stampCoreScanline(*p.shape, p.dx, p.dy);
        std::vector<int> eseen(placed.size() + 32, 0); int estamp = 0;
        std::vector<int> stillMiss;
        for (int pt : miss) {
            if (std::chrono::steady_clock::now() >= dl) { stillMiss.push_back(pt); continue; }
            double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
            int blim = (int)std::floor(prob.L);
            for (size_t a = 0; a < std::min<size_t>(20, cache.shapes[pt].size()); ++a) {
                double tx, ty; int st = 0;
                if (findSubMmPosFast(cache.shapes[pt][a], ec, placed, eg, eseen, estamp, prob.L, prob.W, st, blim, dl, tx, ty)) {
                    double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 0, false);
                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[pt][a]; blim = std::min((int)prob.L, (int)std::ceil(bsc) + 2); }
                }
            }
            if (!bsh) stillMiss.push_back(pt);
            else {
                int pid = (int)placed.size();
                AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                placed.push_back({targetN, pt, bx, by, bsh, wb});
                eg.add(pid, wb); ec.stampCoreScanline(*bsh, bx, by);
            }
        }
        miss.swap(stillMiss);
    }
    if (remOut) *remOut = (int)miss.size();
    if (miss.empty()) {
        compact4(prob, cache, placed, 1, true, dl, prob.L);
        double mx = 0; for (const auto& p : placed) mx = std::max(mx, p.box.maxX);
        if (mx <= prob.L + 1e-6) {
            reassignSetIds(prob, placed);
            winOut = std::move(placed);
            return true;
        }
    } else if (miss.size() <= 8 && std::chrono::steady_clock::now() < dl) {
        auto dlAbs = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(miss.size() <= 4 ? 3200 : 1800));
        int absRem = (int)miss.size();
        if (absorbSmallOverflowV12(prob, cache, pool, std::move(placed), miss, targetN, rng, dlAbs, winOut, &absRem)) {
            if (remOut) *remOut = 0;
            return true;
        }
        if (remOut) *remOut = std::min(*remOut, absRem);
    }
    return false;
}

inline bool runCascadeWarmCompressV12(const Problem& prob, FastCache& cache,
                                      const std::vector<PooledChoiceV11>& pool,
                                      std::vector<FastPlaced> warm, int targetN,
                                      std::mt19937& rng, std::chrono::steady_clock::time_point dl,
                                      std::vector<FastPlaced>& winOut,
                                      double* outBestWarmMx = nullptr, int* outBestMiss = nullptr,
                                      std::vector<FastPlaced>* outBestWarmFP = nullptr,
                                      double* sharedExtMx = nullptr, std::vector<SharedPlacedV12>* sharedExtPOD = nullptr,
                                      std::mutex* sharedMtx = nullptr,
                                      const std::atomic<bool>* abortFlag = nullptr) {
    if (warm.empty()) return false;
    bool extMode = (warm.size() == (size_t)targetN * (size_t)prob.totalPiecesPerSet);
    double curInitMx = 0.0; for (const auto& p : warm) curInitMx = std::max(curInitMx, p.box.maxX);
    double customLim = extMode ? std::max(prob.L + 5.0, curInitMx + 2.0) : prob.L;
    compact4(prob, cache, warm, 1, true, dl, customLim);
    double bestMx = 0.0; for (const auto& p : warm) bestMx = std::max(bestMx, p.box.maxX);
    int bestMiss = extMode ? 0 : prob.totalPiecesPerSet;

    if (extMode) {
        if (bestMx <= prob.L + 1e-6) {
            reassignSetIds(prob, warm);
            auto vr = verifySolution(prob, toPlacedPieces(warm));
            if (vr.valid && vr.numSets >= targetN) {
                winOut = std::move(warm);
                if (outBestWarmMx) *outBestWarmMx = bestMx;
                if (outBestMiss) *outBestMiss = 0;
                return true;
            }
        }
        if (sharedMtx && sharedExtMx && sharedExtPOD) {
            std::lock_guard<std::mutex> lk(*sharedMtx);
            if (bestMx < *sharedExtMx - 0.5) { *sharedExtMx = bestMx; *sharedExtPOD = fpToPODV12(warm); }
        }
    } else {
        if (tryInjectOneSetIntoWarm(prob, cache, pool, warm, targetN, rng, dl, winOut, &bestMiss)) {
            if (outBestWarmMx) *outBestWarmMx = bestMx;
            if (outBestMiss) *outBestMiss = 0;
            return true;
        }
    }

    double curSumX = 0.0; for (const auto& p : warm) curSumX += p.box.maxX;
    int iter = 0, cAccept = 0, accSinceCompact = 0;
    int M = (int)warm.size();

    while (std::chrono::steady_clock::now() < dl) {
        if (abortFlag && abortFlag->load()) return false;
        iter++;
        if (extMode && iter % 20 == 0 && sharedMtx && sharedExtMx && sharedExtPOD) {
            std::lock_guard<std::mutex> lk(*sharedMtx);
            if (*sharedExtMx < bestMx - 4.0 && sharedExtPOD->size() == warm.size()) {
                warm = podToFPV12(prob, cache, *sharedExtPOD);
                compact4(prob, cache, warm, 1, false, dl, std::max(prob.L, *sharedExtMx + 2.0));
                bestMx = 0.0; curSumX = 0.0;
                for (const auto& p : warm) { bestMx = std::max(bestMx, p.box.maxX); curSumX += p.box.maxX; }
            }
        }
        double totalL = extMode ? std::max(prob.L, bestMx + 2.0) : prob.L;

        std::vector<int> idxIn;
        if (iter % 4 == 0) {
            int pick = (iter % 8 == 0) ? (M - 1 - (rng() % std::min(M, 30))) : (rng() % M);
            if (extMode && (rng() % 2 == 0)) {
                int bestP = pick;
                for (int t = 0; t < 4; ++t) { int c = rng() % M; if (warm[c].box.maxX > warm[bestP].box.maxX) bestP = c; }
                pick = bestP;
            }
            idxIn.push_back(pick);
        } else {
            int pRef = rng() % M;
            if (extMode && (rng() % 3 == 0)) {
                for (int t = 0; t < 5; ++t) { int c = rng() % M; if (warm[c].box.maxX > bestMx - 900.0) { pRef = c; break; } }
            }
            double rCx = 0.5 * (warm[pRef].box.minX + warm[pRef].box.maxX);
            double rCy = 0.5 * (warm[pRef].box.minY + warm[pRef].box.maxY);
            std::vector<std::pair<double, int>> cands;
            for (int i = 0; i < M; ++i) {
                double dx = 0.5 * (warm[i].box.minX + warm[i].box.maxX) - rCx;
                double dy = 0.5 * (warm[i].box.minY + warm[i].box.maxY) - rCy;
                double d2 = dx * dx + dy * dy;
                if (d2 <= 360.0 * 360.0) cands.push_back({d2, i});
            }
            std::sort(cands.begin(), cands.end());
            int targetK = 2 + (int)(rng() % 4);
            for (int c = 0; c < (int)cands.size() && (int)idxIn.size() < targetK; ++c) idxIn.push_back(cands[c].second);
        }
        if (idxIn.empty()) continue;

        std::vector<bool> inFlag(M, false);
        double minPx = 1e18, oldWinSumX = 0.0, oldWinMx = 0.0;
        for (int i : idxIn) {
            inFlag[i] = true;
            minPx = std::min(minPx, warm[i].box.minX);
            oldWinSumX += warm[i].box.maxX;
            oldWinMx = std::max(oldWinMx, warm[i].box.maxX);
        }
        std::vector<FastPlaced> fixed;
        fixed.reserve(M - idxIn.size());
        for (int i = 0; i < M; ++i) if (!inFlag[i]) fixed.push_back(warm[i]);

        int canvasW = (int)std::ceil(totalL) + 72;
        BitCanvas1mm subC(canvasW);
        XBuckets subG; subG.rebuild(fixed);
        for (const auto& p : fixed) subC.stampCoreScanline(*p.shape, p.dx, p.dy);
        int stBound = std::max(0, (int)std::floor(minPx) - 240);
        int hiBound = std::min((int)std::floor(totalL), (int)std::ceil(oldWinMx) + 2);

        int nTrials = (idxIn.size() == 1) ? 1 : 2;
        for (int tr = 0; tr < nTrials && std::chrono::steady_clock::now() < dl; ++tr) {
            BitCanvas1mm c2 = subC;
            XBuckets g2 = subG;
            auto trial = fixed;
            std::vector<int> seen(M + 32, 0); int stamp = 0;

            auto pOrd = idxIn;
            if (idxIn.size() >= 2) {
                if (tr == 0) {
                    std::sort(pOrd.begin(), pOrd.end(), [&](int a, int b) {
                        return prob.types[warm[a].type_idx].area > prob.types[warm[b].type_idx].area;
                    });
                } else {
                    std::shuffle(pOrd.begin(), pOrd.end(), rng);
                }
            }

            double newWinSumX = 0.0, newWinMx = 0.0;
            bool okAll = true;
            int om = (tr == 1) ? 3 : 0;
            int maxA = (idxIn.size() == 1) ? 18 : 10;
            bool fullJump = (idxIn.size() == 1 && warm[pOrd[0]].box.maxX > prob.L - 120.0);

            for (int oi : pOrd) {
                int pt = warm[oi].type_idx;
                const FastShape* origSh = warm[oi].shape;
                double bsc = 1e18, pbx = 0, pby = 0; const FastShape* bsh = nullptr;
                int blim = hiBound;
                int mySt = fullJump ? 0 : stBound;
                for (int k = -1; k < std::min<int>(maxA, (int)cache.shapes[pt].size()); ++k) {
                    const FastShape* sh = (k < 0) ? origSh : &cache.shapes[pt][k];
                    if (k >= 0 && sh == origSh) continue;
                    double tx, ty; int st0 = mySt;
                    if (findSubMmPosFast(*sh, c2, trial, g2, seen, stamp, totalL, prob.W, st0, blim, dl, tx, ty)) {
                        double sc = evalBitObj(tx, ty, sh->base.box.maxX, sh->base.box.maxY, prob.W, om, false);
                        if (sc < bsc) { bsc = sc; pbx = tx; pby = ty; bsh = sh; blim = std::min(hiBound, (int)std::ceil(bsc) + 2); }
                    }
                }
                if (!bsh) { okAll = false; break; }
                int pid = (int)trial.size();
                AABB wb{pbx, pby, pbx + bsh->base.box.maxX, pby + bsh->base.box.maxY};
                trial.push_back({warm[oi].set_id, pt, pbx, pby, bsh, wb});
                g2.add(pid, wb); c2.stampCoreScanline(*bsh, pbx, pby);
                newWinSumX += wb.maxX;
                newWinMx = std::max(newWinMx, wb.maxX);
            }

            if (okAll && (newWinSumX < oldWinSumX - 1.5 || newWinMx < oldWinMx - 1.5)) {
                cAccept++;
                accSinceCompact++;
                warm = std::move(trial);
                if (accSinceCompact >= 8 || newWinMx >= bestMx - 2.0) {
                    compact4(prob, cache, warm, 1, false, dl, totalL);
                    accSinceCompact = 0;
                }
                double nmx = 0, nsum = 0;
                for (const auto& p : warm) { nmx = std::max(nmx, p.box.maxX); nsum += p.box.maxX; }
                bool mxDrop = (nmx < bestMx - 1.5);
                curSumX = nsum;
                bestMx = std::min(bestMx, nmx);
                if (extMode) {
                    if (sharedMtx && sharedExtMx && sharedExtPOD && mxDrop) {
                        std::lock_guard<std::mutex> lk(*sharedMtx);
                        if (bestMx < *sharedExtMx - 0.5) { *sharedExtMx = bestMx; *sharedExtPOD = fpToPODV12(warm); }
                    }
                    if (bestMx <= prob.L + 1e-6) {
                        compact4(prob, cache, warm, 1, true, dl, prob.L);
                        bestMx = 0; for (const auto& p : warm) bestMx = std::max(bestMx, p.box.maxX);
                        if (bestMx <= prob.L + 1e-6) {
                            reassignSetIds(prob, warm);
                            auto vr = verifySolution(prob, toPlacedPieces(warm));
                            if (vr.valid && vr.numSets >= targetN) {
                                winOut = std::move(warm);
                                if (outBestWarmMx) *outBestWarmMx = bestMx;
                                if (outBestMiss) *outBestMiss = 0;
                                return true;
                            }
                        }
                    }
                } else if (mxDrop || (cAccept % 12 == 0)) {
                    int remI = prob.totalPiecesPerSet;
                    if (tryInjectOneSetIntoWarm(prob, cache, pool, warm, targetN, rng, dl, winOut, &remI)) {
                        if (outBestWarmMx) *outBestWarmMx = bestMx;
                        if (outBestMiss) *outBestMiss = 0;
                        return true;
                    }
                    bestMiss = std::min(bestMiss, remI);
                }
                break;
            }
        }
    }
    if (outBestWarmMx) *outBestWarmMx = bestMx;
    if (outBestMiss) *outBestMiss = bestMiss;
    if (outBestWarmFP) *outBestWarmFP = std::move(warm);
    return false;
}

#ifndef V12_NO_MAIN
static std::vector<int> parseIdsSpec(const std::string& spec) {
    std::vector<int> ids;
    if (spec.empty()) return ids;
    if (spec[0] == '@') {
        std::ifstream ifs(spec.substr(1));
        std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        for (char& ch : s) if (ch == ',' || ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
        std::istringstream iss(s); int v;
        while (iss >> v) ids.push_back(v);
        return ids;
    }
    size_t dash = spec.find('-');
    if (dash != std::string::npos && spec.find(',') == std::string::npos) {
        int a = std::stoi(spec.substr(0, dash)), b = std::stoi(spec.substr(dash + 1));
        for (int i = a; i <= b; ++i) ids.push_back(i);
        return ids;
    }
    std::stringstream ss(spec); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::stoi(tok));
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: v12_solver <in_dir> <out_dir> <warm_best_dir|none> <ids_spec|@file> [budget_sec=90] [min_n_file=none] [threads=8]\n";
        return 1;
    }
    std::string inDir = argv[1];
    std::string outDir = argv[2];
    std::string warmDir = argv[3];
    std::vector<int> ids = parseIdsSpec(argv[4]);
    double budgetSec = (argc >= 6) ? std::stod(argv[5]) : 90.0;
    std::string minNFile = (argc >= 7) ? argv[6] : "none";
    int nThreads = (argc >= 8) ? std::max(1, std::min(16, std::stoi(argv[7]))) : 8;
    std::unordered_map<int, int> knownMinN;
    if (minNFile != "none" && minNFile != "-") {
        std::ifstream mf(minNFile);
        int fid = 0, fn_val = 0;
        while (mf >> fid >> fn_val) knownMinN[fid] = fn_val;
    }
    fs::create_directories(outDir);

    std::cout << "=== V12 Collaborative Multi-Engine Solver (" << ids.size()
              << " targets, budget=" << budgetSec << "s/file, " << nThreads << " threads/file) ===\n" << std::flush;

    for (int id : ids) {
        std::ostringstream fn;
        fn << inDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
        if (!fs::exists(fn.str())) {
            std::cerr << "[WARN] Missing " << fn.str() << "\n";
            continue;
        }
        auto fileStart = std::chrono::steady_clock::now();
        auto fileDL = fileStart + std::chrono::milliseconds((long long)(budgetSec * 1000.0));

        Problem prob = loadProblem(fn.str());
        FastCache cache; cache.build(prob);
        int nMax = (int)(prob.L * prob.W / prob.setArea);

        std::vector<FastPlaced> realWarmFP;
        int warmN = 0; double warmWA = 1e18;
        if (warmDir != "none" && warmDir != "-") {
            std::ostringstream wfn;
            wfn << warmDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
            if (loadWarmBestV12(prob, cache, wfn.str(), realWarmFP, warmN) && warmN > 0) {
                auto wvr = verifySolution(prob, toPlacedPieces(realWarmFP));
                if (wvr.valid) warmWA = wvr.wasteArea;
            }
        }
        int floorN = knownMinN.count(id) ? knownMinN[id] : 0;
        if (warmN < floorN) {
            realWarmFP.clear();
            warmN = floorN;
            warmWA = 1e18;
        }
        int initWarmN = warmN;
        int curBestN = warmN;
        bool hasNewBest = false;
        std::vector<PlacedPiece> curBestPlaced;
        VerifyResult curBestVR; curBestVR.valid = false; curBestVR.numSets = warmN; curBestVR.wasteArea = warmWA;
        std::string curWinAlgo = "KEEP";

        auto poolCross = buildPooledChoicesV11(prob, cache, true, true, 16, 18);
        auto poolFree  = buildPooledChoicesV11(prob, cache, true, false, 24, 18);

        std::vector<int> ordArea(prob.types.size());
        std::iota(ordArea.begin(), ordArea.end(), 0);
        std::sort(ordArea.begin(), ordArea.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });

        std::vector<MetaItem> fullCrossMetas;
        {
            std::vector<int> rq(prob.types.size());
            for (size_t t = 0; t < prob.types.size(); ++t) rq[t] = prob.types[t].quantity;
            for (size_t i = 0; i < ordArea.size(); ++i) {
                int t1 = ordArea[i];
                while (rq[t1] > 0) {
                    RawPairCandidate best{-1.0, t1, -1, 0, 0, 0, 0, 0, 0};
                    for (size_t j = i; j < ordArea.size(); ++j) {
                        int t2 = ordArea[j];
                        if ((t1 == t2 && rq[t1] < 2) || (t1 != t2 && rq[t2] <= 0)) continue;
                        if (prob.types[t2].area < 0.08 * prob.types[ordArea[0]].area) continue;
                        auto rc = findTightestPair(prob, cache, t1, t2, 0, prob.W);
                        if (rc.score > best.score) best = rc;
                    }
                    if (best.score > 0.65 && best.tB >= 0) {
                        auto pm = makeMetaFromPair(prob, cache, best, prob.L, prob.W);
                        if (!pm.vars.empty()) { fullCrossMetas.push_back(std::move(pm)); rq[t1]--; rq[best.tB]--; continue; }
                    }
                    fullCrossMetas.push_back(makeSingleMeta(prob, cache, t1, 20));
                    rq[t1]--;
                }
            }
            std::sort(fullCrossMetas.begin(), fullCrossMetas.end(), [](const MetaItem& a, const MetaItem& b){ return a.totalArea > b.totalArea; });
        }

        double lastSharedMx = 1e18;

        // Multi-stage escalation loop: keep trying targetN = curBestN + 1 as long as time & feasible util remain!
        while (curBestN < nMax && std::chrono::steady_clock::now() < fileDL - std::chrono::milliseconds(500)) {
            int targetN = curBestN + 1;
            double targetUtil = (double)targetN * prob.setArea / (prob.L * prob.W);
            if (curBestN > 0 && targetUtil > 0.885) break;
#ifdef V12_TRACE
            std::cerr << "[TRACE] id=" << id << " stage targetN=" << targetN << "/" << nMax << "\n" << std::flush;
#endif
            auto stageStart = std::chrono::steady_clock::now();
            auto dl = fileDL;
            auto dlSeeds = std::min(dl, stageStart + std::chrono::milliseconds(9000));
            size_t reqSz = (size_t)targetN * (size_t)prob.totalPiecesPerSet;

            std::vector<std::vector<FastPlaced>> seeds(8);
            std::vector<double> unitW(prob.types.size(), 1.0);
            #pragma omp parallel num_threads(8)
            {
                int stid = omp_get_thread_num();
                double mx = 0;
                if (stid == 0)      packSkylineV11(prob, cache, targetN, fullCrossMetas, 8200.0, dlSeeds, seeds[0], mx);
                else if (stid == 1) packCrossDynColFitV11(prob, cache, targetN, poolCross, 4, 8200.0, unitW, dlSeeds, seeds[1], mx);
                else if (stid == 2) packCrossDynColFitV11(prob, cache, targetN, poolCross, 0, 8200.0, unitW, dlSeeds, seeds[2], mx);
                else if (stid == 3) packCrossDynColFitV11(prob, cache, targetN, poolFree,  0, 8200.0, unitW, dlSeeds, seeds[3], mx);
                else if (stid == 4) packCrossDynColFitV11(prob, cache, targetN, poolFree,  4, 8200.0, unitW, dlSeeds, seeds[4], mx);
                else if (stid == 5) packHorizLanesV11(prob, cache, targetN, 1, 8200.0, unitW, dlSeeds, seeds[5], mx);
                else if (stid == 6) packSandwichV11(prob, cache, targetN, true, 8200.0, dlSeeds, seeds[6], mx);
                else                seeds[7] = packMetaBit1mm(prob, cache, fullCrossMetas, 1, 3, false, dlSeeds, mx, 8200.0, targetN);
            }

            std::atomic<bool> solved(false);
            std::vector<FastPlaced> winSol;
            std::string winAlgo = "NONE";
            std::mutex extMtx;
            double sharedExtMx = 1e18;
            std::vector<SharedPlacedV12> sharedExtPOD;

            // WarmBest + 1-set injection seed
            std::vector<FastPlaced> warmExtSeed; double warmExtMx = 1e18;
            if (!realWarmFP.empty() && realWarmFP.size() == (size_t)curBestN * (size_t)prob.totalPiecesPerSet) {
                warmExtSeed = realWarmFP;
                compact4(prob, cache, warmExtSeed, 1, true, dlSeeds, prob.L);
                double wmx = 0; for (const auto& p : warmExtSeed) wmx = std::max(wmx, p.box.maxX);
                BitCanvas1mm wc(8700);
                for (const auto& p : warmExtSeed) wc.stampPlaced1mm(p);
                int stTail = std::max(0, (int)std::floor(wmx) - 400);
                bool okW = true;
                std::vector<int> addSet;
                for (int t : ordArea) for (int q = 0; q < prob.types[t].quantity; ++q) addSet.push_back(t);
                for (int pt : addSet) {
                    double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr; int blim = 8550;
                    for (size_t a = 0; a < std::min<size_t>(20, cache.shapes[pt].size()); ++a) {
                        double tx, ty; int st0 = stTail;
                        if (findBitset1mm(cache.shapes[pt][a], wc, 8550.0, prob.W, st0, blim, 2, false, tx, ty)) {
                            double sc = evalBitObj(tx, ty, cache.shapes[pt][a].base.box.maxX, cache.shapes[pt][a].base.box.maxY, prob.W, 3, false);
                            if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &cache.shapes[pt][a]; blim = std::min(8550, (int)std::ceil(bsc) + 2); }
                        }
                    }
                    if (!bsh) { okW = false; break; }
                    AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                    warmExtSeed.push_back({targetN, pt, bx, by, bsh, wb});
                    wc.stampPlaced1mm(warmExtSeed.back());
                }
                if (okW && warmExtSeed.size() == reqSz) {
                    reassignSetIds(prob, warmExtSeed);
                    compact4(prob, cache, warmExtSeed, 1, true, dlSeeds, 8550.0);
                    warmExtMx = 0; for (const auto& p : warmExtSeed) warmExtMx = std::max(warmExtMx, p.box.maxX);
                    sharedExtMx = warmExtMx; sharedExtPOD = fpToPODV12(warmExtSeed);
                    if (warmExtMx <= prob.L + 1e-6) {
                        auto vr = verifySolution(prob, toPlacedPieces(warmExtSeed));
                        if (vr.valid && vr.numSets >= targetN) {
                            solved.store(true); winSol = warmExtSeed; winAlgo = "V12-WarmInject";
                        }
                    }
                } else warmExtSeed.clear();
            }

            std::vector<FastPlaced> bestFreshSeed; double bestFreshMx = 1e18;
            for (int si = 0; si < 8 && !solved.load(); ++si) {
                if (seeds[si].size() == reqSz) {
                    auto sCopy = seeds[si];
                    reassignSetIds(prob, sCopy);
                    compact4(prob, cache, sCopy, 1, true, dlSeeds, 8200.0);
                    double smx = 0; for (const auto& p : sCopy) smx = std::max(smx, p.box.maxX);
                    if (smx < bestFreshMx) { bestFreshMx = smx; bestFreshSeed = sCopy; }
                    if (smx < sharedExtMx) { sharedExtMx = smx; sharedExtPOD = fpToPODV12(sCopy); }
                    if (smx <= prob.L + 1e-6) {
                        auto vr = verifySolution(prob, toPlacedPieces(sCopy));
                        if (vr.valid && vr.numSets >= targetN) {
                            solved.store(true); winSol = std::move(sCopy); winAlgo = "V12-StructSeed" + std::to_string(si);
                        }
                    }
                }
            }

            std::vector<FastCache> threadCaches(nThreads, cache);
            double stageRemMs = std::chrono::duration<double, std::milli>(dl - std::chrono::steady_clock::now()).count();
            bool useExtraSparrowOnT6 = (!warmExtSeed.empty() && warmExtMx <= 6380.0);

            #pragma omp parallel num_threads(nThreads) if(!solved.load() && stageRemMs > 500.0)
            {
                int tid = omp_get_thread_num();
#ifdef V12_TRACE
                #pragma omp critical
                std::cerr << "[TRACE] enter T" << tid << " targetN=" << targetN << "\n" << std::flush;
#endif
                std::mt19937 rng(9001 + id * 31 + tid * 1337 + targetN * 7);
                FastCache& localCache = threadCaches[tid];

                if (!solved.load() && tid == 0 && !realWarmFP.empty()) {
                    // T0: Cascade SubMm Micro-LNS + Overflow Absorption directly on curBestN!
                    std::vector<FastPlaced> cOut;
                    if (runCascadeWarmCompressV12(prob, localCache, poolCross, realWarmFP, targetN, rng, dl, cOut, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &solved)) {
                        auto vr = verifySolution(prob, toPlacedPieces(cOut));
                        if (vr.valid && vr.numSets >= targetN) {
                            #pragma omp critical
                            if (!solved.load()) { solved.store(true); winSol = std::move(cOut); winAlgo = "V12-CascadeWarm(T0)"; }
                        }
                    }
                } else if (!solved.load() && tid == 3 && (!warmExtSeed.empty() || !sharedExtPOD.empty())) {
                    // T3: Micro-LNS (35% time) -> Collaborative SparrowV12 (65% time)!
                    std::vector<FastPlaced> wSrc;
                    if (!warmExtSeed.empty()) wSrc = warmExtSeed;
                    else { std::lock_guard<std::mutex> lk(extMtx); wSrc = podToFPV12(prob, localCache, sharedExtPOD); }
                    std::vector<FastPlaced> cOut, squeezedWarm;
                    auto dlCas = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds((long long)(stageRemMs * 0.35)));
                    if (runCascadeWarmCompressV12(prob, localCache, poolFree, wSrc, targetN, rng, dlCas, cOut, nullptr, nullptr, &squeezedWarm, &sharedExtMx, &sharedExtPOD, &extMtx, &solved)) {
                        auto vr = verifySolution(prob, toPlacedPieces(cOut));
                        if (vr.valid && vr.numSets >= targetN) {
                            #pragma omp critical
                            if (!solved.load()) { solved.store(true); winSol = std::move(cOut); winAlgo = "V12-ExtMicroLNS(T3)"; }
                        }
                    } else if (!solved.load() && !squeezedWarm.empty() && std::chrono::steady_clock::now() < dl) {
                        std::vector<FastPlaced> emptyFP, spOut; std::vector<int> emptyL;
                        if (sparrowStripCompressV12(prob, localCache, targetN, fullCrossMetas, ordArea, emptyFP, emptyFP, squeezedWarm, emptyFP, emptyL, false, rng, dl, spOut, &sharedExtMx, &sharedExtPOD, &extMtx, &solved)) {
                            auto vr = verifySolution(prob, toPlacedPieces(spOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                #pragma omp critical
                                if (!solved.load()) { solved.store(true); winSol = std::move(spOut); winAlgo = "V12-MicroLNS+SparrowV12(T3)"; }
                            }
                        }
                    }
                } else if (!solved.load() && (tid == 1 || tid == 2 || tid == 7 || (tid == 6 && useExtraSparrowOnT6) || (tid >= 8 && (tid % 2 == 0)))) {
                    // T1, T2, T7 (+T6 on near-green, +even>=8): Collaborative SparrowV12 + Jostle!
                    std::vector<FastPlaced> mySeed;
                    if (tid == 1 && !warmExtSeed.empty())      mySeed = warmExtSeed;
                    else if (tid == 2 && !bestFreshSeed.empty()) mySeed = bestFreshSeed;
                    else { std::lock_guard<std::mutex> lk(extMtx); mySeed = !sharedExtPOD.empty() ? podToFPV12(prob, localCache, sharedExtPOD) : bestFreshSeed; }

                    bool forceFresh = mySeed.empty();
                    if (!forceFresh && reqSz <= 420 && tid == 2) {
                        std::vector<FastPlaced> jOut; double jMx = 1e18;
                        auto dlJ = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds((long long)(stageRemMs * 0.22)));
                        if (runJostleV12(prob, localCache, targetN, mySeed, rng, dlJ, jOut, jMx)) {
                            auto vr = verifySolution(prob, toPlacedPieces(jOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                #pragma omp critical
                                if (!solved.load()) { solved.store(true); winSol = std::move(jOut); winAlgo = "V12-Jostle(T2)"; }
                            }
                        }
                        if (!jOut.empty()) {
                            std::lock_guard<std::mutex> lk(extMtx);
                            if (jMx < sharedExtMx) { sharedExtMx = jMx; sharedExtPOD = fpToPODV12(jOut); mySeed = jOut; }
                        }
                    }
                    if (!solved.load() && std::chrono::steady_clock::now() < dl) {
                        std::vector<FastPlaced> emptyFP, spOut; std::vector<int> emptyL;
                        if (sparrowStripCompressV12(prob, localCache, targetN, fullCrossMetas, ordArea, emptyFP, emptyFP, mySeed, emptyFP, emptyL, forceFresh, rng, dl, spOut, &sharedExtMx, &sharedExtPOD, &extMtx, &solved)) {
                            auto vr = verifySolution(prob, toPlacedPieces(spOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                #pragma omp critical
                                if (!solved.load()) { solved.store(true); winSol = std::move(spOut); winAlgo = "V12-CollabSparrowV12(T" + std::to_string(tid) + ")"; }
                            }
                        }
                    }
                } else if (!solved.load()) {
                    // T4, T5 (+T6 on low/red sets, +T0 fallback if no warm): Multi-Recipe OverflowRuin + SubMm!
                    const auto& pUse = (tid % 2 == 0) ? poolCross : poolFree;
                    int rep = (tid == 0) ? 3 : ((tid == 4) ? 0 : ((tid == 5) ? 1 : ((tid >= 8) ? (tid - 4) : 2))); // rep%4==1 uses warm prefix
                    const auto* warm = (rep % 4 == 1)
                        ? (!realWarmFP.empty() ? &realWarmFP : (!bestFreshSeed.empty() ? &bestFreshSeed : nullptr))
                        : nullptr;
                    while (!solved.load() && std::chrono::steady_clock::now() < dl) {
                        std::vector<FastPlaced> rOut, extSeed; double extMx = 1e18;
                        auto dlTry = std::min(dl, std::chrono::steady_clock::now() + std::chrono::seconds(16));
                        if (runOverflowRuinV12(prob, localCache, targetN, pUse, rep, warm, rng, dlTry, rOut, &extSeed, &extMx, &solved)) {
                            auto vr = verifySolution(prob, toPlacedPieces(rOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                #pragma omp critical
                                if (!solved.load()) { solved.store(true); winSol = std::move(rOut); winAlgo = "V12-OverflowRuin(T" + std::to_string(tid) + ")"; }
                            }
                        } else if (!solved.load() && !extSeed.empty() && std::chrono::steady_clock::now() < dl) {
                            {
                                std::lock_guard<std::mutex> lk(extMtx);
                                if (extMx < sharedExtMx) { sharedExtMx = extMx; sharedExtPOD = fpToPODV12(extSeed); }
                            }
                            if (extMx < 7600.0) {
                                std::vector<FastPlaced> emptyFP, spOut; std::vector<int> emptyL;
                                if (sparrowStripCompressV12(prob, localCache, targetN, fullCrossMetas, ordArea, emptyFP, emptyFP, extSeed, emptyFP, emptyL, false, rng, dl, spOut, &sharedExtMx, &sharedExtPOD, &extMtx, &solved)) {
                                    auto vr = verifySolution(prob, toPlacedPieces(spOut));
                                    if (vr.valid && vr.numSets >= targetN) {
                                        #pragma omp critical
                                        if (!solved.load()) { solved.store(true); winSol = std::move(spOut); winAlgo = "V12-TailSeed+SparrowV12(T" + std::to_string(tid) + ")"; }
                                    }
                                }
                            }
                        }
                        rep += 4;
                    }
                }
#ifdef V12_TRACE
                #pragma omp critical
                std::cerr << "[TRACE] exit T" << tid << " targetN=" << targetN << "\n" << std::flush;
#endif
            } // threadCaches outlive verify below if copied synchronously before scope end!

            lastSharedMx = std::min(lastSharedMx, sharedExtMx);
            if (solved.load()) {
#ifdef V12_TRACE
                std::cerr << "[TRACE] post-omp solved=1 winAlgo=" << winAlgo << " sz=" << winSol.size() << "\n" << std::flush;
#endif
                auto placedWin = toPlacedPieces(winSol);
                auto vr = verifySolution(prob, placedWin);
#ifdef V12_TRACE
                std::cerr << "[TRACE] verified valid=" << vr.valid << " numSets=" << vr.numSets << " curBestN=" << curBestN << "\n" << std::flush;
#endif
                if (vr.valid && vr.numSets > curBestN) {
                    curBestN = vr.numSets;
                    curBestVR = vr;
                    curWinAlgo = winAlgo;
                    hasNewBest = true;

                    // Escalate warm anchor AND re-resolve any extraShapes into master cache BEFORE toPlacedPieces!
                    realWarmFP = std::move(winSol);
                    std::unordered_map<const FastShape*, const FastShape*> ptrMap;
                    for (auto& fpItem : realWarmFP) {
                        auto mit = ptrMap.find(fpItem.shape);
                        if (mit != ptrMap.end()) { fpItem.shape = mit->second; continue; }
                        const FastShape* resolved = nullptr;
                        for (const auto& ms : cache.shapes[fpItem.type_idx]) {
                            if (fpItem.shape == &ms) { resolved = &ms; break; }
                        }
                        if (!resolved) {
                            resolved = cache.addExtra(RotatedShape(fpItem.shape->base), false);
                        }
                        ptrMap[fpItem.shape] = resolved;
                        fpItem.shape = resolved;
                    }
                    curBestPlaced = toPlacedPieces(realWarmFP);
                    lastSharedMx = 1e18;
#ifdef V12_TRACE
                    std::cerr << "[TRACE] resolved escalating to " << (curBestN + 1) << "\n" << std::flush;
#endif
                    continue;
                }
            }
            break; // Could not reach targetN -> stop escalating this file
        }
#ifdef V12_TRACE
        std::cerr << "[TRACE] post-while before writeJson id=" << id << "\n" << std::flush;
#endif

        double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - fileStart).count();
        std::ostringstream outFn;
        outFn << outDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
        if (hasNewBest && curBestVR.valid) {
            writeSolutionJson(prob, curBestPlaced, outFn.str());
            double mxUsed = 0.0; for (const auto& pp : curBestPlaced) mxUsed = std::max(mxUsed, pp.box.maxX);
            std::cout << "[V12] set_" << std::setw(6) << std::setfill('0') << id
                      << " | n=" << curBestVR.numSets << "/" << nMax << " (prev " << initWarmN << ")"
                      << " | util=" << std::fixed << std::setprecision(2) << (curBestVR.utilization * 100.0) << "%"
                      << " | WA=" << std::fixed << std::setprecision(2) << curBestVR.wasteArea
                      << " | maxX=" << std::fixed << std::setprecision(2) << mxUsed
                      << " | time=" << std::fixed << std::setprecision(2) << totalSec << "s"
                      << " | algo=" << curWinAlgo << " | UP\n" << std::flush;
        } else {
            double utilOld = (initWarmN > 0) ? (initWarmN * prob.setArea / (prob.L * prob.W) * 100.0) : 0.0;
            std::cout << "[V12] set_" << std::setw(6) << std::setfill('0') << id
                      << " | n=" << curBestN << "/" << nMax << " (prev " << initWarmN << ")"
                      << " | util=" << std::fixed << std::setprecision(2) << utilOld << "%"
                      << " | bestTryMx=" << std::fixed << std::setprecision(2) << lastSharedMx
                      << " | time=" << std::fixed << std::setprecision(2) << totalSec << "s"
                      << " | KEEP\n" << std::flush;
        }
    }
    return 0;
}
#endif
