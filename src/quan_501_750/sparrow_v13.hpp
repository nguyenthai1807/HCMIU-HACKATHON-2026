#pragma once
// V13 Collaborative Sparrow with Analytic NFP-Ray Pocket Snaps & Exact Tangent Ruin-Recreate

#include <atomic>
#include <mutex>
#include <vector>

struct SharedPlacedV13 {
    int set_id = 0;
    int type_idx = 0;
    double dx = 0.0, dy = 0.0, angle = 0.0;
};

inline bool sparrowStripCompressV13(const Problem& prob, FastCache& cache, const NFPCache& nfpCache,
                                    int targetN, const std::vector<MetaItem>& pairMetas,
                                    const std::vector<int>& ordArea,
                                    const std::vector<FastPlaced>& seedBestFP,
                                    const std::vector<FastPlaced>& seedAltFP,
                                    const std::vector<FastPlaced>& seedExtTargetFP,
                                    bool forceFreshInits,
                                    std::mt19937& rng,
                                    std::chrono::steady_clock::time_point deadline,
                                    std::vector<FastPlaced>& fpOut,
                                    double* sharedBestMx = nullptr,
                                    std::vector<SharedPlacedV13>* sharedBestPOD = nullptr,
                                    std::mutex* sharedMtx = nullptr,
                                    const std::atomic<bool>* abortFlag = nullptr,
                                    std::vector<FastPlaced>* bestCompressedOut = nullptr,
                                    bool aggressiveFinalPush = false) {
    size_t reqSz = (size_t)targetN * (size_t)prob.totalPiecesPerSet;
    const double L_EXT = 8200.0;
    auto dlInit = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(1800));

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
        XBuckets g0; g0.rebuild(fp0);
        std::vector<int> seen0(reqSz + 32, 0); int stp0 = 0;
        double seedMx = 0.0;
        for (const auto& p : fp0) seedMx = std::max(seedMx, p.box.maxX);
        double xStart = std::max(0.0, seedMx - 1500.0);
        std::vector<double> yLevels;
        for (int t : ordArea) {
            for (int q = 0; q < prob.types[t].quantity; ++q) {
                if (std::chrono::steady_clock::now() >= dlInit) return {};
                double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
                for (size_t a = 0; a < std::min<size_t>(16, cache.shapes[t].size()); ++a) {
                    const auto& sh = cache.shapes[t][a];
                    buildBandYLevels(sh.base.box.maxY, 0.0, prob.W, xStart, L_EXT, V9_GAP, fp0, yLevels, false, 90.0);
                    double blim = std::min(L_EXT, bsc + 2.0);
                    for (double ty : yLevels) {
                        double tx = 0;
                        if (findExactMinXAtYFast(sh, cache, nfpCache, t, ty, fp0, g0, L_EXT, prob.W, xStart, blim, seen0, stp0, tx)) {
                            double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, 0, false);
                            if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min(L_EXT, bsc + 1.0); }
                        }
                    }
                }
                if (!bsh) return {};
                int pid = (int)fp0.size();
                AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                fp0.push_back({targetN, t, bx, by, bsh, wb});
                g0.add(pid, wb);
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

    if (!pairMetas.empty() && std::chrono::steady_clock::now() < dlInit && fpBest.empty()) {
        double mx = 0.0;
        considerInit(packMetaBit1mm(prob, cache, pairMetas, 1, 3, false, dlInit, mx, L_EXT, targetN));
        if (std::chrono::steady_clock::now() < dlInit)
            considerInit(packMetaBit1mm(prob, cache, pairMetas, 1, 0, false, dlInit, mx, L_EXT, targetN));
    }

    if (fpBest.size() != reqSz && std::chrono::steady_clock::now() < dlInit) {
        double mx = 0.0; std::vector<int> noBias;
        considerInit(packBitSeq1mm(prob, cache, ordArea, 3, 2, true, false, noBias, dlInit, mx, 24, L_EXT, targetN));
    }

    if (fpBest.size() != reqSz) return false;
    if (bestMaxX <= prob.L + 1e-6) {
        compact4(prob, cache, fpBest, 1, true, deadline, prob.L);
        double nmx = 0; for (const auto& p : fpBest) nmx = std::max(nmx, p.box.maxX);
        if (nmx <= prob.L + 1e-6) { reassignSetIds(prob, fpBest); fpOut = std::move(fpBest); return true; }
    }
    if (bestMaxX > 8150.0) return false;

    double L_cur = bestMaxX;
    double stepFrac = 0.25;
    int failShrink = 0;
    auto pairKey = [](int a, int b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return ((uint64_t)a << 32) | (uint32_t)b;
    };
    auto toPOD = [&](const std::vector<FastPlaced>& src) {
        std::vector<SharedPlacedV13> dst; dst.reserve(src.size());
        for (const auto& p : src) dst.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape ? p.shape->base.angle : 0.0});
        return dst;
    };
    auto fromPOD = [&](const std::vector<SharedPlacedV13>& src) {
        std::vector<FastPlaced> dst; dst.reserve(src.size());
        for (const auto& sp : src) {
            const FastShape* ls = prob.types[sp.type_idx].isCircle ? &cache.shapes[sp.type_idx][0] : getContShape(sp.type_idx, sp.angle);
            if (!ls) ls = &cache.shapes[sp.type_idx][0];
            AABB wb{sp.dx, sp.dy, sp.dx + ls->base.box.maxX, sp.dy + ls->base.box.maxY};
            dst.push_back({sp.set_id, sp.type_idx, sp.dx, sp.dy, ls, wb});
        }
        return dst;
    };
    if (sharedMtx && sharedBestMx && sharedBestPOD) {
        std::lock_guard<std::mutex> lk(*sharedMtx);
        if (bestMaxX < *sharedBestMx - 0.5) { *sharedBestMx = bestMaxX; *sharedBestPOD = toPOD(fpBest); }
    }

    while (L_cur > prob.L && std::chrono::steady_clock::now() < deadline) {
        if (abortFlag && abortFlag->load()) return false;
        if (sharedMtx && sharedBestMx && sharedBestPOD) {
            std::lock_guard<std::mutex> lk(*sharedMtx);
            if (*sharedBestMx < L_cur - 3.0 && sharedBestPOD->size() == reqSz) {
                fpBest = fromPOD(*sharedBestPOD);
                compact4(prob, cache, fpBest, 1, false, deadline, std::max(prob.L, *sharedBestMx + 10.0));
                double nmx = 0; for (const auto& p : fpBest) nmx = std::max(nmx, p.box.maxX);
                L_cur = nmx; failShrink = 0; stepFrac = 0.25;
                if (L_cur <= prob.L + 1e-6) {
                    compact4(prob, cache, fpBest, 1, true, deadline, prob.L);
                    nmx = 0; for (const auto& p : fpBest) nmx = std::max(nmx, p.box.maxX);
                    if (nmx <= prob.L + 1e-6) { reassignSetIds(prob, fpBest); fpOut = std::move(fpBest); if (bestCompressedOut) *bestCompressedOut = fpOut; return true; }
                }
            }
        }
        if (bestCompressedOut) *bestCompressedOut = fpBest;

        auto now = std::chrono::steady_clock::now();
        double remMs = std::chrono::duration<double, std::milli>(deadline - now).count();
        double over = L_cur - prob.L;
        double minStep = (over <= 35.0 && failShrink > 0) ? 2.5 : ((remMs > 7000.0) ? 7.0 : 12.0);
        double stepMm = std::max(minStep, std::min(55.0, over * stepFrac));
        bool finalPush = (over <= 6.0 && (failShrink == 0 || over <= 4.0)) ||
                         (remMs < 5500.0 && over <= 48.0) ||
                         (aggressiveFinalPush && over <= 70.0 && failShrink == 0);
        double L_next = finalPush ? prob.L : std::max(prob.L, L_cur - stepMm);
        auto stepDL = (L_next <= prob.L + 0.5) ? deadline
                      : std::min(deadline, now + std::chrono::milliseconds((long long)std::min(remMs * 0.45, std::max(1000.0, remMs * ((over <= 35.0) ? 0.55 : 0.28)))));

        auto fp = fpBest;
        int M = (int)fp.size();
        bool propSqueeze = (M >= 150 && (L_cur - L_next) <= 55.0 && (failShrink % 2 == 1 || L_next <= prob.L + 1.0));
        double scaleR = (L_cur > 1.0) ? (L_next / L_cur) : 1.0;
        for (int i = 0; i < M; ++i) {
            double sw = fp[i].shape->base.box.maxX;
            if (propSqueeze) {
                double ndx = std::max(0.0, std::min(L_next - sw, fp[i].dx * scaleR));
                fp[i].dx = ndx; fp[i].box.minX = ndx; fp[i].box.maxX = ndx + sw;
            } else if (fp[i].box.maxX > L_next) {
                double ndx = std::max(0.0, L_next - sw - (rng() % 10) * 0.5);
                fp[i].dx = ndx; fp[i].box.minX = ndx; fp[i].box.maxX = ndx + sw;
            }
        }

        XBuckets grid; grid.rebuild(fp);
        std::vector<int> seen(M + 40, 0); int stamp = 0;
        std::unordered_map<uint64_t, double> mu;
        auto getMu = [&](int a, int b) { auto it = mu.find(pairKey(a, b)); return (it == mu.end()) ? 1.0 : it->second; };

        auto evalPieceEx = [&](int i, const FastShape& sh, double dx, double dy, int skipB,
                               std::vector<std::pair<int, double>>* colsOut) -> double {
            double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
            if (dx < 0.0 || dy < 0.0 || dx + sw > L_next || dy + shh > prob.W) return 1e12;
            AABB box{dx, dy, dx + sw, dy + shh};
            int gx = (int)std::round(dx), gy = (int)std::round(dy);
            int b0 = std::max(0, (int)std::floor((dx - V9_GAP) / XBuckets::BUCKET_W));
            int b1 = std::min(XBuckets::NUM_B - 1, (int)std::floor((dx + sw + V9_GAP) / XBuckets::BUCKET_W));
            ++stamp; double sum = 0.0; if (colsOut) colsOut->clear();
            for (int b = b0; b <= b1; ++b) {
                for (int j : grid.buckets[b]) {
                    if (j == i || j == skipB || seen[j] == stamp) continue;
                    seen[j] = stamp; const auto& p = fp[j];
                    if (!box.overlapsGap(p.box, V9_GAP)) continue;
                    if (!fastPolySeparated(sh, dx, dy, box, *p.shape, p.dx, p.dy, p.box, V9_GAP)) {
                        double pen = pairBitOverlapPx(sh, gx, gy, *p.shape, (int)std::round(p.dx), (int)std::round(p.dy)) + 2.0;
                        sum += getMu(i, j) * pen + 40.0;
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
        std::vector<double> yLevels;
        int stagnate = 0, stallRound = 0, iter = 0;
        size_t bestStepCols = colList.size();
        auto bestStepFP = fp;
        double T = 24.0;

        while (!colList.empty() && std::chrono::steady_clock::now() < stepDL && iter < 6500 && !(abortFlag && abortFlag->load())) {
            iter++;
            T = std::max(0.8, T * 0.9965);
            if ((iter % 300) == 0) for (auto& kv : mu) kv.second = 1.0 + 0.85 * (kv.second - 1.0);

            // Analytic NFP-Ray Pocket/Slice Ruin & Exact Recreate when stagnating!
            if (colList.size() <= 18 && stagnate > 0 && (stagnate % 5 == 0) && M <= 1500 && L_next <= prob.L + 300.0) {
                int cref = colList[rng() % colList.size()];
                double rCx = 0.5 * (fp[cref].box.minX + fp[cref].box.maxX);
                double rCy = 0.5 * (fp[cref].box.minY + fp[cref].box.maxY);
                std::vector<int> pocket; std::vector<bool> inP(M, false);
                for (int ci : colList) if (!inP[ci]) { inP[ci] = true; pocket.push_back(ci); }
                std::vector<std::pair<double, int>> candsN;
                for (int i = 0; i < M; ++i) {
                    if (inP[i]) continue;
                    double dx = 0.5 * (fp[i].box.minX + fp[i].box.maxX) - rCx;
                    double dy = (stagnate % 10 == 0) ? 0.0 : (0.5 * (fp[i].box.minY + fp[i].box.maxY) - rCy);
                    double d2 = dx * dx + dy * dy;
                    if (d2 <= 480.0 * 480.0) candsN.push_back({d2, i});
                }
                std::sort(candsN.begin(), candsN.end());
                size_t maxPocket = (size_t)std::min<int>(18, std::max<int>((int)colList.size() + 6, M / 2));
                for (size_t k = 0; k < candsN.size() && pocket.size() < maxPocket; ++k) {
                    inP[candsN[k].second] = true; pocket.push_back(candsN[k].second);
                }
                if (pocket.size() >= colList.size() && pocket.size() <= 18) {
                    std::vector<FastPlaced> fixed; fixed.reserve(M - pocket.size());
                    double pMinX = L_next;
                    for (int i = 0; i < M; ++i) {
                        if (!inP[i]) fixed.push_back(fp[i]);
                        else pMinX = std::min(pMinX, fp[i].box.minX);
                    }
                    XBuckets subGBase; subGBase.rebuild(fixed);
                    double xWinStart = std::max(0.0, pMinX - 180.0);
                    for (int tr = 0; tr < 3 && std::chrono::steady_clock::now() < stepDL; ++tr) {
                        auto pOrd = pocket;
                        if (tr == 0) std::sort(pOrd.begin(), pOrd.end(), [&](int a, int b) { return prob.types[fp[a].type_idx].area > prob.types[fp[b].type_idx].area; });
                        else std::shuffle(pOrd.begin(), pOrd.end(), rng);
                        int om = (tr == 0) ? 3 : ((tr == 1) ? 0 : 2);
                        XBuckets subG = subGBase;
                        std::vector<int> subSeen(M + 40, 0); int subSt = 0;
                        auto fpTrial = fixed; bool okP = true;
                        for (int idx : pOrd) {
                            if (std::chrono::steady_clock::now() >= stepDL) { okP = false; break; }
                            int pt = fp[idx].type_idx;
                            double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
                            double stX = (tr == 1) ? 0.0 : xWinStart;
                            double blim = L_next;
                            for (size_t a = 0; a < std::min<size_t>(10, cache.shapes[pt].size()); ++a) {
                                if (std::chrono::steady_clock::now() >= stepDL) { okP = false; break; }
                                const auto& sh = cache.shapes[pt][a];
                                if (sh.base.box.maxX > L_next || sh.base.box.maxY > prob.W) continue;
                                buildBandYLevels(sh.base.box.maxY, 0.0, prob.W, stX, blim, V9_GAP, fpTrial, yLevels, (om == 3 && tr == 2), 90.0);
                                if (yLevels.size() > 16) yLevels.resize(16);
                                for (double ty : yLevels) {
                                    double tx = 0;
                                    if (findExactMinXAtYFast(sh, cache, nfpCache, pt, ty, fpTrial, subG, L_next, prob.W, stX, blim, subSeen, subSt, tx)) {
                                        double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, om, false);
                                        if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min(L_next, bsc + 1.0); }
                                    }
                                }
                            }
                            if (!bsh) { okP = false; break; }
                            int pid = (int)fpTrial.size();
                            AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
                            fpTrial.push_back({fp[idx].set_id, pt, bx, by, bsh, wb});
                            subG.add(pid, wb);
                        }
                        if (okP && fpTrial.size() == (size_t)M) {
                            fp = std::move(fpTrial); grid.rebuild(fp); recomputeAll(); break;
                        }
                    }
                    if (colList.empty()) break;
                }
            }

            // Pick a colliding piece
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

            double pCx = 0.5 * (fp[pickIdx].box.minX + fp[pickIdx].box.maxX);
            double pCy = 0.5 * (fp[pickIdx].box.minY + fp[pickIdx].box.maxY);
            double repX = 0.0, repY = 0.0;
            for (const auto& cp : tmpCols) {
                double qCx = 0.5 * (fp[cp.first].box.minX + fp[cp.first].box.maxX);
                double qCy = 0.5 * (fp[cp.first].box.minY + fp[cp.first].box.maxY);
                double vx = pCx - qCx, vy = pCy - qCy, vn = std::hypot(vx, vy) + 1e-6;
                repX += (vx / vn) * cp.second; repY += (vy / vn) * cp.second;
            }
            double repN = std::hypot(repX, repY);
            if (repN > 1e-6) { repX /= repN; repY /= repN; } else { repX = -1.0; repY = 0.0; }

            double bestCost = curCost;
            double bestObj = curCost + 1e-4 * fp[pickIdx].box.maxX;
            double bx = fp[pickIdx].dx, by = fp[pickIdx].dy;
            const FastShape* bsh = fp[pickIdx].shape;

            int numA = (int)cache.shapes[t].size();
            bool trySnap = (iter % 4 == 0);
            if (trySnap) {
                // Fast Analytic NFP-Ray Zero-Collision Snap around [dx - 380, L_next]
                double xW0 = (iter % 24 == 0) ? 0.0 : std::max(0.0, fp[pickIdx].dx - 380.0);
                double bestSnapX = 1e18;
                int maxTryA = std::min(numA, (iter % 24 == 0) ? 8 : 5);
                for (int ai = 0; ai < maxTryA; ++ai) {
                    const FastShape* shPtr = (ai == 0) ? fp[pickIdx].shape : &cache.shapes[t][rng() % numA];
                    const auto& sh = *shPtr;
                    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
                    if (sw > L_next || shh > prob.W) continue;
                    buildBandYLevels(shh, 0.0, prob.W, xW0, std::min(L_next, bestSnapX), V9_GAP, fp, yLevels, false, 140.0);
                    if (yLevels.size() > 16) yLevels.resize(16);
                    for (double ty : yLevels) {
                        double tx = 0;
                        if (findExactMinXAtYFast(sh, cache, nfpCache, t, ty, fp, grid, L_next, prob.W, xW0, std::min(L_next - sw, bestSnapX), seen, stamp, tx, pickIdx)) {
                            if (tx + sw < bestSnapX) {
                                bestSnapX = tx + sw;
                                bestObj = 1e-4 * (tx + sw); bestCost = 0.0; bx = tx; by = ty; bsh = shPtr;
                            }
                        }
                    }
                    if (bestCost == 0.0 && bestSnapX <= L_next - 50.0) break;
                }
            }

            if (bestCost > 0.0) {
                static const double REP_LENS[6] = {4.0, 10.0, 22.0, 45.0, 85.0, 130.0};
                for (int s = 0; s < 36; ++s) {
                    const FastShape* shPtr = (s >= 2 && s <= 5) ? fp[pickIdx].shape : &cache.shapes[t][rng() % numA];
                    const auto& sh = *shPtr;
                    double sw = sh.base.box.maxX, shh = sh.base.box.maxY;
                    if (sw > L_next || shh > prob.W) continue;
                    double tx, ty;
                    if (s >= 2 && s < 8) {
                        double rLen = REP_LENS[s - 2];
                        tx = std::max(0.0, std::min(L_next - sw, fp[pickIdx].dx + repX * rLen + std::uniform_real_distribution<double>(-10.0, 10.0)(rng)));
                        ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + repY * rLen + std::uniform_real_distribution<double>(-10.0, 10.0)(rng)));
                    } else if (s < 20) {
                        double spX = 4.0 + (rng() % 52), spY = 4.0 + (rng() % 52);
                        tx = std::max(0.0, std::min(L_next - sw, fp[pickIdx].dx + (rng() % 2 == 0 ? 1.0 : -1.0) * spX * std::uniform_real_distribution<double>(0.0, 1.0)(rng)));
                        ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + (rng() % 2 == 0 ? 1.0 : -1.0) * spY * std::uniform_real_distribution<double>(0.0, 1.0)(rng)));
                    } else if (s < 30) {
                        double spX = 50.0 + (rng() % 260), spY = 40.0 + (rng() % 220);
                        tx = std::max(0.0, std::min(L_next - sw, fp[pickIdx].dx + (rng() % 2 == 0 ? 1.0 : -1.0) * spX * std::uniform_real_distribution<double>(0.0, 1.0)(rng)));
                        ty = std::max(0.0, std::min(prob.W - shh, fp[pickIdx].dy + (rng() % 2 == 0 ? 1.0 : -1.0) * spY * std::uniform_real_distribution<double>(0.0, 1.0)(rng)));
                    } else {
                        tx = std::uniform_real_distribution<double>(std::max(0.0, L_next - 3400.0), L_next - sw)(rng);
                        ty = std::uniform_real_distribution<double>(0.0, prob.W - shh)(rng);
                    }
                    double c = evalPieceEx(pickIdx, sh, tx, ty, -1, nullptr);
                    double obj = c + 1e-4 * (tx + sw);
                    if (obj < bestObj) { bestObj = obj; bestCost = c; bx = tx; by = ty; bsh = &sh; if (c == 0.0) break; }
                }
            }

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
            }

            bool accept = (bestCost < curCost - 1e-6);
            if (!accept && bestCost <= curCost + 2.2 * T) {
                if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-(bestCost - curCost) / std::max(0.5, T))) accept = true;
            }

            if (accept && bsh) {
                AABB oldBox = fp[pickIdx].box; grid.remove(pickIdx, oldBox);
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
                fp = bestStepFP; grid.rebuild(fp); recomputeAll(); T = std::min(20.0, T + 8.0);
            }

            if (stagnate >= 12) {
                stagnate = 0; stallRound++;
                if (stallRound % 2 == 0) T = std::min(20.0, T + 6.0);
                std::vector<bool> isCol(M, false); for (int ci : colList) isCol[ci] = true;
                std::vector<int> ordX(M); std::iota(ordX.begin(), ordX.end(), 0);
                std::sort(ordX.begin(), ordX.end(), [&](int a, int b) { return fp[a].dx < fp[b].dx; });
                for (int i : ordX) {
                    if (isCol[i]) continue;
                    if (std::chrono::steady_clock::now() >= stepDL) break;
                    const FastShape* sh = fp[i].shape;
                    double xW0 = (stallRound % 4 == 0) ? 0.0 : std::max(0.0, fp[i].dx - 160.0);
                    double nX = fp[i].dx;
                    if (!findExactMinXAtYFast(*sh, cache, nfpCache, fp[i].type_idx, fp[i].dy, fp, grid, L_next, prob.W, xW0, fp[i].dx, seen, stamp, nX, i)) {
                        nX = fp[i].dx;
                    }
                    double nY = fp[i].dy;
                    if (stallRound % 2 == 1) {
                        double loY = std::max(0.0, fp[i].dy - 35.0), hiY = fp[i].dy;
                        for (int it = 0; it < 7; ++it) {
                            double mid = 0.5 * (loY + hiY);
                            if (grid.valid(*sh, nX, mid, fp, L_next, prob.W, V9_GAP, seen, stamp, i)) hiY = mid; else loY = mid;
                        }
                        nY = hiY;
                    }
                    if (nX < fp[i].dx - 0.05 || nY < fp[i].dy - 0.05) {
                        grid.remove(i, fp[i].box);
                        fp[i].dx = nX; fp[i].dy = nY;
                        fp[i].box = {nX, nY, nX + sh->base.box.maxX, nY + sh->base.box.maxY};
                        grid.add(i, fp[i].box);
                    }
                }
                recomputeAll();
            }
        }

        if (abortFlag && abortFlag->load()) return false;
        if (colList.empty()) {
            compact4(prob, cache, fp, 2, true, deadline, L_next);
            double newMx = 0.0; for (const auto& p : fp) newMx = std::max(newMx, p.box.maxX);
            fpBest = std::move(fp); L_cur = newMx; stepFrac = 0.25; failShrink = 0;
            if (sharedMtx && sharedBestMx && sharedBestPOD) {
                std::lock_guard<std::mutex> lk(*sharedMtx);
                if (L_cur < *sharedBestMx - 0.5) { *sharedBestMx = L_cur; *sharedBestPOD = toPOD(fpBest); }
            }
            if (L_cur <= prob.L + 1e-6) {
                compact4(prob, cache, fpBest, 1, true, deadline, prob.L);
                L_cur = 0; for (const auto& p : fpBest) L_cur = std::max(L_cur, p.box.maxX);
                if (L_cur <= prob.L + 1e-6) { reassignSetIds(prob, fpBest); fpOut = std::move(fpBest); if (bestCompressedOut) *bestCompressedOut = fpOut; return true; }
            }
        } else {
            if (L_next > prob.L + 0.5) {
                failShrink++;
                stepFrac = std::max(0.03, stepFrac * 0.5);
                if (failShrink >= 6 && over > 120.0) break;
            } else {
                if (bestStepCols <= 12 && std::chrono::steady_clock::now() < deadline) {
                    fpBest = bestStepFP;
                    double mxB = 0; for (const auto& p : fpBest) mxB = std::max(mxB, p.box.maxX);
                    L_cur = std::min(L_cur, std::max(prob.L + 2.0, mxB));
                    failShrink++;
                } else break;
            }
        }
    }
    if (bestCompressedOut && !fpBest.empty()) *bestCompressedOut = fpBest;
    return false;
}
