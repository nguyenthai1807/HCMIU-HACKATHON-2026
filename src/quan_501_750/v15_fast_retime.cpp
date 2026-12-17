// IT Hackathon 2026 - V15-Fast Speed-Optimized Solver (Tiered Ortho -> MinRect -> Relay SparrowV15)
// Designed for minimum time-to-solution (instant early-stop as soon as valid n >= targetN is verified!)
// Build: g++ -O3 -std=c++17 -fopenmp -I solver -I benchmark solver/v15_fast_retime.cpp -o solver/v15_fast_retime.exe
// CLI:   v15_fast_retime.exe <in_dir> <out_dir> <ids_spec|@file> <target_n_file> [budget_sec=11] [threads=8]

#define V12_NO_MAIN
#include "v12_solver.cpp"
#include "nfp_exact.hpp"
#include "sparrow_v15.hpp"

#include <atomic>
#include <mutex>
#include <omp.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;

static std::vector<double> fastAngs(const PieceType& pt, bool orthoOnly) {
    if (pt.isCircle) return {0.0};
    std::vector<double> cands = {0.0, PI * 0.5, PI, 1.5 * PI};
    if (!orthoOnly) {
        auto smart = computeSmartAngles(pt, 8);
        for (double a : smart) {
            bool dup = false;
            for (double b : cands) {
                double d = std::abs(a - b); if (d > PI) d = 2.0 * PI - d;
                if (d < 0.03) { dup = true; break; }
            }
            if (!dup) cands.push_back(a);
        }
    }
    return cands;
}

static void buildFastCache(const Problem& prob, bool orthoOnly, FastCache& cache) {
    int T = (int)prob.types.size();
    cache.shapes.assign(T, {});
    cache.extraShapes.clear();
    for (int t = 0; t < T; ++t) {
        for (double a : fastAngs(prob.types[t], orthoOnly)) {
            auto rs = makeRotatedShape(prob.types[t], a);
            if (rs.box.maxX <= prob.L + 1e-6 && rs.box.maxY <= prob.W + 1e-6)
                cache.shapes[t].push_back(FastShape::from(std::move(rs), true));
        }
        if (cache.shapes[t].empty()) {
            auto rs = makeRotatedShape(prob.types[t], 0.0);
            cache.shapes[t].push_back(FastShape::from(std::move(rs), true));
        }
    }
}

static bool probePairFast(const FastCache& cache, const NFPCache& nfp,
                          int tA, int a0, int tB, int a1, double dy, double& outDx) {
    const auto& sA = cache.shapes[tA][a0];
    const auto& sB = cache.shapes[tB][a1];
    double offX = 0.0, offY = 1500.0;
    std::vector<FastPlaced> tmp(1);
    AABB boxA{offX, offY, offX + sA.base.box.maxX, offY + sA.base.box.maxY};
    tmp[0] = {1, tA, offX, offY, &sA, boxA};
    XBuckets g; g.rebuild(tmp);
    std::vector<int> seen(8, 0); int stamp = 0;
    double tx = 0.0, ty = offY + dy;
    if (findExactMinXAtYFast(sB, cache, nfp, tB, ty, tmp, g, 6000.0, 5000.0, 0.0, 5000.0, seen, stamp, tx)) {
        outDx = tx - offX;
        return true;
    }
    return false;
}

static std::vector<PooledChoiceV11> buildFastNfpPool(const Problem& prob, const FastCache& cache, const NFPCache& nfp, int maxPairs) {
    int T = (int)prob.types.size();
    std::vector<PooledChoiceV11> pool;
    struct PR { double fill; PooledChoiceV11 pc; };
    std::vector<PR> raw;
    for (int tA = 0; tA < T; ++tA) {
        if (prob.types[tA].area < 2000.0) continue;
        int na = (int)cache.shapes[tA].size();
        for (int tB = tA; tB < T; ++tB) {
            if (prob.types[tB].area < 2000.0) continue;
            int nb = (int)cache.shapes[tB].size();
            double bFillTall = -1.0, bFillWide = -1.0;
            MetaVariant mvTall, mvWide;
            for (int a0 = 0; a0 < na; ++a0) {
                const auto& sA = cache.shapes[tA][a0];
                double wA = sA.base.box.maxX, hA = sA.base.box.maxY;
                for (int a1 = 0; a1 < nb; ++a1) {
                    if (tA == tB && (a0 % 2 == 1) && a1 == a0) continue;
                    const auto& sB = cache.shapes[tB][a1];
                    double wB = sB.base.box.maxX, hB = sB.base.box.maxY;
                    int S = 14; // Fast 14-step sweep (~2x faster prep!)
                    for (int si = 0; si <= S; ++si) {
                        double dy = -hB + 2.0 + (hA + hB - 4.0) * si / S;
                        double dx = 0.0;
                        if (!probePairFast(cache, nfp, tA, a0, tB, a1, dy, dx)) continue;
                        double minX = std::min(0.0, dx), maxX = std::max(wA, dx + wB);
                        double minY = std::min(0.0, dy), maxY = std::max(hA, dy + hB);
                        double w = maxX - minX, h = maxY - minY;
                        if (h > prob.W + 1e-6 || w > prob.L + 1e-6) continue;
                        double fill = (prob.types[tA].area + prob.types[tB].area) / std::max(1.0, w * h);
                        if (fill < 0.72) continue;
                        auto makeMV = [&]() {
                            return buildMetaVariantFromSubs({
                                {tA, 0, &sA, -minX, -minY},
                                {tB, 0, &sB, dx - minX, dy - minY}
                            }, sA.isCleanAngle && sB.isCleanAngle);
                        };
                        if (h >= w && fill > bFillTall) { bFillTall = fill; mvTall = makeMV(); }
                        if (w > h && fill > bFillWide)  { bFillWide = fill; mvWide = makeMV(); }
                    }
                }
            }
            if (bFillTall > 0.0 || bFillWide > 0.0) {
                PooledChoiceV11 pc; pc.isPair = true; pc.tA = tA; pc.tB = tB;
                pc.area = prob.types[tA].area + prob.types[tB].area;
                pc.pairDensity = std::max(bFillTall, bFillWide);
                if (bFillTall >= bFillWide) { pc.vars.push_back(mvTall); if (bFillWide > 0.0) pc.vars.push_back(mvWide); }
                else { pc.vars.push_back(mvWide); if (bFillTall > 0.0) pc.vars.push_back(mvTall); }
                raw.push_back({pc.pairDensity, std::move(pc)});
            }
        }
    }
    std::sort(raw.begin(), raw.end(), [](const PR& a, const PR& b){ return a.fill > b.fill; });
    for (int i = 0; i < std::min(maxPairs, (int)raw.size()); ++i) pool.push_back(std::move(raw[i].pc));
    for (int t = 0; t < T; ++t) {
        PooledChoiceV11 pc; pc.isPair = false; pc.tA = t; pc.tB = -1; pc.area = prob.types[t].area;
        for (size_t a = 0; a < cache.shapes[t].size(); ++a) {
            const auto& sh = cache.shapes[t][a];
            pc.vars.push_back(buildMetaVariantFromSubs({{t, 0, &sh, 0.0, 0.0}}, sh.isCleanAngle));
        }
        pool.push_back(std::move(pc));
    }
    return pool;
}

static std::vector<SharedPlacedV15> toPodF(const std::vector<FastPlaced>& fp) {
    std::vector<SharedPlacedV15> res; res.reserve(fp.size());
    for (const auto& p : fp) res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape ? p.shape->base.angle : 0.0});
    return res;
}

static std::vector<FastPlaced> fromPodF(const Problem& prob, FastCache& cache, const std::vector<SharedPlacedV15>& pod) {
    std::vector<FastPlaced> res; res.reserve(pod.size());
    std::unordered_map<uint64_t, const FastShape*> em;
    for (const auto& sp : pod) {
        const FastShape* sh = nullptr;
        double a = sp.angle; while (a < 0) a += 2*PI; while (a >= 2*PI) a -= 2*PI;
        for (const auto& fs : cache.shapes[sp.type_idx]) {
            double d = std::abs(fs.base.angle - a); if (d > PI) d = 2*PI - d;
            if (d < 0.008) { sh = &fs; break; }
        }
        if (!sh) {
            int hk = ((int)std::round(a * 360.0 / PI)) % 720;
            uint64_t key = ((uint64_t)sp.type_idx << 16) | (uint32_t)hk;
            auto it = em.find(key);
            if (it != em.end()) sh = it->second;
            else { sh = cache.addExtra(makeRotatedShape(prob.types[sp.type_idx], a), false); em[key] = sh; }
        }
        res.push_back({sp.set_id, sp.type_idx, sp.dx, sp.dy, sh, {sp.dx, sp.dy, sp.dx + sh->base.box.maxX, sp.dy + sh->base.box.maxY}});
    }
    return res;
}

static std::vector<int> parseIdsF(const std::string& spec) {
    std::vector<int> ids;
    if (!spec.empty() && spec[0] == '@') {
        std::ifstream fin(spec.substr(1)); int x; while (fin >> x) ids.push_back(x);
        return ids;
    }
    std::stringstream ss(spec); std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto d = tok.find('-');
        if (d != std::string::npos) {
            int a = std::stoi(tok.substr(0, d)), b = std::stoi(tok.substr(d + 1));
            for (int i = a; i <= b; ++i) ids.push_back(i);
        } else if (!tok.empty()) ids.push_back(std::stoi(tok));
    }
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: v15_fast_retime.exe <in_dir> <out_dir> <ids_spec|@file> <target_n_file> [budget_sec=11] [threads=8]\n";
        return 1;
    }
    std::string inDir = argv[1], outDir = argv[2], idsSpec = argv[3], tgtFile = argv[4];
    double budgetSec = (argc >= 6) ? std::stod(argv[5]) : 11.0;
    int nThreads = (argc >= 7) ? std::max(2, std::stoi(argv[6])) : 8;

    fs::create_directories(outDir);
    auto ids = parseIdsF(idsSpec);
    std::unordered_map<int, int> targetMap;
    {
        std::ifstream fin(tgtFile); int id, tn; while (fin >> id >> tn) targetMap[id] = tn;
    }

    std::cout << "=== V15-Fast Tiered Early-Stop (" << ids.size() << " targets, budget=" << budgetSec << "s, " << nThreads << " threads) ===\n" << std::flush;
    int okCnt = 0; double sumTime = 0.0;

    for (int id : ids) {
        if (!targetMap.count(id)) continue;
        int targetN = targetMap[id];
        auto t0 = std::chrono::steady_clock::now();
        auto dl = t0 + std::chrono::milliseconds((long long)(budgetSec * 1000.0));

        std::ostringstream fn; fn << inDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
        if (!fs::exists(fn.str())) continue;
        Problem prob = loadProblem(fn.str());
        int T = (int)prob.types.size();
        int nMax = (int)(prob.L * prob.W / prob.setArea);
        size_t reqSz = (size_t)targetN * (size_t)prob.totalPiecesPerSet;

        std::vector<double> unitW(T, 1.0), totAW(T, 1.0), bigW(T, 1.0);
        double maxA = 0.0; for (int t = 0; t < T; ++t) maxA = std::max(maxA, prob.types[t].area);
        for (int t = 0; t < T; ++t) {
            totAW[t] = 0.6 + 0.4 * prob.types[t].quantity;
            bigW[t]  = 0.7 + 0.6 * (prob.types[t].area / std::max(1.0, maxA));
        }

        std::atomic<bool> solved(false);
        std::vector<SharedPlacedV15> winPOD;
        std::string winAlgo = "NONE";
        std::mutex mtx;
        double sharedMx = 1e18;
        std::vector<SharedPlacedV15> sharedPOD;

        // TIER 1: Ultra-Fast OrthoOnly (~0.15s prep + 8 parallel DynCol = ~0.5-1.2s!)
        FastCache cacheO; buildFastCache(prob, true, cacheO);
        NFPCache nfpO; nfpO.build(cacheO);
        auto poolO = buildFastNfpPool(prob, cacheO, nfpO, 30);

        #pragma omp parallel num_threads(nThreads)
        {
            int tid = omp_get_thread_num();
            FastCache lc = cacheO;
            int mds[4] = {4, 0, 2, 1};
            int md = mds[tid % 4];
            const auto& wt = (tid < 4) ? totAW : unitW;
            std::vector<FastPlaced> out; double mx = 0.0;
            auto dlOne = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(1500));
            if (!solved.load() && packCrossDynColFitV11(prob, lc, targetN, poolO, md, 8200.0, wt, dlOne, out, mx) && out.size() == reqSz) {
                compact4(prob, lc, out, 2, true, dlOne, 8200.0);
                mx = 0.0; for (const auto& p : out) mx = std::max(mx, p.box.maxX);
                auto pod = toPodF(out);
                std::lock_guard<std::mutex> lk(mtx);
                if (mx < sharedMx) { sharedMx = mx; sharedPOD = pod; }
                if (mx <= prob.L + 1e-6 && !solved.load()) {
                    reassignSetIds(prob, out);
                    auto vr = verifySolution(prob, toPlacedPieces(out));
                    if (vr.valid && vr.numSets >= targetN) {
                        solved.store(true);
                        winPOD = toPodF(out); winAlgo = "V15Fast-Ortho";
                    }
                }
            }
        }

        // TIER 2: MinRect + Exact-NFP Pairs (~0.4s prep + 8 parallel DynCol = ~1.5-2.5s!)
        FastCache cacheMR;
        NFPCache nfpMR;
        std::vector<PooledChoiceV11> poolMR;
        if (!solved.load() && std::chrono::steady_clock::now() < dl - std::chrono::milliseconds(500)) {
            buildFastCache(prob, false, cacheMR);
            nfpMR.build(cacheMR);
            poolMR = buildFastNfpPool(prob, cacheMR, nfpMR, 36);

            #pragma omp parallel num_threads(nThreads)
            {
                int tid = omp_get_thread_num();
                FastCache lc = cacheMR;
                int mds[4] = {4, 0, 2, 1};
                int md = mds[tid % 4];
                const auto& wt = (tid < 4) ? totAW : bigW;
                std::vector<FastPlaced> out; double mx = 0.0;
                auto dlOne = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(1800));
                if (!solved.load() && packCrossDynColFitV11(prob, lc, targetN, poolMR, md, 8200.0, wt, dlOne, out, mx) && out.size() == reqSz) {
                    compact4(prob, lc, out, 2, true, dlOne, 8200.0);
                    mx = 0.0; for (const auto& p : out) mx = std::max(mx, p.box.maxX);
                    auto pod = toPodF(out);
                    std::lock_guard<std::mutex> lk(mtx);
                    if (mx < sharedMx) { sharedMx = mx; sharedPOD = pod; }
                    if (mx <= prob.L + 1e-6 && !solved.load()) {
                        reassignSetIds(prob, out);
                        auto vr = verifySolution(prob, toPlacedPieces(out));
                        if (vr.valid && vr.numSets >= targetN) {
                            solved.store(true);
                            winPOD = toPodF(out); winAlgo = "V15Fast-MinRect";
                        }
                    }
                }
            }
        }

        // TIER 3: Relay SparrowV15 + OverflowRuin (remaining budget up to budgetSec, instant stop on <= 6000!)
        if (!solved.load() && !sharedPOD.empty() && std::chrono::steady_clock::now() < dl - std::chrono::milliseconds(300)) {
            #pragma omp parallel num_threads(nThreads)
            {
                int tid = omp_get_thread_num();
                std::mt19937 rng(15551 + id * 31 + tid * 997);
                FastCache lc = cacheMR;
                std::vector<SharedPlacedV15> initP;
                { std::lock_guard<std::mutex> lk(mtx); initP = sharedPOD; }
                auto mySeed = fromPodF(prob, lc, initP);

                if (tid <= 5) {
                    std::vector<FastPlaced> spOut;
                    if (sparrowStripCompressV15(prob, lc, nfpMR, targetN, mySeed, rng, dl, spOut, sharedMx, &sharedPOD, &mtx, &solved)) {
                        double smx = 0.0; for (const auto& p : spOut) smx = std::max(smx, p.box.maxX);
                        if (smx <= prob.L + 1e-6) {
                            reassignSetIds(prob, spOut);
                            auto vr = verifySolution(prob, toPlacedPieces(spOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                auto podW = toPodF(spOut);
                                std::lock_guard<std::mutex> lk(mtx);
                                if (winPOD.empty()) {
                                    solved.store(true); winPOD = std::move(podW); winAlgo = "V15Fast-Sparrow";
                                }
                            }
                        }
                    }
                } else {
                    for (int r = 0; r < 6 && !solved.load() && std::chrono::steady_clock::now() < dl; ++r) {
                        std::vector<FastPlaced> cand, extC; double extMx = 1e18;
                        if (runOverflowRuinV12(prob, lc, targetN, poolMR, r, &mySeed, rng, dl, cand, &extC, &extMx, &solved)) {
                            reassignSetIds(prob, cand);
                            auto vr = verifySolution(prob, toPlacedPieces(cand));
                            if (vr.valid && vr.numSets >= targetN) {
                                auto podW = toPodF(cand);
                                std::lock_guard<std::mutex> lk(mtx);
                                if (winPOD.empty()) {
                                    solved.store(true); winPOD = std::move(podW); winAlgo = "V15Fast-Ruin";
                                }
                            }
                        }
                    }
                }
            }
            if (winPOD.empty() && sharedMx <= prob.L + 1e-6 && sharedPOD.size() == reqSz) {
                winPOD = sharedPOD; winAlgo = "V15Fast-Sparrow";
            }
        }

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        FastCache& masterC = cacheMR.shapes.empty() ? cacheO : cacheMR;
        if (!winPOD.empty() && winPOD.size() == reqSz) {
            auto winFP = fromPodF(prob, masterC, winPOD);
            reassignSetIds(prob, winFP);
            auto winPlaced = toPlacedPieces(winFP);
            auto winVR = verifySolution(prob, winPlaced);
            if (winVR.valid && winVR.numSets >= targetN) {
                okCnt++; sumTime += el;
                std::ostringstream ofn; ofn << outDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
                writeSolutionJson(prob, winPlaced, ofn.str());
                std::cout << "[FAST] set_" << std::setw(6) << std::setfill('0') << id
                          << " | n=" << winVR.numSets << "/" << nMax
                          << " | util=" << std::fixed << std::setprecision(2) << (winVR.utilization * 100.0) << "%"
                          << " | time=" << el << "s | " << winAlgo << " | OK\n" << std::flush;
                continue;
            }
        }
        std::cout << "[FAST] set_" << std::setw(6) << std::setfill('0') << id
                  << " | target=" << targetN << "/" << nMax
                  << " | bestTryMx=" << (sharedMx < 1e17 ? sharedMx : -1.0)
                  << " | time=" << std::fixed << std::setprecision(2) << el << "s | MISS\n" << std::flush;
    }
    std::cout << "=== V15-FAST DONE: ok=" << okCnt << "/" << ids.size()
              << " | avgOkTime=" << std::fixed << std::setprecision(2) << (okCnt > 0 ? sumTime / okCnt : 0.0) << "s ===\n" << std::flush;
    return 0;
}
