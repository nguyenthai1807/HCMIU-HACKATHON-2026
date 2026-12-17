// IT Hackathon 2026 - V17 Hybrid: V30 Substrip Seed -> 16-Thread Exact-NFP SparrowV15 + Continuous Micro-Angles + Ruin
// Build: g++ -O3 -std=c++17 -fopenmp -I solver -I benchmark solver/v17_warm_sparrow.cpp -o solver/v17_warm_sparrow.exe
// CLI:   v17_warm_sparrow.exe <in_json> <seed_json> <out_json> <target_n> [budget_sec=60] [threads=16]

#define V12_NO_MAIN
#include "v12_solver.cpp"
#include "nfp_exact.hpp"
#include "sparrow_v15.hpp"

#include <atomic>
#include <mutex>
#include <omp.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

static std::vector<SharedPlacedV15> toPod17(const std::vector<FastPlaced>& fp) {
    std::vector<SharedPlacedV15> res; res.reserve(fp.size());
    for (const auto& p : fp) res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape ? p.shape->base.angle : 0.0});
    return res;
}

static std::vector<FastPlaced> fromPod17(const Problem& prob, FastCache& cache, const std::vector<SharedPlacedV15>& pod) {
    std::vector<FastPlaced> res; res.reserve(pod.size());
    std::unordered_map<uint64_t, const FastShape*> em;
    for (const auto& sp : pod) {
        const FastShape* sh = nullptr;
        double a = std::fmod(sp.angle, 2.0 * PI); if (a < 0.0) a += 2.0 * PI;
        for (const auto& cs : cache.shapes[sp.type_idx]) {
            double d = std::abs(cs.base.angle - a); if (d > PI) d = 2.0 * PI - d;
            if (d < 1e-4) { sh = &cs; break; }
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

static bool probePair17(const FastCache& cache, const NFPCache& nfp,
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

static std::vector<PooledChoiceV11> buildPool17(const Problem& prob, const FastCache& cache, const NFPCache& nfp, int maxPairs) {
    int T = (int)prob.types.size();
    std::vector<PooledChoiceV11> pool;
    struct PR { double fill; PooledChoiceV11 pc; };
    std::vector<PR> raw;
    for (int tA = 0; tA < T; ++tA) {
        if (prob.types[tA].area < 2000.0) continue;
        int na = std::min(8, (int)cache.shapes[tA].size());
        for (int tB = tA; tB < T; ++tB) {
            if (prob.types[tB].area < 2000.0) continue;
            int nb = std::min(8, (int)cache.shapes[tB].size());
            double bFillTall = -1.0, bFillWide = -1.0;
            MetaVariant mvTall, mvWide;
            for (int a0 = 0; a0 < na; ++a0) {
                const auto& sA = cache.shapes[tA][a0];
                double wA = sA.base.box.maxX, hA = sA.base.box.maxY;
                for (int a1 = 0; a1 < nb; ++a1) {
                    const auto& sB = cache.shapes[tB][a1];
                    double wB = sB.base.box.maxX, hB = sB.base.box.maxY;
                    for (int si = 0; si <= 12; ++si) {
                        double dy = -hB + 2.0 + (hA + hB - 4.0) * si / 12;
                        double dx = 0.0;
                        if (!probePair17(cache, nfp, tA, a0, tB, a1, dy, dx)) continue;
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

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: v17_warm_sparrow.exe <in_json> <seed_json> <out_json> <target_n> [budget_sec=60] [threads=16]\n";
        return 1;
    }
    std::string inJson = argv[1], seedJson = argv[2], outJson = argv[3];
    int targetN = std::stoi(argv[4]);
    double budgetSec = (argc >= 6) ? std::stod(argv[5]) : 60.0;
    int nThreads = (argc >= 7) ? std::max(2, std::stoi(argv[6])) : 16;

    auto t0 = std::chrono::steady_clock::now();
    auto dl = t0 + std::chrono::milliseconds((long long)(budgetSec * 1000.0));

    Problem prob = loadProblem(inJson);
    int T = (int)prob.types.size();
    size_t reqSz = (size_t)targetN * (size_t)prob.totalPiecesPerSet;

    // Temporary cache to load warm seed angles
    FastCache tmpCache;
    tmpCache.shapes.assign(T, {});
    for (int t = 0; t < T; ++t) tmpCache.shapes[t].push_back(FastShape::from(makeRotatedShape(prob.types[t], 0.0), true));

    std::vector<FastPlaced> tmpSeed;
    int warmN = 0;
    if (!loadWarmBestV12(prob, tmpCache, seedJson, tmpSeed, warmN) || tmpSeed.size() != reqSz) {
        std::cerr << "Failed to load seed " << seedJson << " (got " << tmpSeed.size() << " pcs, expected " << reqSz << ")\n";
        return 1;
    }
    auto initPod = toPod17(tmpSeed);
    double initMx = 0.0;
    for (const auto& p : tmpSeed) initMx = std::max(initMx, p.box.maxX);
    std::cout << "[V17] Loaded V30 seed: n=" << targetN << " (" << tmpSeed.size() << " pcs), initMaxX=" << std::fixed << std::setprecision(2) << initMx << "mm\n" << std::flush;

    // Build rich micro-angle cache around seed angles + ortho + smart angles!
    FastCache masterC;
    masterC.shapes.assign(T, {});
    for (int t = 0; t < T; ++t) {
        std::vector<double> angs;
        auto addU = [&](double a) {
            if (prob.types[t].isCircle) a = 0.0;
            a = std::fmod(a, 2.0 * PI); if (a < 0.0) a += 2.0 * PI;
            for (double b : angs) {
                double d = std::abs(a - b); if (d > PI) d = 2.0 * PI - d;
                if (d < 0.018) return; // ~1 deg
            }
            angs.push_back(a);
        };
        addU(0.0); addU(PI * 0.5); addU(PI); addU(1.5 * PI);
        for (const auto& sp : initPod) if (sp.type_idx == t) addU(sp.angle);
        for (double a : computeSmartAngles(prob.types[t], 6)) addU(a);
        // Micro-rotations (+-2deg, +-4.5deg) around seed & MBR angles for continuous unfreezing!
        std::vector<double> bases = angs;
        for (double ba : bases) {
            if ((int)angs.size() >= 16) break;
            for (double deg : {-2.0, 2.0, -4.5, 4.5}) addU(ba + deg * PI / 180.0);
        }
        if ((int)angs.size() > 16) angs.resize(16);
        for (double a : angs) {
            auto rs = makeRotatedShape(prob.types[t], a);
            if (rs.box.maxX <= prob.L + 1e-6 && rs.box.maxY <= prob.W + 1e-6)
                masterC.shapes[t].push_back(FastShape::from(std::move(rs), true));
        }
        if (masterC.shapes[t].empty())
            masterC.shapes[t].push_back(FastShape::from(makeRotatedShape(prob.types[t], 0.0), true));
    }

    NFPCache nfp; nfp.build(masterC);
    auto pool = buildPool17(prob, masterC, nfp, 32);

    auto seedFP = fromPod17(prob, masterC, initPod);
    compact4(prob, masterC, seedFP, 3, true, dl, initMx + 50.0);
    double compMx = 0.0;
    for (const auto& p : seedFP) compMx = std::max(compMx, p.box.maxX);
    std::cout << "[V17] After compact4: maxX=" << std::fixed << std::setprecision(2) << compMx << "mm (prep="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s)\n" << std::flush;

    std::atomic<bool> solved(false);
    std::mutex mtx;
    std::vector<SharedPlacedV15> sharedPOD = toPod17(seedFP);
    double sharedMx = compMx;
    std::vector<SharedPlacedV15> winPOD;
    std::string winAlgo = "NONE";

    if (compMx <= prob.L + 1e-6) {
        reassignSetIds(prob, seedFP);
        auto vr = verifySolution(prob, toPlacedPieces(seedFP));
        if (vr.valid && vr.numSets >= targetN) {
            solved.store(true); winPOD = sharedPOD; winAlgo = "V30+Compact4";
        }
    }

    if (!solved.load()) {
        #pragma omp parallel num_threads(nThreads)
        {
            int tid = omp_get_thread_num();
            std::mt19937 rng(17771 + tid * 1009);
            FastCache lc = masterC;

            while (!solved.load() && std::chrono::steady_clock::now() < dl) {
                std::vector<SharedPlacedV15> curP;
                double curM = 1e18;
                { std::lock_guard<std::mutex> lk(mtx); curP = sharedPOD; curM = sharedMx; }
                auto mySeed = fromPod17(prob, lc, curP);

                if (tid < nThreads - 3) {
                    std::vector<FastPlaced> spOut;
                    if (sparrowStripCompressV15(prob, lc, nfp, targetN, mySeed, rng, dl, spOut, sharedMx, &sharedPOD, &mtx, &solved)) {
                        double smx = 0.0; for (const auto& p : spOut) smx = std::max(smx, p.box.maxX);
                        if (smx <= prob.L + 1e-6) {
                            reassignSetIds(prob, spOut);
                            auto vr = verifySolution(prob, toPlacedPieces(spOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                auto podW = toPod17(spOut);
                                std::lock_guard<std::mutex> lk(mtx);
                                if (winPOD.empty()) { solved.store(true); winPOD = std::move(podW); winAlgo = "V30+SparrowV15"; }
                            }
                        }
                    }
                } else {
                    for (int r = 0; r < 6 && !solved.load() && std::chrono::steady_clock::now() < dl; ++r) {
                        std::vector<FastPlaced> cand, extC; double extMx = 1e18;
                        if (runOverflowRuinV12(prob, lc, targetN, pool, r, &mySeed, rng, dl, cand, &extC, &extMx, &solved)) {
                            reassignSetIds(prob, cand);
                            auto vr = verifySolution(prob, toPlacedPieces(cand));
                            if (vr.valid && vr.numSets >= targetN) {
                                auto podW = toPod17(cand);
                                std::lock_guard<std::mutex> lk(mtx);
                                if (winPOD.empty()) { solved.store(true); winPOD = std::move(podW); winAlgo = "V30+OverflowRuin"; }
                            }
                        } else if (!extC.empty() && extC.size() == reqSz && extMx < curM - 0.5) {
                            auto podE = toPod17(extC);
                            std::lock_guard<std::mutex> lk(mtx);
                            if (extMx < sharedMx) {
                                sharedMx = extMx; sharedPOD = std::move(podE);
                                std::cout << "  [V17-RUIN T" << tid << "] new sharedMx=" << std::fixed << std::setprecision(2) << sharedMx << "mm\n" << std::flush;
                            }
                        }
                    }
                }
            }
        }
        if (winPOD.empty() && sharedMx <= prob.L + 1e-6 && sharedPOD.size() == reqSz) {
            winPOD = sharedPOD; winAlgo = "V30+SparrowV15";
        }
    }

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!winPOD.empty() && winPOD.size() == reqSz) {
        auto winFP = fromPod17(prob, masterC, winPOD);
        reassignSetIds(prob, winFP);
        auto winPl = toPlacedPieces(winFP);
        auto winVR = verifySolution(prob, winPl);
        if (winVR.valid && winVR.numSets >= targetN) {
            writeSolutionJson(prob, winPl, outJson);
            std::cout << "[SOLVED!] n=" << winVR.numSets << " util=" << std::fixed << std::setprecision(2)
                      << (winVR.utilization * 100.0) << "% time=" << el << "s via " << winAlgo << "\n" << std::flush;
            return 0;
        }
    }
    std::cout << "[MISS] final bestSharedMx=" << std::fixed << std::setprecision(2) << sharedMx << "mm time=" << el << "s\n" << std::flush;
    return 1;
}
