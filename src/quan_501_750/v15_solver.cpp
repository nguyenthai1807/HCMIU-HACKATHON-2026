// IT Hackathon 2026 - V15 Exact-NFP Pair Catalog + Multi-Weight DynCol + Relay SparrowV15 + Evo Portfolio
// Build (Windows MinGW, NO -march=native):
//   g++ -O3 -std=c++17 -fopenmp -I solver -I benchmark solver/v15_solver.cpp -o solver/v15_solver.exe
// CLI:
//   v15_solver.exe <in_dir> <out_dir> <warm_dir|none> <ids_spec|@file> [budget_sec=45] [min_n_file=none] [threads=8] [green_extra_sec=5]

#define V12_NO_MAIN
#include "v12_solver.cpp"
#include "nfp_exact.hpp"
#include "sparrow_v13.hpp"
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

static std::vector<double> computeAnglesV15(const PieceType& pt, bool orthoOnly) {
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

static void buildCleanCacheV15(const Problem& prob, bool orthoOnly, FastCache& cache) {
    int T = (int)prob.types.size();
    cache.shapes.assign(T, {});
    cache.extraShapes.clear();
    for (int t = 0; t < T; ++t) {
        for (double a : computeAnglesV15(prob.types[t], orthoOnly)) {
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

static bool probePairNFP_V15(const FastCache& cache, const NFPCache& nfp,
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

static std::vector<PooledChoiceV11> buildNfpPoolV15(const Problem& prob, const FastCache& cache, const NFPCache& nfp,
                                                    bool includeConcaveSpoons, int maxPairs) {
    int T = (int)prob.types.size();
    std::vector<PooledChoiceV11> pool;
    struct PR { double key; PooledChoiceV11 pc; };
    std::vector<PR> raw;
    for (int tA = 0; tA < T; ++tA) {
        if (prob.types[tA].area < 2000.0) continue;
        int na = (int)cache.shapes[tA].size();
        for (int tB = tA; tB < T; ++tB) {
            if (prob.types[tB].area < 2000.0) continue;
            int nb = (int)cache.shapes[tB].size();
            double maxSingle = 0.0;
            for (int a = 0; a < na; ++a)
                maxSingle = std::max(maxSingle, prob.types[tA].area / std::max(1.0, cache.shapes[tA][a].base.box.maxX * cache.shapes[tA][a].base.box.maxY));
            for (int b = 0; b < nb; ++b)
                maxSingle = std::max(maxSingle, prob.types[tB].area / std::max(1.0, cache.shapes[tB][b].base.box.maxX * cache.shapes[tB][b].base.box.maxY));

            double bFillTall = -1.0, bFillWide = -1.0;
            MetaVariant mvTall, mvWide;
            for (int a0 = 0; a0 < na; ++a0) {
                const auto& sA = cache.shapes[tA][a0];
                double wA = sA.base.box.maxX, hA = sA.base.box.maxY;
                for (int a1 = 0; a1 < nb; ++a1) {
                    if (tA == tB && (a0 % 2 == 1) && a1 == a0) continue;
                    const auto& sB = cache.shapes[tB][a1];
                    double wB = sB.base.box.maxX, hB = sB.base.box.maxY;
                    int S = 20;
                    for (int si = 0; si <= S; ++si) {
                        double dy = -hB + 2.0 + (hA + hB - 4.0) * si / S;
                        double dx = 0.0;
                        if (!probePairNFP_V15(cache, nfp, tA, a0, tB, a1, dy, dx)) continue;
                        double minX = std::min(0.0, dx), maxX = std::max(wA, dx + wB);
                        double minY = std::min(0.0, dy), maxY = std::max(hA, dy + hB);
                        double w = maxX - minX, h = maxY - minY;
                        if (h > prob.W + 1e-6 || w > prob.L + 1e-6) continue;
                        double fill = (prob.types[tA].area + prob.types[tB].area) / std::max(1.0, w * h);
                        double gain = fill - maxSingle;
                        bool keep = (fill >= 0.72) || (includeConcaveSpoons && maxSingle < 0.48 && gain >= 0.11);
                        if (!keep) continue;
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
                PooledChoiceV11 pc;
                pc.isPair = true; pc.tA = tA; pc.tB = tB;
                pc.area = prob.types[tA].area + prob.types[tB].area;
                pc.pairDensity = std::max(bFillTall, bFillWide);
                if (bFillTall >= bFillWide) {
                    pc.vars.push_back(mvTall);
                    if (bFillWide > 0.0) pc.vars.push_back(mvWide);
                } else {
                    pc.vars.push_back(mvWide);
                    if (bFillTall > 0.0) pc.vars.push_back(mvTall);
                }
                double key = pc.pairDensity + (includeConcaveSpoons && maxSingle < 0.48 ? 0.30 : 0.0);
                raw.push_back({key, std::move(pc)});
            }
        }
    }
    std::sort(raw.begin(), raw.end(), [](const PR& a, const PR& b){ return a.key > b.key; });
    for (int i = 0; i < std::min(maxPairs, (int)raw.size()); ++i) pool.push_back(std::move(raw[i].pc));
    for (int t = 0; t < T; ++t) {
        PooledChoiceV11 pc;
        pc.isPair = false; pc.tA = t; pc.tB = -1; pc.area = prob.types[t].area;
        for (size_t a = 0; a < cache.shapes[t].size(); ++a) {
            const auto& sh = cache.shapes[t][a];
            pc.vars.push_back(buildMetaVariantFromSubs({{t, 0, &sh, 0.0, 0.0}}, sh.isCleanAngle));
        }
        pool.push_back(std::move(pc));
    }
    return pool;
}

static std::vector<SharedPlacedV15> fpToPOD15(const std::vector<FastPlaced>& fp) {
    std::vector<SharedPlacedV15> res; res.reserve(fp.size());
    for (const auto& p : fp) res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.shape ? p.shape->base.angle : 0.0});
    return res;
}

static std::vector<SharedPlacedV13> pod15To13(const std::vector<SharedPlacedV15>& p15) {
    std::vector<SharedPlacedV13> res; res.reserve(p15.size());
    for (const auto& p : p15) res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.angle});
    return res;
}

static std::vector<SharedPlacedV15> pod13To15(const std::vector<SharedPlacedV13>& p13) {
    std::vector<SharedPlacedV15> res; res.reserve(p13.size());
    for (const auto& p : p13) res.push_back({p.set_id, p.type_idx, p.dx, p.dy, p.angle});
    return res;
}

static std::vector<FastPlaced> podToFP15(const Problem& prob, FastCache& cache, const std::vector<SharedPlacedV15>& pod) {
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

static bool exactNfpTopoffV15(const Problem& prob, const FastCache& cache, const NFPCache& nfpCache,
                              std::vector<FastPlaced>& placed, std::vector<int>& rem,
                              int& totalRem, double useL, double startXHint,
                              std::chrono::steady_clock::time_point dl) {
    if (totalRem <= 0) return true;
    XBuckets grid; grid.rebuild(placed);
    std::vector<int> seen(placed.size() + totalRem + 64, 0); int stamp = 0;
    std::vector<int> ord;
    for (int t = 0; t < (int)prob.types.size(); ++t)
        for (int q = 0; q < rem[t]; ++q) ord.push_back(t);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });

    std::vector<double> yLevels;
    for (int pt : ord) {
        if (std::chrono::steady_clock::now() >= dl) return false;
        double bsc = 1e18, bx = 0, by = 0; const FastShape* bsh = nullptr;
        double blim = useL;
        for (size_t a = 0; a < cache.shapes[pt].size(); ++a) {
            if (std::chrono::steady_clock::now() >= dl) return false;
            const auto& sh = cache.shapes[pt][a];
            if (sh.base.box.maxX > useL + 1e-6 || sh.base.box.maxY > prob.W + 1e-6) continue;
            buildBandYLevels(sh.base.box.maxY, 0.0, prob.W, startXHint, std::min(useL, blim + 4.0), V9_GAP, placed, yLevels, false, 85.0);
            if (yLevels.size() > 20) yLevels.resize(20);
            for (double ty : yLevels) {
                double tx = 0;
                if (findExactMinXAtYFast(sh, cache, nfpCache, pt, ty, placed, grid, useL, prob.W, startXHint, blim - sh.base.box.maxX + 2.0, seen, stamp, tx)) {
                    double sc = evalBitObj(tx, ty, sh.base.box.maxX, sh.base.box.maxY, prob.W, 3, false);
                    if (sc < bsc) { bsc = sc; bx = tx; by = ty; bsh = &sh; blim = std::min(useL, bsc + 1.0); }
                }
            }
        }
        if (!bsh) return false;
        int pid = (int)placed.size();
        AABB wb{bx, by, bx + bsh->base.box.maxX, by + bsh->base.box.maxY};
        placed.push_back({1, pt, bx, by, bsh, wb});
        grid.add(pid, wb);
        rem[pt]--; totalRem--;
    }
    return (totalRem == 0);
}

static std::vector<int> parseIdsSpecV15(const std::string& spec) {
    std::vector<int> ids;
    if (!spec.empty() && spec[0] == '@') {
        std::ifstream fin(spec.substr(1));
        int x; while (fin >> x) ids.push_back(x);
        return ids;
    }
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto dash = tok.find('-');
        if (dash != std::string::npos) {
            int a = std::stoi(tok.substr(0, dash)), b = std::stoi(tok.substr(dash + 1));
            for (int i = a; i <= b; ++i) ids.push_back(i);
        } else if (!tok.empty()) ids.push_back(std::stoi(tok));
    }
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: v15_solver.exe <in_dir> <out_dir> <warm_dir|none> <ids_spec|@file> [budget_sec=45] [min_n_file=none] [threads=8] [green_extra_sec=5]\n";
        return 1;
    }
    std::string inDir = argv[1], outDir = argv[2], warmDir = argv[3], idsSpec = argv[4];
    double budgetSec = (argc >= 6) ? std::stod(argv[5]) : 45.0;
    std::string minNFile = (argc >= 7) ? argv[6] : "none";
    int nThreads = (argc >= 8) ? std::max(2, std::stoi(argv[7])) : 8;
    double greenExtraSec = (argc >= 9) ? std::stod(argv[8]) : 5.0;

    fs::create_directories(outDir);
    auto ids = parseIdsSpecV15(idsSpec);

    std::unordered_map<int, int> knownMinN;
    if (minNFile != "none" && minNFile != "-" && fs::exists(minNFile)) {
        std::ifstream fin(minNFile);
        int id, mn; while (fin >> id >> mn) knownMinN[id] = mn;
    }

    std::cout << "=== V15 Exact-NFP Pairs + MultiWeight DynCol + Relay SparrowV15 + Evo ("
              << ids.size() << " targets, budget=" << budgetSec << "s/file, " << nThreads
              << " threads, greenExtra=" << greenExtraSec << "s) ===\n" << std::flush;

    int improvedCnt = 0, newlyGreenCnt = 0;

    for (int id : ids) {
        auto fileStart = std::chrono::steady_clock::now();
        auto fileDL = fileStart + std::chrono::milliseconds((long long)(budgetSec * 1000.0));

        std::ostringstream fn;
        fn << inDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
        if (!fs::exists(fn.str())) continue;

        Problem prob = loadProblem(fn.str());
        int T = (int)prob.types.size();
        int nMax = (int)(prob.L * prob.W / prob.setArea);

        FastCache cacheO, cacheMR;
        buildCleanCacheV15(prob, true, cacheO);
        buildCleanCacheV15(prob, false, cacheMR);
        NFPCache nfpO, nfpMR;
        nfpO.build(cacheO);
        nfpMR.build(cacheMR);

        // Load warm solution if available
        std::vector<FastPlaced> realWarmFP;
        int warmN = 0; double warmWA = 1e18;
        if (warmDir != "none" && warmDir != "-") {
            std::ostringstream wfn;
            wfn << warmDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
            if (loadWarmBestV12(prob, cacheMR, wfn.str(), realWarmFP, warmN) && warmN > 0) {
                auto wvr = verifySolution(prob, toPlacedPieces(realWarmFP));
                if (wvr.valid) warmWA = wvr.wasteArea;
                else { realWarmFP.clear(); warmN = 0; }
            }
        }
        int floorN = knownMinN.count(id) ? knownMinN[id] : 0;
        if (warmN < floorN) { realWarmFP.clear(); warmN = floorN; warmWA = 1e18; }
        int initWarmN = warmN, curBestN = warmN;
        double initUtil = (double)initWarmN * prob.setArea / (prob.L * prob.W) * 100.0;
        bool hasNewBest = false;
        std::vector<PlacedPiece> curBestPlaced;
        VerifyResult curBestVR; curBestVR.valid = false; curBestVR.numSets = warmN; curBestVR.wasteArea = warmWA;
        std::string curWinAlgo = "KEEP";

        // Build exact NFP pair pools!
        auto poolO = buildNfpPoolV15(prob, cacheO, nfpO, false, 36);
        auto poolMR = buildNfpPoolV15(prob, cacheMR, nfpMR, false, 36);
        auto poolMRCon = buildNfpPoolV15(prob, cacheMR, nfpMR, true, 48);

        std::vector<int> ordArea(T);
        std::iota(ordArea.begin(), ordArea.end(), 0);
        std::sort(ordArea.begin(), ordArea.end(), [&](int a, int b) { return prob.types[a].area > prob.types[b].area; });

        std::vector<MetaItem> sMetas;
        for (int t : ordArea) {
            auto sm = makeSingleMeta(prob, cacheMR, t, 8);
            for (int q = 0; q < prob.types[t].quantity; ++q) sMetas.push_back(sm);
        }

        // Diverse weight vectors for Phase A & Evo
        std::vector<double> unitW(T, 1.0), totAW(T, 1.0), bigW(T, 1.0), concW(T, 1.0);
        double maxA = 0.0; for (int t = 0; t < T; ++t) maxA = std::max(maxA, prob.types[t].area);
        for (int t = 0; t < T; ++t) {
            totAW[t] = 0.6 + 0.4 * prob.types[t].quantity;
            bigW[t]  = 0.7 + 0.6 * (prob.types[t].area / std::max(1.0, maxA));
            double fill0 = prob.types[t].area / std::max(1.0, cacheMR.shapes[t][0].base.box.maxX * cacheMR.shapes[t][0].base.box.maxY);
            concW[t] = (fill0 < 0.50) ? 2.4 : 1.0;
        }
        std::vector<std::vector<double>> baseWeightSets = {unitW, totAW, bigW, concW};

        double lastBestTryMx = 1e18;

        while (curBestN < nMax && std::chrono::steady_clock::now() < fileDL - std::chrono::milliseconds(400)) {
            double curUtil = (double)curBestN * prob.setArea / (prob.L * prob.W);
            if (curBestN > initWarmN && curUtil > 0.8002 && greenExtraSec >= 0.0) {
                auto capDL = std::chrono::steady_clock::now() + std::chrono::milliseconds((long long)(greenExtraSec * 1000.0));
                if (capDL < fileDL) fileDL = capDL;
            }
            int targetN = curBestN + 1;
            double targetUtil = (double)targetN * prob.setArea / (prob.L * prob.W);
            if (curBestN > 0 && targetUtil > 0.905) break;

            auto stageStart = std::chrono::steady_clock::now();
            auto dl = fileDL;
            auto dlPhaseA = std::min(dl, stageStart + std::chrono::milliseconds(5500));
            size_t reqSz = (size_t)targetN * (size_t)prob.totalPiecesPerSet;

            std::atomic<bool> solved(false);
            std::vector<FastPlaced> winSol;
            std::string winAlgo = "NONE";
            std::mutex mtx;
            double sharedMx = 1e18;
            std::vector<SharedPlacedV15> sharedPOD, secondPOD, thirdPOD;
            double secondMx = 1e18, thirdMx = 1e18;
            std::vector<double> bestSeedWt = totAW;

            // Phase A: 32 parallel Exact-NFP-Pair Multi-Weight DynCol configs (~2.5-4.0s!)
            #pragma omp parallel num_threads(nThreads)
            {
                FastCache lcO = cacheO, lcMR = cacheMR;
                #pragma omp for schedule(dynamic)
                for (int cfg = 0; cfg < 32; ++cfg) {
                    if (solved.load() || std::chrono::steady_clock::now() >= dlPhaseA) continue;
                    bool isO = (cfg < 8);
                    int c = isO ? cfg : (cfg - 8);
                    int wi = c % 4;
                    int mds[4] = {4, 0, 2, 1};
                    int md = mds[(c / 4) % 4];
                    bool useCon = (!isO && c >= 16);
                    const auto& wt = baseWeightSets[wi];
                    FastCache& lc = isO ? lcO : lcMR;
                    const auto& pl = isO ? poolO : (useCon ? poolMRCon : poolMR);

                    std::vector<FastPlaced> out; double mx = 0.0;
                    auto dlOne = std::min(dlPhaseA, std::chrono::steady_clock::now() + std::chrono::milliseconds(1600));
                    if (packCrossDynColFitV11(prob, lc, targetN, pl, md, 8200.0, wt, dlOne, out, mx) && out.size() == reqSz) {
                        compact4(prob, lc, out, 2, true, dlOne, 8200.0);
                        mx = 0.0; for (const auto& p : out) mx = std::max(mx, p.box.maxX);
                        auto pod = fpToPOD15(out);
                        std::lock_guard<std::mutex> lk(mtx);
                        if (mx < sharedMx) {
                            thirdMx = secondMx; thirdPOD = secondPOD;
                            secondMx = sharedMx; secondPOD = sharedPOD;
                            sharedMx = mx; sharedPOD = pod; bestSeedWt = wt;
                        } else if (mx < secondMx && std::abs(mx - sharedMx) > 0.5) {
                            thirdMx = secondMx; thirdPOD = secondPOD;
                            secondMx = mx; secondPOD = pod;
                        } else if (mx < thirdMx && std::abs(mx - secondMx) > 0.5) {
                            thirdMx = mx; thirdPOD = pod;
                        }
                        if (mx <= prob.L + 1e-6 && !solved.load()) {
                            auto sCopy = podToFP15(prob, cacheMR, pod);
                            reassignSetIds(prob, sCopy);
                            auto vr = verifySolution(prob, toPlacedPieces(sCopy));
                            if (vr.valid && vr.numSets >= targetN) {
                                solved.store(true);
                                winSol = std::move(sCopy);
                                winAlgo = isO ? "V15-NfpDynOrtho" : (useCon ? "V15-NfpDynCon" : "V15-NfpDynMR");
                            }
                        }
                    }
                }
            }

            // Warm + 1 Set Exact-NFP Inject seed if not yet solved
            if (!solved.load() && !realWarmFP.empty() && realWarmFP.size() == (size_t)curBestN * (size_t)prob.totalPiecesPerSet) {
                auto wSeed = realWarmFP;
                compact4(prob, cacheMR, wSeed, 1, true, dlPhaseA, prob.L);
                double wBaseMx = 0; for (const auto& p : wSeed) wBaseMx = std::max(wBaseMx, p.box.maxX);
                std::vector<int> addRem(T, 0); int addTot = 0;
                for (int t = 0; t < T; ++t) { addRem[t] = prob.types[t].quantity; addTot += addRem[t]; }
                if (exactNfpTopoffV15(prob, cacheMR, nfpMR, wSeed, addRem, addTot, 8200.0, std::max(0.0, wBaseMx - 1500.0), dlPhaseA) && wSeed.size() == reqSz) {
                    reassignSetIds(prob, wSeed);
                    compact4(prob, cacheMR, wSeed, 2, true, dlPhaseA, 8200.0);
                    double wmx = 0; for (const auto& p : wSeed) wmx = std::max(wmx, p.box.maxX);
                    auto wpod = fpToPOD15(wSeed);
                    if (wmx < sharedMx) { secondMx = sharedMx; secondPOD = sharedPOD; sharedMx = wmx; sharedPOD = wpod; }
                    else if (wmx < secondMx) { secondMx = wmx; secondPOD = wpod; }
                    if (wmx <= prob.L + 1e-6) {
                        auto vr = verifySolution(prob, toPlacedPieces(wSeed));
                        if (vr.valid && vr.numSets >= targetN) {
                            solved.store(true); winSol = std::move(wSeed); winAlgo = "V15-WarmInjectNFP";
                        }
                    }
                }
            }

            // Fallback seed if Phase A returned empty (prevents skipping Phase B on tight/concave sets like 521, 648, 516, 657, 544, 636, 601!)
            if (!solved.load() && sharedPOD.empty()) {
                std::vector<int> noBias(T, -1);
                double fmx = 1e18;
                auto dlFb = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(2500));
                auto fb = packBitSeq1mm(prob, cacheMR, ordArea, 3, 2, false, false, noBias, dlFb, fmx, targetN, 8200.0);
                if (fb.size() == reqSz) {
                    compact4(prob, cacheMR, fb, 2, true, dlFb, 8200.0);
                    fmx = 0.0; for (const auto& p : fb) fmx = std::max(fmx, p.box.maxX);
                    sharedMx = fmx;
                    sharedPOD = fpToPOD15(fb);
                    if (fmx <= prob.L + 1e-6) {
                        reassignSetIds(prob, fb);
                        auto vr = verifySolution(prob, toPlacedPieces(fb));
                        if (vr.valid && vr.numSets >= targetN) { solved.store(true); winSol = std::move(fb); winAlgo = "V15-FallbackBitSeq"; }
                    }
                }
            }

            // Phase B: Collaborative 8-thread Compression & Evolution!
            // T0..T4: Relay-Synced SparrowV15 (50k-120k iters/s!)
            // T5:     SparrowV13 (continuous micro-angle push!)
            // T6:     Continuous NfpDyn Weight Evolution (mutates weights -> feeds shorter seeds to sharedPOD!)
            // T7:     OverflowRuinV12 / CascadeWarmV12
            double remMs = std::chrono::duration<double, std::milli>(dl - std::chrono::steady_clock::now()).count();
            if (!solved.load() && remMs > 300.0 && !sharedPOD.empty()) {
                #pragma omp parallel num_threads(nThreads)
                {
                    int tid = omp_get_thread_num();
                    std::mt19937 rng(15007 + id * 43 + tid * 1337 + targetN * 29);
                    FastCache localC = cacheMR;

                    if (tid <= 4) {
                        // Select diverse starting seed among top-3!
                        std::vector<SharedPlacedV15> initPod;
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            if (tid == 1 && !secondPOD.empty()) initPod = secondPOD;
                            else if (tid == 2 && !thirdPOD.empty()) initPod = thirdPOD;
                            else initPod = sharedPOD;
                        }
                        auto mySeed = podToFP15(prob, localC, initPod);
                        std::vector<FastPlaced> spOut;
                        if (sparrowStripCompressV15(prob, localC, nfpMR, targetN, mySeed, rng, dl, spOut, sharedMx, &sharedPOD, &mtx, &solved)) {
                            double smx = 0.0; for (const auto& p : spOut) smx = std::max(smx, p.box.maxX);
                            if (smx <= prob.L + 1e-6) {
                                reassignSetIds(prob, spOut);
                                auto vr = verifySolution(prob, toPlacedPieces(spOut));
                                if (vr.valid && vr.numSets >= targetN) {
                                    auto podW = fpToPOD15(spOut);
                                    std::lock_guard<std::mutex> lk(mtx);
                                    if (winSol.empty()) {
                                        solved.store(true);
                                        winSol = podToFP15(prob, cacheMR, podW);
                                        winAlgo = "V15-SparrowV15(T" + std::to_string(tid) + ")";
                                    }
                                }
                            }
                        }
                    } else if (tid == 5) {
                        std::vector<SharedPlacedV15> initPod;
                        double sMxCopy = 1e18;
                        { std::lock_guard<std::mutex> lk(mtx); initPod = sharedPOD; sMxCopy = sharedMx; }
                        auto mySeed = podToFP15(prob, localC, initPod);
                        std::vector<SharedPlacedV13> pod13 = pod15To13(initPod);
                        double mx13 = sMxCopy;
                        std::mutex mtx13;
                        std::vector<FastPlaced> spOut, bestComp;
                        if (sparrowStripCompressV13(prob, localC, nfpMR, targetN, sMetas, ordArea, mySeed, mySeed, mySeed, false,
                                                    rng, dl, spOut, &mx13, &pod13, &mtx13, &solved, &bestComp, true)) {
                            reassignSetIds(prob, spOut);
                            auto vr = verifySolution(prob, toPlacedPieces(spOut));
                            if (vr.valid && vr.numSets >= targetN) {
                                auto podW = fpToPOD15(spOut);
                                std::lock_guard<std::mutex> lk(mtx);
                                if (!solved.load()) {
                                    solved.store(true);
                                    winSol = podToFP15(prob, cacheMR, podW);
                                    winAlgo = "V15-SparrowV13(T5)";
                                }
                            }
                        } else if (mx13 < sharedMx - 0.5 && pod13.size() == reqSz) {
                            std::lock_guard<std::mutex> lk(mtx);
                            if (mx13 < sharedMx - 0.5) { sharedMx = mx13; sharedPOD = pod13To15(pod13); }
                        }
                    } else if (tid == 6) {
                        // Continuous NfpDyn Weight Evolution!
                        std::vector<double> curW = bestSeedWt;
                        double bestEvoMx = sharedMx;
                        int mds[4] = {4, 0, 2, 1};
                        int it = 0;
                        FastCache lcO = cacheO;
                        while (!solved.load() && std::chrono::steady_clock::now() < dl) {
                            it++;
                            auto w = (it % 7 == 0) ? baseWeightSets[it % 4] : curW;
                            int nMut = 2 + (rng() % std::max(1, std::min(6, T)));
                            for (int m = 0; m < nMut; ++m) {
                                int t = rng() % T;
                                w[t] = std::max(0.45, std::min(2.6, w[t] * std::uniform_real_distribution<double>(0.72, 1.38)(rng)));
                            }
                            bool isO = (it % 4 == 0);
                            int md = mds[it % 4];
                            const auto& pl = isO ? poolO : ((it % 3 == 0) ? poolMRCon : poolMR);
                            FastCache& useC = isO ? lcO : localC;
                            std::vector<FastPlaced> cand; double cmx = 0.0;
                            auto dlOne = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(1400));
                            if (packCrossDynColFitV11(prob, useC, targetN, pl, md, 8200.0, w, dlOne, cand, cmx) && cand.size() == reqSz) {
                                compact4(prob, useC, cand, 2, true, dlOne, 8200.0);
                                cmx = 0.0; for (const auto& p : cand) cmx = std::max(cmx, p.box.maxX);
                                if (cmx < bestEvoMx) { bestEvoMx = cmx; curW = w; }
                                auto podC = fpToPOD15(cand);
                                {
                                    std::lock_guard<std::mutex> lk(mtx);
                                    if (cmx < sharedMx - 0.5) { sharedMx = cmx; sharedPOD = podC; }
                                }
                                if (cmx <= prob.L + 1e-6 && !solved.load()) {
                                    auto sCopy = podToFP15(prob, useC, podC);
                                    reassignSetIds(prob, sCopy);
                                    auto vr = verifySolution(prob, toPlacedPieces(sCopy));
                                    if (vr.valid && vr.numSets >= targetN) {
                                        std::lock_guard<std::mutex> lk(mtx);
                                        if (!solved.load()) {
                                            solved.store(true);
                                            winSol = podToFP15(prob, cacheMR, podC);
                                            winAlgo = "V15-NfpDynEvo(T6)";
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // T7: OverflowRuinV12 / CascadeWarmV12
                        std::vector<SharedPlacedV15> initPod;
                        { std::lock_guard<std::mutex> lk(mtx); initPod = sharedPOD; }
                        auto mySeed = podToFP15(prob, localC, initPod);
                        for (int r = 0; r < 14 && !solved.load() && std::chrono::steady_clock::now() < dl; ++r) {
                            std::vector<FastPlaced> cand, extCand; double extMx = 1e18;
                            if (runOverflowRuinV12(prob, localC, targetN, (r % 2 == 0) ? poolMR : poolMRCon, r, &mySeed, rng, dl, cand, &extCand, &extMx, &solved)) {
                                reassignSetIds(prob, cand);
                                auto vr = verifySolution(prob, toPlacedPieces(cand));
                                if (vr.valid && vr.numSets >= targetN) {
                                    auto podW = fpToPOD15(cand);
                                    std::lock_guard<std::mutex> lk(mtx);
                                    if (!solved.load()) {
                                        solved.store(true);
                                        winSol = podToFP15(prob, cacheMR, podW);
                                        winAlgo = "V15-OverflowRuin(T7)";
                                    }
                                }
                            } else if (extCand.size() == reqSz && extMx < sharedMx - 0.5) {
                                auto podE = fpToPOD15(extCand);
                                std::lock_guard<std::mutex> lk(mtx);
                                if (extMx < sharedMx - 0.5) { sharedMx = extMx; sharedPOD = podE; }
                            }
                        }
                    }
                }
            }

            if (sharedMx < lastBestTryMx) lastBestTryMx = sharedMx;

            // Rescue check: if any worker updated sharedPOD to <= prob.L (e.g. via early-stop or near deadline), verify & accept!
            if (winSol.empty() && sharedMx <= prob.L + 1e-6 && sharedPOD.size() == reqSz) {
                auto resc = podToFP15(prob, cacheMR, sharedPOD);
                reassignSetIds(prob, resc);
                auto vr = verifySolution(prob, toPlacedPieces(resc));
                if (vr.valid && vr.numSets >= targetN) {
                    solved.store(true);
                    winSol = std::move(resc);
                    winAlgo = "V15-SparrowV15";
                }
            }

            if (solved.load() && winSol.size() == reqSz) {
                auto vp = toPlacedPieces(winSol);
                auto vr = verifySolution(prob, vp);
                if (vr.valid && vr.numSets >= targetN) {
                    curBestN = vr.numSets;
                    curBestPlaced = std::move(vp);
                    curBestVR = vr;
                    curWinAlgo = winAlgo;
                    hasNewBest = true;
                    realWarmFP = winSol;
                    lastBestTryMx = 1e18;
                    continue;
                }
            }
            break;
        }

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - fileStart).count();
        double finalUtil = (double)curBestN * prob.setArea / (prob.L * prob.W) * 100.0;
        bool turnedGreen = (initUtil <= 80.0 && finalUtil > 80.0);

        if (hasNewBest && curBestVR.valid && (curBestN > initWarmN || curBestVR.wasteArea < warmWA - 1e-3)) {
            improvedCnt++;
            if (turnedGreen) newlyGreenCnt++;
            std::ostringstream ofn;
            ofn << outDir << "/set_" << std::setw(6) << std::setfill('0') << id << ".json";
            writeSolutionJson(prob, curBestPlaced, ofn.str());
            double mx = 0.0; for (const auto& p : curBestPlaced) mx = std::max(mx, p.box.maxX);
            std::cout << "[V15] set_" << std::setw(6) << std::setfill('0') << id
                      << " | n=" << curBestN << "/" << nMax << " (prev " << initWarmN << ")"
                      << " | util=" << std::fixed << std::setprecision(2) << finalUtil << "%"
                      << " | WA=" << std::setprecision(2) << curBestVR.wasteArea
                      << " | maxX=" << mx
                      << " | time=" << elapsed << "s"
                      << " | " << curWinAlgo << (turnedGreen ? " [NEW GREEN!]" : " [IMPROVED]") << "\n" << std::flush;
        } else {
            std::cout << "[V15] set_" << std::setw(6) << std::setfill('0') << id
                      << " | n=" << curBestN << "/" << nMax << " (prev " << initWarmN << ")"
                      << " | util=" << std::fixed << std::setprecision(2) << finalUtil << "%"
                      << " | bestTryMx=" << (lastBestTryMx < 1e17 ? lastBestTryMx : -1.0)
                      << " | time=" << elapsed << "s | KEEP\n" << std::flush;
        }
    }

    std::cout << "=== V15 DONE: improved=" << improvedCnt << "/" << ids.size()
              << " | newlyGreen=" << newlyGreenCnt << " ===\n" << std::flush;
    return 0;
}
