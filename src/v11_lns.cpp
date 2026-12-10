// v11: v10 engine (pair + POPCNT contact-blf + compact4) + Interleaved Set-by-Set construction
//      + Ruin-and-Recreate LNS (tail / window ruin, 24-angle contact recreate).
#define main v10_unused_main
#include "v10_contact_compact4.cpp"
#undef main

#include <climits>
#include <functional>

struct Item { int set_id, pidx; };

struct Placer {
    const OptP4Engine& E;
    const Problem& P;
    vector<vector<int>> allowed;
    vector<vector<int>> mgx, mgy;
    vector<vector<vector<int>>> minx;

    Placer(const OptP4Engine& e, const Problem& p, bool wide, int start_gx) : E(e), P(p) {
        int nt = (int)P.pieces.size();
        allowed.resize(nt); mgx.resize(nt); mgy.resize(nt); minx.resize(nt);
        for (int i = 0; i < nt; ++i) {
            const auto& vars = E.variants[i];
            int nv = (int)vars.size();
            const auto& ps = P.pieces[i];
            if (ps.is_circle || nv == 1) allowed[i] = {0};
            else if (wide) {
                int step = (ps.area >= 0.28 * E.max_piece_area) ? 2 : 1;
                for (int v = 0; v < nv; v += step) allowed[i].push_back(v);
                for (const auto& sp : E.same_pairs[i]) {
                    if (find(allowed[i].begin(), allowed[i].end(), sp.var1) == allowed[i].end()) allowed[i].push_back(sp.var1);
                    if (find(allowed[i].begin(), allowed[i].end(), sp.var2) == allowed[i].end()) allowed[i].push_back(sp.var2);
                }
            } else if (ps.area < 0.28 * E.max_piece_area) {
                for (int v = 0; v < nv; v += 2) allowed[i].push_back(v);
            } else {
                int q = E.n_angles / 4, h = E.n_angles / 2;
                allowed[i] = {0, h, q, q + h};
                for (const auto& sp : E.same_pairs[i]) {
                    if (find(allowed[i].begin(), allowed[i].end(), sp.var1) == allowed[i].end()) { allowed[i].push_back(sp.var1); allowed[i].push_back(sp.var2); }
                    if (allowed[i].size() >= 8) break;
                }
            }
            mgx[i].assign(nv, -1); mgy[i].assign(nv, -1); minx[i].resize(nv);
            for (int v : allowed[i]) {
                mgx[i][v] = (int)floor((P.L - vars[v].exact_w) / E.cell);
                mgy[i][v] = (int)floor((P.W - vars[v].exact_h) / E.cell);
                if (mgy[i][v] >= 0) minx[i][v].assign(mgy[i][v] + 1, max(0, start_gx));
            }
        }
    }

    bool place(vector<uint64_t>& board, int set_id, int pidx, double cw, int band, int y_step,
               vector<ContinuousPlacement>& out) {
        const auto& vars = E.variants[pidx];
        int gmin = INT_MAX / 4;
        struct C { int v, gx, gy; };
        vector<C> cands;
        for (int v : allowed[pidx]) {
            int MX = mgx[pidx][v], MY = mgy[pidx][v];
            if (MX < 0 || MY < 0) continue;
            auto& mx = minx[pidx][v];
            const auto& rv = vars[v];
            int xs = (rv.pw >= 20) ? 4 : 2;
            for (int gy = 0; gy <= MY; gy += y_step) {
                int s = mx[gy];
                int lim = min(MX, gmin + band);
                if (s > lim) continue;
                int f = -1, gx = s;
                while (gx <= lim) {
                    if (!E.collides(board, rv, gx, gy)) {
                        int b = max(s, gx - xs + 1);
                        while (b < gx && E.collides(board, rv, b, gy)) b++;
                        f = b; break;
                    }
                    gx += xs;
                }
                if (f < 0 && gx - xs < lim) {
                    for (int b = max(s, gx - xs + 1); b <= lim; ++b)
                        if (!E.collides(board, rv, b, gy)) { f = b; break; }
                }
                if (f >= 0) {
                    mx[gy] = f;
                    if (f < gmin) gmin = f;
                    cands.push_back({v, f, gy});
                } else mx[gy] = lim + 1;
            }
        }
        int bv = -1, bx = -1, by = -1;
        double bs = 1e30;
        for (const auto& c : cands) {
            if (c.gx > gmin + band) continue;
            int MY = mgy[pidx][c.v];
            int cb = (cw > 0.0) ? E.contact_bits(board, vars[c.v], c.gx, c.gy, MY) : 0;
            double sc = c.gx * E.cell - cw * cb + 0.001 * min(c.gy, MY - c.gy);
            if (sc < bs) { bs = sc; bv = c.v; bx = c.gx; by = c.gy; }
        }
        if (bv < 0) return false;
        E.stamp(board, vars[bv], bx, by);
        out.push_back(make_cont(P, set_id, pidx, vars[bv].angle, bx * E.cell, by * E.cell));
        return true;
    }
};

static vector<Item> compute_missing(const Problem& P, int n, const vector<ContinuousPlacement>& pls) {
    int nt = (int)P.pieces.size();
    vector<vector<int>> have(n + 1, vector<int>(nt, 0));
    for (const auto& pl : pls) if (pl.set_id >= 1 && pl.set_id <= n) have[pl.set_id][pl.piece_idx]++;
    vector<Item> miss;
    for (int s = 1; s <= n; ++s)
        for (int p = 0; p < nt; ++p)
            for (int k = have[s][p]; k < P.pieces[p].quantity; ++k) miss.push_back({s, p});
    return miss;
}

// Interleaved set-by-set construction (blocks of k sets), contact-BLF singles.
static int pack_interleaved(const OptP4Engine& E, const Problem& P, int n, int k, const vector<int>& order,
                            double cw, int y_step, vector<ContinuousPlacement>& out) {
    vector<uint64_t> board((size_t)E.BGX * E.BWORDS, 0ULL);
    out.clear();
    Placer pl(E, P, false, 0);
    int band = (cw > 0.0) ? (int)ceil(20.0 / E.cell) : 0;
    int unplaced = 0;
    for (int s0 = 1; s0 <= n; s0 += k) {
        int s1 = min(n, s0 + k - 1);
        for (int pidx : order) {
            for (int s = s0; s <= s1; ++s) {
                for (int q = 0; q < P.pieces[pidx].quantity; ++q) {
                    if (!pl.place(board, s, pidx, cw, band, y_step, out)) {
                        unplaced++;
                        if (unplaced > 16) return unplaced;
                    }
                }
            }
        }
    }
    return unplaced;
}

// Ruin-and-Recreate LNS on a partial solution.
static bool lns_repair(const OptP4Engine& E, const Problem& P, vector<ContinuousPlacement>& pls,
                       const vector<Item>& missing0, mt19937& rng,
                       const function<double()>& elapsed, double deadline) {
    uniform_real_distribution<double> U(0.0, 1.0);
    const double cws[3] = {0.35, 0.70, 0.15};
    int rounds = 0;
    while (elapsed() < deadline) {
        rounds++;
        int m = (int)pls.size();
        if (m == 0) return false;
        vector<char> rem(m, 0);
        int start_gx = 0;
        double r = U(rng);
        if (r < 0.65) {
            vector<int> idx(m);
            iota(idx.begin(), idx.end(), 0);
            sort(idx.begin(), idx.end(), [&](int a, int b) { return pls[a].mxx > pls[b].mxx; });
            double f = 0.04 + 0.20 * U(rng);
            int kk = max((int)missing0.size() + 1, (int)(f * m));
            kk = min(kk, m);
            double mn = 1e30;
            for (int i = 0; i < kk; ++i) { rem[idx[i]] = 1; mn = min(mn, pls[idx[i]].mnx); }
            start_gx = max(0, (int)floor((mn - 60.0) / E.cell));
        } else {
            int c = (int)(rng() % m);
            double cx = 0.5 * (pls[c].mnx + pls[c].mxx);
            double w = 250.0 + 700.0 * U(rng);
            double x0 = max(0.0, cx - 0.5 * w), x1 = cx + 0.5 * w;
            int cnt = 0;
            for (int i = 0; i < m; ++i) if (pls[i].mxx >= x0 && pls[i].mnx <= x1) { rem[i] = 1; cnt++; }
            if (cnt == 0) continue;
            start_gx = max(0, (int)floor((x0 - 60.0) / E.cell));
        }

        vector<uint64_t> base((size_t)E.BGX * E.BWORDS, 0ULL);
        vector<ContinuousPlacement> kept;
        kept.reserve(m);
        vector<Item> items = missing0;
        for (int i = 0; i < m; ++i) {
            if (rem[i]) items.push_back({pls[i].set_id, pls[i].piece_idx});
            else { E.rasterize_cont_to_board(base, pls[i]); kept.push_back(pls[i]); }
        }

        for (int att = 0; att < 3 && elapsed() < deadline; ++att) {
            vector<double> key(items.size());
            for (size_t i = 0; i < items.size(); ++i) {
                double a = P.pieces[items[i].pidx].area;
                key[i] = (att == 0) ? a : a * (0.75 + 0.5 * U(rng));
            }
            vector<int> ord(items.size());
            iota(ord.begin(), ord.end(), 0);
            sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] > key[b]; });

            vector<uint64_t> board = base;
            Placer pl(E, P, true, start_gx);
            double cw = cws[(rounds + att) % 3];
            int band = (int)ceil(25.0 / E.cell);
            vector<ContinuousPlacement> added;
            bool ok = true;
            for (int oi : ord) {
                if (!pl.place(board, items[oi].set_id, items[oi].pidx, cw, band, 3, added)) { ok = false; break; }
            }
            if (ok) {
                pls = kept;
                pls.insert(pls.end(), added.begin(), added.end());
                return true;
            }
        }
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        cerr << "Usage: v11_lns <input.json> <output.json> <start_n> [budget_sec=15] [seed=1]\n";
        return 1;
    }
    string in_path = argv[1], out_path = argv[2];
    int start_n = atoi(argv[3]);
    double budget = (argc >= 5) ? atof(argv[4]) : 15.0;
    unsigned seed = (argc >= 6) ? (unsigned)atoi(argv[5]) : 1u;
    double cell_mm = (argc >= 7) ? atof(argv[6]) : 1.25;

    auto t0 = chrono::high_resolution_clock::now();
    function<double()> elapsed = [&]() { return chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count(); };

    Problem prob = parse_problem(in_path);
    int n_upper = (int)floor((double)prob.L * prob.W / prob.set_area);
    if (start_n >= n_upper) { cout << "IMPROVED=0 | n=" << start_n << "/" << n_upper << "\n"; return 0; }

    OptP4Engine eng(prob, cell_mm, 24);
    mt19937 rng(seed * 7919u + (unsigned)start_n * 104729u + 17u);
    uniform_real_distribution<double> U(0.80, 1.20);

    int nt = (int)prob.pieces.size();
    int best_n = start_n;
    vector<ContinuousPlacement> best_pls;
    bool improved = false;
    string tag = "none";
    double t_found = 0.0;

    int target = best_n + 1;
    vector<double> gls(nt, 1.0);
    vector<ContinuousPlacement> bp_pls; vector<Item> bp_miss; int bp_un = INT_MAX;
    int iter = 0;
    const double cw_choices[4] = {0.35, 0.70, 0.15, 0.0};

    auto on_success = [&](vector<ContinuousPlacement>& pls, const string& t) {
        best_n = target; best_pls = pls; improved = true; tag = t; t_found = elapsed();
        target = best_n + 1;
        fill(gls.begin(), gls.end(), 1.0);
        bp_pls.clear(); bp_miss.clear(); bp_un = INT_MAX;
    };

    while (target <= n_upper && elapsed() < budget) {
        iter++;
        bool construct_phase = (elapsed() < 0.45 * budget) || bp_un == INT_MAX;
        if (construct_phase) {
            vector<int> order(nt);
            iota(order.begin(), order.end(), 0);
            vector<double> key(nt);
            for (int i = 0; i < nt; ++i) {
                double base = (iter % 3 == 0) ? prob.pieces[i].area * prob.pieces[i].quantity : prob.pieces[i].area;
                key[i] = base * gls[i] * ((iter <= 3) ? 1.0 : U(rng));
            }
            sort(order.begin(), order.end(), [&](int a, int b) { return key[a] > key[b]; });
            double cw = cw_choices[(iter - 1) % 4];

            vector<ContinuousPlacement> cand;
            int failed = -1, un;
            string mode;
            if (iter % 3 == 2) {
                int k = 1 + (iter / 3) % 3;
                un = pack_interleaved(eng, prob, target, k, order, cw, 3, cand);
                mode = "interleaved";
            } else {
                vector<int> pc(nt, -1);
                for (int i = 0; i < nt; ++i) {
                    if (eng.same_pairs[i].empty()) continue;
                    if (iter <= 3) pc[i] = 0;
                    else { int c = (int)(rng() % (eng.same_pairs[i].size() + 1)); pc[i] = (c == (int)eng.same_pairs[i].size()) ? -1 : c; }
                }
                un = eng.try_pack_contact(target, order, pc, (iter % 2 == 0), cw, 3, cand, failed);
                mode = "pair+contact";
                if (failed >= 0) gls[failed] *= 1.3;
            }
            if (un == 0) { on_success(cand, mode); continue; }
            if (un > 16) continue;
            vector<Item> miss = compute_missing(prob, target, cand);
            if ((int)miss.size() < bp_un) { bp_un = (int)miss.size(); bp_pls = cand; bp_miss = miss; }

            // quick compact4 on a copy
            {
                vector<ContinuousPlacement> c2 = cand;
                vector<pair<int, int>> mp;
                for (auto& it : miss) mp.push_back({it.set_id, it.pidx});
                if (eng.compact4_and_repair(c2, mp)) { on_success(c2, mode + "+compact4"); continue; }
            }
            // short LNS burst
            {
                vector<ContinuousPlacement> c3 = cand;
                double dl = min(budget, elapsed() + max(1.0, 0.08 * budget));
                if (lns_repair(eng, prob, c3, miss, rng, elapsed, dl)) { on_success(c3, mode + "+lns"); continue; }
            }
        } else {
            vector<ContinuousPlacement> c3 = bp_pls;
            double dl = min(budget, elapsed() + max(2.0, 0.15 * budget));
            if (lns_repair(eng, prob, c3, bp_miss, rng, elapsed, dl)) { on_success(c3, "lns-deep"); continue; }
        }
    }

    if (improved) write_output(out_path, prob, best_pls);
    double wa = (double)prob.L * prob.W - best_n * prob.set_area;
    double util = best_n * prob.set_area / ((double)prob.L * prob.W) * 100.0;
    cout << "IMPROVED=" << (improved ? 1 : 0)
         << " | n=" << best_n << "/" << n_upper
         << " | WA=" << fixed << setprecision(2) << wa
         << " | Util=" << setprecision(2) << util << "%"
         << " | iters=" << iter
         << " | total=" << setprecision(1) << (improved ? t_found : elapsed()) * 1000.0 << "ms"
         << " [v11-" << tag << "]\n";
    return 0;
}
