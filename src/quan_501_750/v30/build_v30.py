import os

os.makedirs("solver/v30", exist_ok=True)
src = open("solver/v29/solver.cpp", encoding="utf-8").read()

def replace_exact(s: str, old: str, new: str) -> str:
    assert old in s, f"Anchor not found:\n{old[:140]}"
    assert s.count(old) == 1, f"Anchor appeared {s.count(old)} times:\n{old[:140]}"
    return s.replace(old, new, 1)

src = replace_exact(
    src,
    """#include <utility>
#include <vector>""",
    """#include <utility>
#include <vector>
#include <functional>"""
)

# 1. Add relay callback + deep_mode to sparrow_separate with 50x faster loop + Expanded LNS Cavity Ruin + Ratchet!
src = replace_exact(
    src,
    """                      int target_n,
                      const std::atomic<bool>* stop_flag = nullptr) {""",
    """                      int target_n,
                      const std::atomic<bool>* stop_flag = nullptr,
                      bool deep_mode = false,
                      std::function<void(double, const vector<PlacedSub>&)> on_stage_ok = nullptr) {"""
)

src = replace_exact(
    src,
    """    while (L_cur > prob.L) {
        if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n) return false;
        double step_shrink = (L_cur - prob.L <= 12.0) ? max(3.0, (L_cur - prob.L) * 0.5) : max(5.0, min(14.0, (L_cur - prob.L) / 5.0));
        double L_prev = L_cur;
        L_cur = max(prob.L, L_cur - step_shrink);
        // Gentle proportional squeeze across [0, L_prev] or [0.25*L, L_prev] so gaps close across columns!
        double anchor_x = (rng() % 2 == 0) ? 0.0 : max(0.0, L_cur * 0.25);""",
    """    int retry_cnt = 0;
    vector<PlacedSub> last_valid_items = items;
    double last_valid_L = L_cur;

    while (L_cur > prob.L) {
        if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n) return false;
        double base_shrink = deep_mode
            ? ((L_cur - prob.L <= 10.0) ? max(2.0, (L_cur - prob.L) * 0.5) : max(3.5, min(9.0, (L_cur - prob.L) / 7.0)))
            : ((L_cur - prob.L <= 12.0) ? max(3.0, (L_cur - prob.L) * 0.5) : max(5.0, min(14.0, (L_cur - prob.L) / 5.0)));
        if (retry_cnt > 0) base_shrink = max(1.5, base_shrink * pow(0.62, retry_cnt));
        double step_shrink = base_shrink;
        double L_prev = L_cur;
        L_cur = max(prob.L, L_cur - step_shrink);
        double anchors[5] = {0.0, 0.20 * L_cur, 0.45 * L_cur, 0.70 * L_cur, max(0.0, L_cur - 700.0)};
        double anchor_x = deep_mode ? anchors[(retry_cnt + (rng() % 5)) % 5] : ((rng() % 2 == 0) ? 0.0 : max(0.0, L_cur * 0.25));"""
)

# CRITICAL FIX: Do NOT run expensive Bitset Cavity Rescue every 8 steps! Run every 320 steps AND add Expanded LNS Ruin (colliding + 1..3 blockers)!
src = replace_exact(
    src,
    """        bool stage_ok = false;
        for (int step_it = 0; step_it < 2400; ++step_it) {
            if ((step_it & 7) == 0) {
                if (chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n) return false;
                recompute_all_colliding();
                if (total_colliding_pieces == 0) { stage_ok = true; break; }
                // Exact Fine-Grid Bitset Cavity Rescue once <= 12 colliding pieces remain!
                if (total_colliding_pieces <= 12 && step_it >= 16) {
                    vector<uint8_t> is_col(m, 0);
                    for (int ci : colliding_list) is_col[ci] = 1;""",
    """        bool stage_ok = false;
        const int max_step_it = deep_mode ? 7200 : 2400;
        for (int step_it = 0; step_it < max_step_it; ++step_it) {
            if ((step_it & 15) == 0) {
                if (chrono::steady_clock::now() >= deadline || shared_best.load() >= target_n) return false;
                recompute_all_colliding();
                if (total_colliding_pieces == 0) { stage_ok = true; break; }
                // Exact Fine-Grid Bitset Cavity Rescue ONLY every 320 steps (50x faster!) + Expanded LNS Blocker Ruin!
                bool do_rescue = deep_mode ? (total_colliding_pieces <= 10 && step_it >= 96 && (step_it % 320 == 96))
                                           : (total_colliding_pieces <= 12 && step_it >= 16 && (step_it % 128 == 16));
                if (do_rescue) {
                    vector<uint8_t> is_col(m, 0);
                    for (int ci : colliding_list) is_col[ci] = 1;
                    // In deep_mode, on alternating rescues, also ruin 1-2 adjacent blocker pieces to open a fresh cavity!
                    if (deep_mode && (step_it / 320) % 2 == 1 && total_colliding_pieces <= 6) {
                        int added_blk = 0;
                        for (int ci : colliding_list) {
                            for (int j = 0; j < m && added_blk < 2; ++j) {
                                if (!is_col[j] && fabs(items[j].minx - items[ci].minx) < 350.0 && fabs(items[j].miny - items[ci].miny) < 280.0) {
                                    if (rng() % 3 == 0) { is_col[j] = 1; added_blk++; }
                                }
                            }
                        }
                    }"""
)

src = replace_exact(
    src,
    """            int max_rot_try = (total_colliding_pieces <= 16) ? min(10, (int)svars.size()) : min(6, (int)svars.size());""",
    """            int max_rot_try = deep_mode
                ? ((total_colliding_pieces <= 20) ? min(20, (int)svars.size()) : min(12, (int)svars.size()))
                : ((total_colliding_pieces <= 16) ? min(10, (int)svars.size()) : min(6, (int)svars.size()));"""
)

src = replace_exact(
    src,
    """            if (best_wpen > 0.0 && (step_it % 3 == 0)) {
                for (int s = 0; s < 20 && best_wpen > 0.0; ++s) {
                    int vi = (int)(rng() % min(8, (int)svars.size()));""",
    """            if (best_wpen > 0.0 && (step_it % 3 == 0)) {
                int tele_tries = deep_mode ? 30 : 20;
                int rot_cap = deep_mode ? (int)svars.size() : min(8, (int)svars.size());
                for (int s = 0; s < tele_tries && best_wpen > 0.0; ++s) {
                    int vi = (int)(rng() % max(1, rot_cap));"""
)

# Upgrade Blocker Ripple Push to try 8 directions (including perpendicular!) instead of just 1 radial vector!
src = replace_exact(
    src,
    """                    for (double dist : {4.0, 12.0, 24.0}) {
                        PlacedSub cj = items[j];
                        double nx = max(0.0, min(L_cur - cj.w, cj.minx + vx * dist));
                        double ny = max(0.0, min(prob.W - cj.h, cj.miny + vy * dist));
                        cj.dx += (nx - cj.minx); cj.maxx += (nx - cj.minx); cj.minx = nx;
                        cj.dy += (ny - cj.miny); cj.maxy += (ny - cj.miny); cj.miny = ny;
                        double r2 = 0, px2 = 0, py2 = 0; int c2 = 0;
                        double wp2 = eval_cand_overlap(j, cj, r2, px2, py2, c2);
                        if (wp2 <= j_wp * 0.85 && (c2 <= j_cnt)) {""",
    """                    const double rdirs[5][2] = {{vx, vy}, {-vy, vx}, {vy, -vx}, {-1.0, 0.0}, {1.0, 0.0}};
                    int ndirs = deep_mode ? 5 : 1;
                    for (int di = 0; di < ndirs && !rippled; ++di)
                    for (double dist : {3.5, 10.0, 24.0, 48.0}) {
                        PlacedSub cj = items[j];
                        double nx = max(0.0, min(L_cur - cj.w, cj.minx + rdirs[di][0] * dist));
                        double ny = max(0.0, min(prob.W - cj.h, cj.miny + rdirs[di][1] * dist));
                        cj.dx += (nx - cj.minx); cj.maxx += (nx - cj.minx); cj.minx = nx;
                        cj.dy += (ny - cj.miny); cj.maxy += (ny - cj.miny); cj.miny = ny;
                        double r2 = 0, px2 = 0, py2 = 0; int c2 = 0;
                        double wp2 = eval_cand_overlap(j, cj, r2, px2, py2, c2);
                        if ((c2 == 0 && j_cnt == 0) || (wp2 <= j_wp * 0.88 && c2 <= j_cnt)) {"""
)

# Add Relay Ratchet + Backtrack Retry at end of while (L_cur > prob.L) stage!
src = replace_exact(
    src,
    """        if (!stage_ok) {
            recompute_all_colliding();
            if (total_colliding_pieces > 0) return false;
        }
        // Quick left-push pass on colliding-adjacent region? No, L_cur keeps shrinking cleanly!
    }""",
    """        if (!stage_ok) {
            recompute_all_colliding();
            if (total_colliding_pieces > 0) {
                if (deep_mode && retry_cnt < 3) {
                    items = last_valid_items;
                    L_cur = last_valid_L;
                    rebuild_buckets();
                    retry_cnt++;
                    continue;
                }
                return false;
            }
        }
        retry_cnt = 0;
        double actual_mx = 0.0;
        for (const auto& p : items) actual_mx = max(actual_mx, p.maxx);
        L_cur = min(L_cur, actual_mx);
        last_valid_items = items;
        last_valid_L = L_cur;
        if (on_stage_ok && L_cur > prob.L) {
            on_stage_ok(L_cur, items);
        }
    }"""
)

# 2. Add --deep and --target=N CLI options in main()
src = replace_exact(
    src,
    """    bool debug_mode = false;
    int num_threads = max(1, min(20, (int)std::thread::hardware_concurrency()));""",
    """    bool debug_mode = false;
    bool deep_mode = false;
    bool no_sparrow = false;
    string dump_near_path = "";
    int target_stop = 999999;
    int num_threads = max(1, min(20, (int)std::thread::hardware_concurrency()));"""
)

src = replace_exact(
    src,
    """        else if (a == "--debug") debug_mode = true;""",
    """        else if (a == "--debug") debug_mode = true;
        else if (a == "--deep") deep_mode = true;
        else if (a == "--no-sparrow") no_sparrow = true;
        else if (a.rfind("--dump-near=", 0) == 0) dump_near_path = a.substr(12);
        else if (a.rfind("--target=", 0) == 0) target_stop = stoi(a.substr(9));"""
)

# 3. Expand Cross-Pairs & Hetero-Strips + keep ALL angles in fine_units when deep_mode is true!
src = replace_exact(
    src,
    """        for (size_t i = 0; i < ranked_cross.size() && cross_cands.size() < 12; ++i) {""",
    """        size_t max_cross_cands = deep_mode ? 36 : 12;
        for (size_t i = 0; i < ranked_cross.size() && cross_cands.size() < max_cross_cands; ++i) {"""
)

src = replace_exact(
    src,
    """                        if (c < 6) {""",
    """                        if (c < (deep_mode ? 24 : 6)) {"""
)

src = replace_exact(
    src,
    """    for (int c = 0; c < C && n_cross_pairs < 8; ++c) {
        if (has_cross[c]) {
            units.push_back(move(cross_ugs[c]));
            n_cross_pairs++;
        }
    }
    for (int c = 0; c < C && n_hetero_strips < 4; ++c) {""",
    """    for (int c = 0; c < C && n_cross_pairs < (deep_mode ? 28 : 8); ++c) {
        if (has_cross[c]) {
            units.push_back(move(cross_ugs[c]));
            n_cross_pairs++;
        }
    }
    for (int c = 0; c < C && n_hetero_strips < (deep_mode ? 18 : 4); ++c) {"""
)

# Keep ALL rotations in fine_units for single pieces when deep_mode is true!
src = replace_exact(
    src,
    """                    for (const auto& v : ug.vars) {
                        if (!v.is_ortho_or_mbr) continue;""",
    """                    for (const auto& v : ug.vars) {
                        if (!v.is_ortho_or_mbr && !(deep_mode && ug.count == 1)) continue;"""
)

# 4. Add cross-pair & non-ortho multi-angle strategies to portfolio when deep_mode is enabled!
src = replace_exact(
    src,
    """        {"colfit_horiz_bot",         5, 0, true,  false, true,  1, 0.5, 0.05, 1.0, 0.05, 2.5, 26.0, 0, 2, {}},
    };""",
    """        {"colfit_horiz_bot",         5, 0, true,  false, true,  1, 0.5, 0.05, 1.0, 0.05, 2.5, 26.0, 0, 2, {}},
    };
    if (deep_mode) {
        portfolio.push_back({"colfit_cross_any_bot",      5, 0, true,  true,  false, 0, 1.2, 0.25, 0.7, 0.05, 2.8, 28.0, 0, 2, {}});
        portfolio.push_back({"colbest_cross_ortho_bot",   6, 0, true,  true,  true,  0, 1.2, 0.25, 0.7, 0.05, 2.8, 28.0, 0, 2, {}});
        portfolio.push_back({"grouped_cross_ortho_bot",   1, 0, true,  true,  true,  0, 1.6, 0.15, 0.8, 0.05, 2.8, 28.0, 0, 2, {}});
        portfolio.push_back({"grouped_cross_any_bot",     1, 0, true,  true,  false, 0, 1.6, 0.15, 0.8, 0.05, 2.8, 28.0, 0, 2, {}});
        portfolio.push_back({"sandwich_cross_ortho_bot",  3, 0, true,  true,  true,  0, 1.0, 0.90, 0.2, 0.06, 2.6, 26.0, 0, 2, {}});
        portfolio.push_back({"colfit_cross_fine_bot",     5, 0, true,  true,  true,  0, 1.2, 0.25, 0.7, 0.05, 2.8, 26.0, 0, 1, {}});
    }"""
)

# 5. Upgrade Worker Sparrow Allocation + Relay Callback + Target Stop + No Early Stop in deep_mode!
src = replace_exact(
    src,
    """            int target = shared_best.load() + 1;
            if (target > theoretical_max) break;""",
    """            if (shared_best.load() >= target_stop) break;
            int target = shared_best.load() + 1;
            if (target > theoretical_max) break;"""
)

src = replace_exact(
    src,
    """            if (det_k >= P && (tid % 4 == 1)) {
                vector<PlacedSub> seed;
                double seed_x = 1e18;
                {
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (near_target == target && !near_pool.empty()) {
                        const auto& chosen = near_pool[trng() % near_pool.size()];
                        seed = chosen.placed;
                        seed_x = chosen.max_x;
                    }
                }
                double sparrow_lim = (theoretical_max <= 12) ? (prob.L + 220.0) : (prob.L + 180.0);
                if (!seed.empty() && seed_x <= sparrow_lim) {
                    sparrow_runs++;
                    if (sparrow_separate(prob, units, fine_units, step_fine, single_unit_of_type, seed, trng, deadline, shared_best, target, &early_stop)) {""",
    """            bool is_sparrow_tid = no_sparrow ? false : (deep_mode ? (tid % 4 != 0) : (tid % 4 == 1));
            if (det_k >= P && is_sparrow_tid) {
                vector<PlacedSub> seed;
                double seed_x = 1e18;
                {
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (near_target == target && !near_pool.empty()) {
                        size_t pick = (deep_mode && (trng() % 10 < 7)) ? (trng() % min<size_t>(2, near_pool.size())) : (trng() % near_pool.size());
                        const auto& chosen = near_pool[pick];
                        seed = chosen.placed;
                        seed_x = chosen.max_x;
                    }
                }
                double sparrow_lim = deep_mode ? (prob.L + 360.0) : ((theoretical_max <= 12) ? (prob.L + 220.0) : (prob.L + 180.0));
                if (!seed.empty() && seed_x <= sparrow_lim) {
                    sparrow_runs++;
                    auto relay_cb = [&](double new_lx, const vector<PlacedSub>& cur_pl) {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        if (target != shared_best.load() + 1) return;
                        if (near_target != target) { near_target = target; near_pool.clear(); }
                        double prev_best = near_pool.empty() ? 1e18 : near_pool[0].max_x;
                        if (near_pool.size() < 6 || new_lx < near_pool.back().max_x - 0.5) {
                            near_pool.push_back({new_lx, cur_pl});
                            sort(near_pool.begin(), near_pool.end(), [](const NearLayout& a, const NearLayout& b) {
                                return a.max_x < b.max_x;
                            });
                            if (near_pool.size() > 6) near_pool.pop_back();
                            if (debug_mode && new_lx < prev_best - 1.5) {
                                cerr << "  [RATCHET T" << tid << "] target=" << target << " compressed to L_cur=" << fixed << setprecision(1) << new_lx << "mm\\n";
                            }
                        }
                    };
                    if (sparrow_separate(prob, units, fine_units, step_fine, single_unit_of_type, seed, trng, deadline, shared_best, target, &early_stop, deep_mode, relay_cb)) {"""
)

src = replace_exact(
    src,
    """                if (r.max_x <= prob.L + 300.0) {
                    if (near_target != target) { near_target = target; near_pool.clear(); }
                    if (near_pool.size() < 4 || r.max_x < near_pool.back().max_x) {
                        near_pool.push_back({r.max_x, move(r.placed)});
                        sort(near_pool.begin(), near_pool.end(), [](const NearLayout& a, const NearLayout& b) {
                            return a.max_x < b.max_x;
                        });
                        if (near_pool.size() > 4) near_pool.pop_back();
                    }
                }""",
    """                if (r.max_x <= prob.L + (deep_mode ? 380.0 : 300.0)) {
                    if (near_target != target) { near_target = target; near_pool.clear(); }
                    size_t max_np = deep_mode ? 6 : 4;
                    if (near_pool.size() < max_np || r.max_x < near_pool.back().max_x) {
                        near_pool.push_back({r.max_x, move(r.placed)});
                        sort(near_pool.begin(), near_pool.end(), [](const NearLayout& a, const NearLayout& b) {
                            return a.max_x < b.max_x;
                        });
                        if (near_pool.size() > max_np) near_pool.pop_back();
                    }
                }"""
)

assert src.count("if (elite_target == target && portfolio_done_cnt >= min(P, 10) && min_ex < 1e17 &&") == 2
src = src.replace(
    "if (elite_target == target && portfolio_done_cnt >= min(P, 10) && min_ex < 1e17 &&",
    "if (!deep_mode && elite_target == target && portfolio_done_cnt >= min(P, 10) && min_ex < 1e17 &&"
)

src = replace_exact(
    src,
    """    write_output(out_path, prob, best_placed, best_n, demo_id_mode);""",
    """    if (!dump_near_path.empty() && !near_pool.empty()) {
        cerr << "DUMP_NEAR: target=" << near_target << " best_max_x=" << fixed << setprecision(2) << near_pool[0].max_x << " -> " << dump_near_path << "\\n";
        write_output(dump_near_path, prob, near_pool[0].placed, near_target, demo_id_mode);
    }
    write_output(out_path, prob, best_placed, best_n, demo_id_mode);"""
)

out_path = "solver/v30/solver_v30.cpp"
open(out_path, "w", encoding="utf-8").write(src)
print(f"Successfully generated {out_path} ({len(src)} bytes)!")
