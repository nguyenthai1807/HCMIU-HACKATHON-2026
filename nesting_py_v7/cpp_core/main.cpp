// core_solver — Lõi C++17 tách chồng lấn (Overlap Minimization + Guided Local Search) cho nesting-py.
// Bản nâng cấp Mức 2 (#4):
//   - Mức 1: Uniform Spatial Grid O(1), ma trận trọng số phẳng + GLS weight decay, tìm kiếm 2 tầng Thô -> Mịn,
//            ép biên dải (clamp in-strip), phá cụm (cluster ruin-and-recreate), khởi tạo đa dạng 14 đảo (nén x 0.94..1.00),
//            nới EARLY_STOP.
//   - Mức 2 (--sat 1, mặc định):
//       * Phân rã đa giác nới P^+ thành hợp chính xác các đa giác lồi (Ear-Clipping + Hertel–Mehlhorn, <= 16 đỉnh/mảnh lồi).
//       * Vòng lặp nóng KHÔNG cấp phát bộ nhớ động (zero heap alloc): Piece POD 64-byte + buffer phẳng WorldConvex.
//       * Hàm năng lượng SAT penetration depth (d^2 + 0.2*d) + vector tách tối thiểu chính xác (MTV) & trượt tiếp tuyến NFP.
//       * Xác nhận nghiệm cuối E_SAT == 0 bằng Clipper2 Path64 chính xác tuyệt đối (feasible_exact) + báo cáo e0/emin
//         theo đúng diện tích giao Clipper2 (mm^2) để so sánh trực tiếp với bản cũ & Mức 1.
#include <clipper2/clipper.h>
#include <nlohmann/json.hpp>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace Clipper2Lib;
using json = nlohmann::json;

static const double SCALE = 1e4;          // 1 đơn vị nguyên = 0.1 micromet
static const double SAFETY = 0.0025;      // nới thêm ngoài gap/2 + 0.0005 (bù làm tròn)
static const double SAT_EXTRA = 0.0005;   // đệm 0.5 um cho phân rã lồi để E_SAT=0 => Clipper2 Path64=0 chắc chắn
static const double EDGE = 1e-4;          // cách mép vải
static const double OV_EPS = 1e-6;        // mm^2: dưới mức này coi như không giao
static const double K_PI = 3.14159265358979323846;
static constexpr int MAX_CVX_V = 16;      // số đỉnh tối đa mỗi mảnh lồi con

// Tham số cấu hình (giữ toàn bộ cờ cũ + cờ Mức 1 & Mức 2)
static double SIMPLIFY_E = 0.5;
static double SHRINK_FRAC = -1.0;         // < 0: tự động (0.0 khi bật diverse-init, 0.15 khi tắt)
static double INS_SLICE = 12.0;
static bool FAST_COLLIDE = true;
static bool EARLY_STOP = true;
static double GIVEUP_EMIN = 25000.0;
static bool USE_GRID = true;
static double GRID_CELL = 0.0;
static double DECAY_FACTOR = 0.90;
static int DECAY_EVERY = 1500;
static bool TWO_STAGE = true;
static bool DIVERSE_INIT = true;
static double MIN_COMPRESS = 0.94;
static bool USE_SAT = true;               // Mức 2: Convex Decomposition + SAT penetration depth
static double STEP_BUDGET = 0.0;          // (#6) > 0: ngân sách riêng p2_budget (giây) cho mỗi lần thử n+1; thất bại -> dừng ngay!
static double FAST_GIVEUP = 0.0;          // (#6) > 0: nếu sau 55% ngân sách mục tiêu mà emin_area > FAST_GIVEUP -> dừng sớm!
static double GATE0_EMIN = 0.0;           // (#8) > 0: lát thăm dò 5.0s (không Island Elitism); emin_area > GATE0_EMIN -> bỏ ngay!
static double GATE1_EMIN = 0.0;           // (#6) > 0: ở ~10.5s, nếu emin_area > GATE1_EMIN -> bỏ ngay mục tiêu vô vọng!
static double GATE2_EMIN = 0.0;           // (#6) > 0: ở ~12s, nếu emin_area > GATE2_EMIN -> bỏ mục tiêu!
static double GATE3_EMIN = 0.0;           // (#6) > 0: ở ~20s, nếu emin_area > GATE3_EMIN -> bỏ mục tiêu!

using Clock = std::chrono::steady_clock;
static double now_s() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct Pt2 { double x, y; };

static inline double cross2(const Pt2& a, const Pt2& b, const Pt2& c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

// Bao lồi Monotone Chain (CCW) — dùng cho kẹp biên dải nhanh trên đỉnh mảnh thật
static std::vector<Pt2> convex_hull(std::vector<Pt2> pts) {
  if (pts.size() <= 3) return pts;
  std::sort(pts.begin(), pts.end(), [](const Pt2& a, const Pt2& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
  });
  std::vector<Pt2> h;
  h.reserve(pts.size() + 2);
  for (const auto& p : pts) {
    while (h.size() >= 2 && cross2(h[h.size() - 2], h.back(), p) <= 1e-9) h.pop_back();
    h.push_back(p);
  }
  size_t lower = h.size();
  for (int i = (int)pts.size() - 2; i >= 0; --i) {
    const auto& p = pts[i];
    while (h.size() > lower && cross2(h[h.size() - 2], h.back(), p) <= 1e-9) h.pop_back();
    h.push_back(p);
  }
  if (h.size() > 1) h.pop_back();
  return h;
}

// Mảnh lồi cục bộ (CCW, <= MAX_CVX_V đỉnh)
struct ConvexLocal {
  int nv = 0;
  bool circle = false;
  double rad = 0.0;
  double lx[MAX_CVX_V], ly[MAX_CVX_V];
  double nx[MAX_CVX_V], ny[MAX_CVX_V];    // pháp tuyến đơn vị hướng ra ngoài của cạnh k -> (k+1)%nv
  double ldot[MAX_CVX_V];                 // lx[k]*nx[k] + ly[k]*ny[k] (bất biến dưới phép quay!)
};

// Mảnh lồi trong tọa độ thế giới (stack/flat-pool, không cấp phát động)
struct WorldConvex {
  int nv = 0;
  bool circle = false;
  double cx = 0.0, cy = 0.0, rad = 0.0;
  double bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
  double x[MAX_CVX_V], y[MAX_CVX_V];
  double ux[MAX_CVX_V], uy[MAX_CVX_V];
  double sup[MAX_CVX_V];                  // max_{p in poly} (p . u_k) = ldot[k] + pos . u_k
};

// Ear-Clipping + Hertel–Mehlhorn: phân rã đa giác đơn CCW thành các mảnh lồi (<= MAX_CVX_V đỉnh) bảo toàn diện tích
static std::vector<ConvexLocal> decompose_convex(const std::vector<Pt2>& raw_poly) {
  std::vector<Pt2> P;
  P.reserve(raw_poly.size());
  for (const auto& p : raw_poly) {
    if (P.empty() || std::hypot(p.x - P.back().x, p.y - P.back().y) > 1e-5) P.push_back(p);
  }
  if (P.size() >= 2 && std::hypot(P.front().x - P.back().x, P.front().y - P.back().y) <= 1e-5) P.pop_back();
  // Loại đỉnh thẳng hàng dư thừa trên cạnh
  bool cleaned = true;
  while (cleaned && P.size() > 3) {
    cleaned = false;
    for (size_t i = 0; i < P.size(); ++i) {
      const Pt2& a = P[(i + P.size() - 1) % P.size()];
      const Pt2& b = P[i];
      const Pt2& c = P[(i + 1) % P.size()];
      double cr = cross2(a, b, c);
      double dot = (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y);
      double len = std::hypot(b.x - a.x, b.y - a.y) + std::hypot(c.x - b.x, c.y - b.y);
      if (std::fabs(cr) <= 1e-7 * std::max(1.0, len) && dot > 0) {
        P.erase(P.begin() + i);
        cleaned = true;
        break;
      }
    }
  }
  if (P.size() < 3) return {};
  double sarea = 0;
  for (size_t i = 0; i < P.size(); ++i) {
    const Pt2 &a = P[i], &b = P[(i + 1) % P.size()];
    sarea += a.x * b.y - b.x * a.y;
  }
  if (sarea < 0) std::reverse(P.begin(), P.end());

  auto pt_in_tri = [](const Pt2& p, const Pt2& a, const Pt2& b, const Pt2& c) {
    double c1 = cross2(a, b, p), c2 = cross2(b, c, p), c3 = cross2(c, a, p);
    return c1 >= -1e-7 && c2 >= -1e-7 && c3 >= -1e-7;
  };

  // 1. Ear-clipping triangulation
  std::vector<int> V(P.size());
  for (size_t i = 0; i < P.size(); ++i) V[i] = (int)i;
  std::vector<std::vector<int>> polys;
  polys.reserve(P.size() - 2);

  while (V.size() > 3) {
    int sz = (int)V.size();
    int best_k = -1;
    double best_sc = -1e300;
    for (int k = 0; k < sz; ++k) {
      int ia = V[(k + sz - 1) % sz], ib = V[k], ic = V[(k + 1) % sz];
      const Pt2 &a = P[ia], &b = P[ib], &c = P[ic];
      double cr = cross2(a, b, c);
      if (cr <= 1e-8) continue;
      bool ok = true;
      for (int j = 0; j < sz; ++j) {
        int ij = V[j];
        if (ij == ia || ij == ib || ij == ic) continue;
        const Pt2& q = P[ij];
        if ((std::fabs(q.x - a.x) < 1e-7 && std::fabs(q.y - a.y) < 1e-7) ||
            (std::fabs(q.x - b.x) < 1e-7 && std::fabs(q.y - b.y) < 1e-7) ||
            (std::fabs(q.x - c.x) < 1e-7 && std::fabs(q.y - c.y) < 1e-7)) continue;
        if (pt_in_tri(q, a, b, c)) { ok = false; break; }
      }
      if (ok) {
        double lab = std::hypot(b.x - a.x, b.y - a.y), lbc = std::hypot(c.x - b.x, c.y - b.y);
        double lca = std::hypot(a.x - c.x, a.y - c.y);
        double perim2 = (lab + lbc + lca) * (lab + lbc + lca) + 1e-9;
        double sc = cr / perim2; // ưu tiên tam giác đều đặn, tránh tam giác kim
        if (sc > best_sc) { best_sc = sc; best_k = k; }
      }
    }
    if (best_k < 0) {
      // Dự phòng hiếm khi có đỉnh suy biến sát cạnh: chọn góc lồi lớn nhất
      for (int k = 0; k < sz; ++k) {
        int ia = V[(k + sz - 1) % sz], ib = V[k], ic = V[(k + 1) % sz];
        double cr = cross2(P[ia], P[ib], P[ic]);
        if (cr > best_sc) { best_sc = cr; best_k = k; }
      }
    }
    int ia = V[(best_k + sz - 1) % sz], ib = V[best_k], ic = V[(best_k + 1) % sz];
    if (cross2(P[ia], P[ib], P[ic]) > 1e-9) polys.push_back({ia, ib, ic});
    V.erase(V.begin() + best_k);
  }
  if (V.size() == 3 && cross2(P[V[0]], P[V[1]], P[V[2]]) > 1e-9) {
    polys.push_back({V[0], V[1], V[2]});
  }

  // 2. Hertel–Mehlhorn: gộp tham lam hai mảnh lồi chung đường chéo nếu hợp vẫn lồi và <= MAX_CVX_V đỉnh
  auto is_convex_ring = [&](const std::vector<int>& ring) {
    int m = (int)ring.size();
    if (m < 3 || m > MAX_CVX_V) return false;
    for (int i = 0; i < m; ++i) {
      const Pt2& a = P[ring[(i + m - 1) % m]];
      const Pt2& b = P[ring[i]];
      const Pt2& c = P[ring[(i + 1) % m]];
      if (cross2(a, b, c) < -1e-7) return false;
    }
    return true;
  };

  bool merged = true;
  while (merged) {
    merged = false;
    for (size_t p1 = 0; p1 < polys.size() && !merged; ++p1) {
      const auto& A = polys[p1];
      int na = (int)A.size();
      for (int e1 = 0; e1 < na && !merged; ++e1) {
        int u = A[e1], v = A[(e1 + 1) % na];
        for (size_t p2 = p1 + 1; p2 < polys.size() && !merged; ++p2) {
          const auto& B = polys[p2];
          int nb = (int)B.size();
          if (na + nb - 2 > MAX_CVX_V) continue;
          for (int e2 = 0; e2 < nb; ++e2) {
            if (B[e2] == v && B[(e2 + 1) % nb] == u) {
              // Nối A và B qua đường chéo (u, v)
              std::vector<int> M;
              M.reserve(na + nb - 2);
              M.push_back(u);
              for (int k = 2; k < nb; ++k) M.push_back(B[(e2 + k) % nb]);
              M.push_back(v);
              for (int k = 2; k < na; ++k) M.push_back(A[(e1 + k) % na]);
              // Bỏ đỉnh thẳng hàng tại chỗ nối nếu có
              for (int pass = 0; pass < 2 && M.size() > 3; ++pass) {
                for (size_t i = 0; i < M.size(); ++i) {
                  int m = (int)M.size();
                  const Pt2& pa = P[M[(i + m - 1) % m]];
                  const Pt2& pb = P[M[i]];
                  const Pt2& pc = P[M[(i + 1) % m]];
                  double len = std::hypot(pb.x - pa.x, pb.y - pa.y) + std::hypot(pc.x - pb.x, pc.y - pb.y);
                  if (std::fabs(cross2(pa, pb, pc)) <= 1e-7 * std::max(1.0, len)) {
                    M.erase(M.begin() + i);
                    break;
                  }
                }
              }
              if (is_convex_ring(M)) {
                polys[p1] = std::move(M);
                polys.erase(polys.begin() + p2);
                merged = true;
              }
              break;
            }
          }
        }
      }
    }
  }

  // 3. Đóng gói ConvexLocal kèm pháp tuyến đơn vị hướng ra ngoài & ldot bất biến quay
  std::vector<ConvexLocal> out;
  out.reserve(polys.size());
  for (const auto& ring : polys) {
    int m = (int)ring.size();
    if (m < 3 || m > MAX_CVX_V) continue;
    ConvexLocal cl;
    cl.nv = m;
    cl.circle = false;
    for (int i = 0; i < m; ++i) {
      cl.lx[i] = P[ring[i]].x;
      cl.ly[i] = P[ring[i]].y;
    }
    bool valid_n = true;
    for (int i = 0; i < m; ++i) {
      int j = (i + 1) % m;
      double dx = cl.lx[j] - cl.lx[i], dy = cl.ly[j] - cl.ly[i];
      double L = std::hypot(dx, dy);
      if (L < 1e-9) { valid_n = false; break; }
      cl.nx[i] = dy / L;
      cl.ny[i] = -dx / L;
      cl.ldot[i] = cl.lx[i] * cl.nx[i] + cl.ly[i] * cl.ny[i];
    }
    if (valid_n) out.push_back(cl);
  }
  return out;
}

struct Type {
  std::string id;
  int qty = 1;
  bool circle = false;
  double radius = 0, area = 0, diag = 100.0;
  std::vector<double> vx, vy;        // đỉnh gốc, đã trừ tâm c0
  std::vector<double> hx, hy;        // đỉnh bao lồi mảnh thật (dùng kẹp biên cực nhanh)
  double c0x = 0, c0y = 0;
  std::vector<double> ox, oy;        // đa giác nới sát biên thật cho Clipper2 (exact gate)
  std::vector<ConvexLocal> cparts;   // phân rã lồi đang kích hoạt
  std::vector<ConvexLocal> cparts_coarse, cparts_tight;
  bool free_rot = true;
  std::vector<double> allowed;       // rad
};

struct Pose { double th = 0, x = 0, y = 0; };

// Piece gọn nhẹ 80-byte POD trong vòng lặp nóng (không giữ std::vector trên heap khi USE_SAT = true)
struct Piece {
  int type = 0, set_id = 0;
  int c_beg = 0, c_cnt = 0;          // lát [c_beg, c_beg + c_cnt) trong State::wpool
  Pose p;
  double bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
  double rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
  Path64 off;                        // chỉ dựng khi USE_SAT = false hoặc trong feasible_exact()
};

struct Problem {
  double L = 6000, W = 1500, gap = 1.0, zone_gap = 0.0, d = 0.503;
  double default_cell = 180.0;
  int max_cparts = 1;
  std::vector<Type> types;
  std::vector<Path64> zones;
  std::vector<double> zb;
};

// ---------------------------------------------------------------- biến đổi hình học
static void build_path64_only(const Problem& pb, Piece& pc) {
  const Type& t = pb.types[pc.type];
  const double c = std::cos(pc.p.th), s = std::sin(pc.p.th);
  pc.off.clear();
  pc.off.reserve(t.ox.size());
  double bx0 = 1e18, by0 = 1e18, bx1 = -1e18, by1 = -1e18;
  for (size_t k = 0; k < t.ox.size(); ++k) {
    double x = c * t.ox[k] - s * t.oy[k] + pc.p.x, y = s * t.ox[k] + c * t.oy[k] + pc.p.y;
    bx0 = std::min(bx0, x); bx1 = std::max(bx1, x);
    by0 = std::min(by0, y); by1 = std::max(by1, y);
    pc.off.emplace_back((int64_t)std::llround(x * SCALE), (int64_t)std::llround(y * SCALE));
  }
  pc.bx0 = bx0; pc.by0 = by0; pc.bx1 = bx1; pc.by1 = by1;
}

static inline void transform_cparts(const Type& t, const Pose& p, WorldConvex* dst,
                                    double& bx0, double& by0, double& bx1, double& by1) {
  const double c = std::cos(p.th), s = std::sin(p.th);
  bx0 = 1e18; by0 = 1e18; bx1 = -1e18; by1 = -1e18;
  const int nc = (int)t.cparts.size();
  for (int idx = 0; idx < nc; ++idx) {
    const ConvexLocal& cl = t.cparts[idx];
    WorldConvex& wc = dst[idx];
    wc.nv = cl.nv;
    wc.circle = cl.circle;
    if (cl.circle) {
      wc.cx = p.x; wc.cy = p.y; wc.rad = cl.rad;
      wc.bx0 = p.x - cl.rad; wc.bx1 = p.x + cl.rad;
      wc.by0 = p.y - cl.rad; wc.by1 = p.y + cl.rad;
    } else {
      double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
      const int m = cl.nv;
      for (int k = 0; k < m; ++k) {
        double wx = c * cl.lx[k] - s * cl.ly[k] + p.x;
        double wy = s * cl.lx[k] + c * cl.ly[k] + p.y;
        wc.x[k] = wx; wc.y[k] = wy;
        if (wx < x0) x0 = wx;
        if (wx > x1) x1 = wx;
        if (wy < y0) y0 = wy;
        if (wy > y1) y1 = wy;
        double ux = c * cl.nx[k] - s * cl.ny[k];
        double uy = s * cl.nx[k] + c * cl.ny[k];
        wc.ux[k] = ux; wc.uy[k] = uy;
        wc.sup[k] = cl.ldot[k] + p.x * ux + p.y * uy;
      }
      wc.bx0 = x0; wc.bx1 = x1; wc.by0 = y0; wc.by1 = y1;
    }
    if (wc.bx0 < bx0) bx0 = wc.bx0;
    if (wc.bx1 > bx1) bx1 = wc.bx1;
    if (wc.by0 < by0) by0 = wc.by0;
    if (wc.by1 > by1) by1 = wc.by1;
  }
}

static void build_piece(const Problem& pb, Piece& pc, WorldConvex* wc_dst = nullptr) {
  const Type& t = pb.types[pc.type];
  const double c = std::cos(pc.p.th), s = std::sin(pc.p.th);
  if (t.circle) {
    pc.rx0 = pc.p.x - t.radius; pc.rx1 = pc.p.x + t.radius;
    pc.ry0 = pc.p.y - t.radius; pc.ry1 = pc.p.y + t.radius;
  } else {
    double a0 = 1e18, b0 = 1e18, a1 = -1e18, b1 = -1e18;
    for (size_t k = 0; k < t.hx.size(); ++k) {
      double x = c * t.hx[k] - s * t.hy[k] + pc.p.x, y = s * t.hx[k] + c * t.hy[k] + pc.p.y;
      a0 = std::min(a0, x); a1 = std::max(a1, x);
      b0 = std::min(b0, y); b1 = std::max(b1, y);
    }
    pc.rx0 = a0; pc.rx1 = a1; pc.ry0 = b0; pc.ry1 = b1;
  }
  if (USE_SAT && wc_dst) {
    transform_cparts(t, pc.p, wc_dst, pc.bx0, pc.by0, pc.bx1, pc.by1);
    if (!pb.zones.empty()) build_path64_only(pb, pc);
  } else {
    build_path64_only(pb, pc);
  }
}

// Dịch chuyển thuần tịnh tiến (giữ nguyên góc th): không tính lại cos/sin hay bao lồi, nhanh gấp ~3 lần!
static inline void translate_piece_clamped(const Problem& pb, double Lx, const Piece& base_pc,
                                           const WorldConvex* base_wc, double target_x, double target_y,
                                           Piece& out_pc, WorldConvex* out_wc) {
  out_pc = base_pc;
  double dx_min = EDGE - base_pc.rx0, dx_max = (Lx - EDGE) - base_pc.rx1;
  double dx = (dx_min <= dx_max) ? std::clamp(target_x - base_pc.p.x, dx_min, dx_max) : 0.5 * (dx_min + dx_max);
  double dy_min = EDGE - base_pc.ry0, dy_max = (pb.W - EDGE) - base_pc.ry1;
  double dy = (dy_min <= dy_max) ? std::clamp(target_y - base_pc.p.y, dy_min, dy_max) : 0.5 * (dy_min + dy_max);

  out_pc.p.x = base_pc.p.x + dx;
  out_pc.p.y = base_pc.p.y + dy;
  out_pc.rx0 = base_pc.rx0 + dx; out_pc.rx1 = base_pc.rx1 + dx;
  out_pc.ry0 = base_pc.ry0 + dy; out_pc.ry1 = base_pc.ry1 + dy;
  out_pc.bx0 = base_pc.bx0 + dx; out_pc.bx1 = base_pc.bx1 + dx;
  out_pc.by0 = base_pc.by0 + dy; out_pc.by1 = base_pc.by1 + dy;

  if (USE_SAT && base_wc && out_wc) {
    const int nc = (int)pb.types[base_pc.type].cparts.size();
    for (int idx = 0; idx < nc; ++idx) {
      const WorldConvex& src = base_wc[idx];
      WorldConvex& dst = out_wc[idx];
      dst.nv = src.nv;
      dst.circle = src.circle;
      dst.bx0 = src.bx0 + dx; dst.bx1 = src.bx1 + dx;
      dst.by0 = src.by0 + dy; dst.by1 = src.by1 + dy;
      if (src.circle) {
        dst.cx = src.cx + dx; dst.cy = src.cy + dy; dst.rad = src.rad;
      } else {
        const int m = src.nv;
        for (int k = 0; k < m; ++k) {
          dst.x[k] = src.x[k] + dx;
          dst.y[k] = src.y[k] + dy;
          dst.ux[k] = src.ux[k];
          dst.uy[k] = src.uy[k];
          dst.sup[k] = src.sup[k] + dx * src.ux[k] + dy * src.uy[k];
        }
      }
    }
    if (!pb.zones.empty()) build_path64_only(pb, out_pc);
  } else {
    build_path64_only(pb, out_pc);
  }
}

// Dựng mảnh + ép tâm vào trong dải [EDGE, Lx - EDGE] x [EDGE, W - EDGE], zero heap alloc khi USE_SAT && zones rỗng
static void build_piece_clamped(const Problem& pb, double Lx, Piece& pc, WorldConvex* wc_dst = nullptr) {
  const Type& t = pb.types[pc.type];
  const double c = std::cos(pc.p.th), s = std::sin(pc.p.th);
  double lx0, lx1, ly0, ly1;
  if (t.circle) {
    lx0 = -t.radius; lx1 = t.radius; ly0 = -t.radius; ly1 = t.radius;
  } else {
    lx0 = 1e18; ly0 = 1e18; lx1 = -1e18; ly1 = -1e18;
    for (size_t k = 0; k < t.hx.size(); ++k) {
      double x = c * t.hx[k] - s * t.hy[k], y = s * t.hx[k] + c * t.hy[k];
      if (x < lx0) lx0 = x;
      if (x > lx1) lx1 = x;
      if (y < ly0) ly0 = y;
      if (y > ly1) ly1 = y;
    }
  }
  double xmin = EDGE - lx0, xmax = (Lx - EDGE) - lx1;
  pc.p.x = (xmin <= xmax) ? std::clamp(pc.p.x, xmin, xmax) : 0.5 * (xmin + xmax);
  double ymin = EDGE - ly0, ymax = (pb.W - EDGE) - ly1;
  pc.p.y = (ymin <= ymax) ? std::clamp(pc.p.y, ymin, ymax) : 0.5 * (ymin + ymax);

  pc.rx0 = pc.p.x + lx0; pc.rx1 = pc.p.x + lx1;
  pc.ry0 = pc.p.y + ly0; pc.ry1 = pc.p.y + ly1;

  if (USE_SAT && wc_dst) {
    transform_cparts(t, pc.p, wc_dst, pc.bx0, pc.by0, pc.bx1, pc.by1);
    if (!pb.zones.empty()) build_path64_only(pb, pc);
  } else {
    build_path64_only(pb, pc);
  }
}

// ---------------------------------------------------------------- SAT Penetration Depth & MTV (Mức 2)
// Trả về độ sâu xuyên d >= 0 (mm) giữa 2 mảnh lồi A và B; nếu mtv_x != nullptr thì ghi vector đẩy A tách khỏi B.
static inline double sat_convex_pair(const WorldConvex& A, const WorldConvex& B,
                                     double* mtv_x = nullptr, double* mtv_y = nullptr) {
  if (A.bx1 <= B.bx0 || B.bx1 <= A.bx0 || A.by1 <= B.by0 || B.by1 <= A.by0) return 0.0;

  if (A.circle && B.circle) {
    double dx = A.cx - B.cx, dy = A.cy - B.cy;
    double dist2 = dx * dx + dy * dy;
    double rsum = A.rad + B.rad;
    if (dist2 >= rsum * rsum) return 0.0;
    double dist = std::sqrt(dist2);
    double d = rsum - dist;
    if (mtv_x) {
      if (dist > 1e-9) { *mtv_x = (dx / dist) * d; *mtv_y = (dy / dist) * d; }
      else { *mtv_x = d; *mtv_y = 0.0; }
    }
    return d;
  }

  if (A.circle || B.circle) {
    const WorldConvex& C = A.circle ? A : B;
    const WorldConvex& P = A.circle ? B : A;
    const double sign = A.circle ? 1.0 : -1.0; // hướng đẩy A ra khỏi B
    double min_d = 1e300, bnx = 0.0, bny = 0.0;
    const int np = P.nv;
    for (int k = 0; k < np; ++k) {
      double ux = P.ux[k], uy = P.uy[k];
      double d = (P.sup[k] + C.rad) - (C.cx * ux + C.cy * uy);
      if (d <= 0.0) return 0.0;
      if (d < min_d) { min_d = d; bnx = sign * ux; bny = sign * uy; }
    }
    // Trục từ đỉnh gần nhất của P tới tâm C
    int near_k = 0;
    double near_d2 = 1e300;
    for (int k = 0; k < np; ++k) {
      double dx = C.cx - P.x[k], dy = C.cy - P.y[k];
      double d2 = dx * dx + dy * dy;
      if (d2 < near_d2) { near_d2 = d2; near_k = k; }
    }
    if (near_d2 > 1e-18) {
      double inv = 1.0 / std::sqrt(near_d2);
      double ux = (C.cx - P.x[near_k]) * inv, uy = (C.cy - P.y[near_k]) * inv;
      double max_p = P.x[0] * ux + P.y[0] * uy;
      for (int m = 1; m < np; ++m) {
        double v = P.x[m] * ux + P.y[m] * uy;
        if (v > max_p) max_p = v;
      }
      double d = (max_p + C.rad) - (C.cx * ux + C.cy * uy);
      if (d <= 0.0) return 0.0;
      if (d < min_d) { min_d = d; bnx = sign * ux; bny = sign * uy; }
    }
    if (mtv_x) { *mtv_x = bnx * min_d; *mtv_y = bny * min_d; }
    return min_d;
  }

  double min_d = 1e300, bnx = 0.0, bny = 0.0;
  const int na = A.nv, nb = B.nv;
  for (int k = 0; k < na; ++k) {
    const double ux = A.ux[k], uy = A.uy[k];
    double min_b = B.x[0] * ux + B.y[0] * uy;
    for (int m = 1; m < nb; ++m) {
      double v = B.x[m] * ux + B.y[m] * uy;
      if (v < min_b) min_b = v;
    }
    double d = A.sup[k] - min_b;
    if (d <= 0.0) return 0.0;
    if (d < min_d) { min_d = d; bnx = -ux; bny = -uy; }
  }
  for (int k = 0; k < nb; ++k) {
    const double ux = B.ux[k], uy = B.uy[k];
    double min_a = A.x[0] * ux + A.y[0] * uy;
    for (int m = 1; m < na; ++m) {
      double v = A.x[m] * ux + A.y[m] * uy;
      if (v < min_a) min_a = v;
    }
    double d = B.sup[k] - min_a;
    if (d <= 0.0) return 0.0;
    if (d < min_d) { min_d = d; bnx = ux; bny = uy; }
  }
  if (mtv_x) { *mtv_x = bnx * min_d; *mtv_y = bny * min_d; }
  return min_d;
}

// Tổng năng lượng SAT giữa 2 mảnh (bất biến theo số mảnh lồi phân rã, khớp đơn vị diện tích mm^2 + bowl bậc 2 khi lồng nhau)
static inline double sat_pieces(const WorldConvex* wa, int na, const WorldConvex* wb, int nb,
                                double* dom_mtv_x = nullptr, double* dom_mtv_y = nullptr) {
  double sum_e = 0.0, max_d = 0.0;
  double mx = 0.0, my = 0.0;
  for (int a = 0; a < na; ++a) {
    const WorldConvex& ca = wa[a];
    for (int b = 0; b < nb; ++b) {
      const WorldConvex& cb = wb[b];
      double tx = 0.0, ty = 0.0;
      double d = sat_convex_pair(ca, cb, dom_mtv_x ? &tx : nullptr, dom_mtv_x ? &ty : nullptr);
      if (d > 1e-7) {
        double ow = std::max(0.0, std::min(ca.bx1, cb.bx1) - std::max(ca.bx0, cb.bx0));
        double oh = std::max(0.0, std::min(ca.by1, cb.by1) - std::max(ca.by0, cb.by0));
        double approx_area = std::min(ow * oh, d * std::max(ow, oh));
        sum_e += approx_area + 0.20 * d * d + 0.20 * d;
        if (dom_mtv_x && d > max_d) { max_d = d; mx = tx; my = ty; }
      }
    }
  }
  if (dom_mtv_x) { *dom_mtv_y = my; *dom_mtv_x = mx; }
  return sum_e;
}

// ---------------------------------------------------------------- Clipper2 chính xác (Mức 1 & kiểm chứng cuối Mức 2)
static inline int orient(const Point64& a, const Point64& b, const Point64& c) {
  int64_t v = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  return (v > 0) - (v < 0);
}
static inline bool seg_hit(const Point64& p1, const Point64& p2, const Point64& q1, const Point64& q2) {
  int o1 = orient(p1, p2, q1), o2 = orient(p1, p2, q2), o3 = orient(q1, q2, p1), o4 = orient(q1, q2, p2);
  if (o1 != o2 && o3 != o4) return true;
  auto on = [](const Point64& a, const Point64& b, const Point64& c) {
    return std::min(a.x, b.x) <= c.x && c.x <= std::max(a.x, b.x) &&
           std::min(a.y, b.y) <= c.y && c.y <= std::max(a.y, b.y);
  };
  return (o1 == 0 && on(p1, p2, q1)) || (o2 == 0 && on(p1, p2, q2)) ||
         (o3 == 0 && on(q1, q2, p1)) || (o4 == 0 && on(q1, q2, p2));
}
static inline bool pt_in(const Path64& P, const Point64& q) {
  bool in = false;
  size_t n = P.size();
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const Point64 &a = P[i], &b = P[j];
    if ((a.y > q.y) != (b.y > q.y)) {
      double x = a.x + (double)(q.y - a.y) * (double)(b.x - a.x) / (double)(b.y - a.y);
      if (q.x < x) in = !in;
    }
  }
  return in;
}
static bool collide(const Path64& A, const Path64& B, int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
  static thread_local std::vector<int> ea, eb;
  ea.clear(); eb.clear();
  auto pick = [&](const Path64& P, std::vector<int>& out) {
    size_t n = P.size();
    for (size_t i = 0; i < n; ++i) {
      const Point64 &a = P[i], &b = P[(i + 1) % n];
      if (std::max(a.x, b.x) < x0 || std::min(a.x, b.x) > x1 ||
          std::max(a.y, b.y) < y0 || std::min(a.y, b.y) > y1) continue;
      out.push_back((int)i);
    }
  };
  pick(A, ea); pick(B, eb);
  size_t na = A.size(), nb = B.size();
  for (int i : ea) {
    const Point64 &p1 = A[i], &p2 = A[(i + 1) % na];
    int64_t ax0 = std::min(p1.x, p2.x), ax1 = std::max(p1.x, p2.x);
    int64_t ay0 = std::min(p1.y, p2.y), ay1 = std::max(p1.y, p2.y);
    for (int j : eb) {
      const Point64 &q1 = B[j], &q2 = B[(j + 1) % nb];
      if (std::max(q1.x, q2.x) < ax0 || std::min(q1.x, q2.x) > ax1 ||
          std::max(q1.y, q2.y) < ay0 || std::min(q1.y, q2.y) > ay1) continue;
      if (seg_hit(p1, p2, q1, q2)) return true;
    }
  }
  return pt_in(B, A[0]) || pt_in(A, B[0]);
}

static inline bool aabb(const Piece& a, const Piece& b) {
  return !(a.bx1 <= b.bx0 || b.bx1 <= a.bx0 || a.by1 <= b.by0 || b.by1 <= a.by0);
}

static double overlap_paths(const Path64& a, const Path64& b) {
  Paths64 sa{a}, sb{b};
  Paths64 r = Intersect(sa, sb, FillRule::NonZero);
  double A = std::fabs(Area(r)) / (SCALE * SCALE);
  return A < OV_EPS ? 0.0 : A;
}

static double ov_pp_clipper(const Piece& a, const Piece& b) {
  if (FAST_COLLIDE) {
    int64_t x0 = (int64_t)std::floor(std::max(a.bx0, b.bx0) * SCALE) - 1;
    int64_t x1 = (int64_t)std::ceil(std::min(a.bx1, b.bx1) * SCALE) + 1;
    int64_t y0 = (int64_t)std::floor(std::max(a.by0, b.by0) * SCALE) - 1;
    int64_t y1 = (int64_t)std::ceil(std::min(a.by1, b.by1) * SCALE) + 1;
    if (!collide(a.off, b.off, x0, y0, x1, y1)) return 0.0;
  }
  return overlap_paths(a.off, b.off);
}

static double oob(const Problem& pb, const Piece& p, double Lx) {
  return std::max(0.0, EDGE - p.rx0) + std::max(0.0, p.rx1 - (Lx - EDGE)) +
         std::max(0.0, EDGE - p.ry0) + std::max(0.0, p.ry1 - (pb.W - EDGE));
}

static double zone_overlap(const Problem& pb, const Piece& p) {
  if (pb.zones.empty()) return 0.0;
  double s = 0;
  for (size_t z = 0; z < pb.zones.size(); ++z) {
    const double* b = &pb.zb[4 * z];
    if (p.bx1 <= b[0] || b[2] <= p.bx0 || p.by1 <= b[1] || b[3] <= p.by0) continue;
    s += overlap_paths(p.off, pb.zones[z]);
  }
  return s;
}

// Tính tổng diện tích giao Clipper2 chính xác (mm^2) trên một bố cục — chỉ gọi ở mốc đầu/cuối lát (tốn < 1 ms)
static double exact_clipper_overlap_mm2(const Problem& pb, double Lx, std::vector<Piece> pcs) {
  int n = (int)pcs.size();
  for (int i = 0; i < n; ++i) {
    build_piece(pb, pcs[i], nullptr);
    if (pcs[i].off.empty()) build_path64_only(pb, pcs[i]);
  }
  double total = 0.0;
  for (int i = 0; i < n; ++i) {
    double ob = oob(pb, pcs[i], Lx);
    if (ob > 0) total += std::sqrt(pb.types[pcs[i].type].area) * ob;
    total += zone_overlap(pb, pcs[i]);
    for (int j = i + 1; j < n; ++j) {
      if (aabb(pcs[i], pcs[j])) total += ov_pp_clipper(pcs[i], pcs[j]);
    }
  }
  return total;
}

// ---------------------------------------------------------------- Uniform Spatial Grid
struct CellBox { int x0 = 0, y0 = 0, x1 = -1, y1 = -1; };

struct SpatialGrid {
  double cell = 180.0, inv_cell = 1.0 / 180.0;
  int gx = 1, gy = 1;
  std::vector<std::vector<int>> cells;
  std::vector<CellBox> pbox;

  void init(double Lx, double W, double cell_sz, int n_pieces) {
    cell = std::max(40.0, cell_sz);
    inv_cell = 1.0 / cell;
    gx = std::max(1, (int)std::ceil(Lx * inv_cell) + 2);
    gy = std::max(1, (int)std::ceil(W * inv_cell) + 2);
    cells.assign(gx * gy, {});
    for (auto& c : cells) c.reserve(12);
    pbox.assign(n_pieces, CellBox{});
  }

  inline CellBox box_of(const Piece& p) const {
    int x0 = std::clamp((int)std::floor(p.bx0 * inv_cell), 0, gx - 1);
    int x1 = std::clamp((int)std::floor(p.bx1 * inv_cell), 0, gx - 1);
    int y0 = std::clamp((int)std::floor(p.by0 * inv_cell), 0, gy - 1);
    int y1 = std::clamp((int)std::floor(p.by1 * inv_cell), 0, gy - 1);
    return {x0, y0, x1, y1};
  }

  void insert(int i, const Piece& p) {
    if (i >= (int)pbox.size()) pbox.resize(i + 1);
    CellBox cb = box_of(p);
    pbox[i] = cb;
    for (int y = cb.y0; y <= cb.y1; ++y) {
      int row = y * gx;
      for (int x = cb.x0; x <= cb.x1; ++x) cells[row + x].push_back(i);
    }
  }

  void remove(int i) {
    const CellBox cb = pbox[i];
    if (cb.x1 < cb.x0) return;
    for (int y = cb.y0; y <= cb.y1; ++y) {
      int row = y * gx;
      for (int x = cb.x0; x <= cb.x1; ++x) {
        auto& v = cells[row + x];
        for (size_t k = 0; k < v.size(); ++k) {
          if (v[k] == i) { v[k] = v.back(); v.pop_back(); break; }
        }
      }
    }
    pbox[i] = CellBox{};
  }

  void move(int i, const Piece& new_p) {
    remove(i);
    insert(i, new_p);
  }
};

// ---------------------------------------------------------------- trạng thái GLS của một luồng
struct State {
  const Problem* pb = nullptr;
  double Lx = 0;
  std::vector<Piece> pcs;
  std::vector<WorldConvex> wpool;                // buffer phẳng chứa WorldConvex của mọi mảnh (0 heap alloc khi lặp!)
  std::vector<double> pen;
  std::vector<double> lam;

  int w_n = 0;
  std::vector<float> w_flat;
  std::vector<uint8_t> w_act_flag;
  std::vector<std::pair<int, int>> w_act_list;
  std::unordered_map<uint64_t, double> w_map;

  bool grid_ready = false;
  SpatialGrid grid;
  mutable std::vector<uint32_t> seen;
  mutable uint32_t stamp = 1;

  void rebuild_wpool() {
    if (!USE_SAT || !pb) return;
    int total_c = 0;
    for (auto& p : pcs) {
      p.c_beg = total_c;
      p.c_cnt = (int)pb->types[p.type].cparts.size();
      total_c += p.c_cnt;
    }
    wpool.resize(std::max(1, total_c));
    for (auto& p : pcs) {
      build_piece(*pb, p, &wpool[p.c_beg]);
    }
  }

  void rebuild_geom_and_grid() {
    int n = (int)pcs.size();
    rebuild_wpool();
    if (!USE_SAT && pb) {
      for (auto& p : pcs) build_piece(*pb, p, nullptr);
    }
    if ((int)seen.size() < n + 8) seen.assign(std::max(n + 8, 64), 0);
    if (USE_GRID && pb) {
      double csz = GRID_CELL > 0 ? GRID_CELL : pb->default_cell;
      grid.init(Lx, pb->W, csz, n);
      for (int i = 0; i < n; ++i) grid.insert(i, pcs[i]);
      grid_ready = true;
    } else {
      grid_ready = false;
    }
  }

  void init_structures() {
    int n = (int)pcs.size();
    if (n <= 1600) {
      w_n = n;
      w_flat.assign(n * n, 1.0f);
      w_act_flag.assign(n * n, 0);
      w_act_list.clear();
      w_map.clear();
    } else {
      w_n = 0;
      w_flat.clear();
      w_act_flag.clear();
      w_act_list.clear();
      w_map.clear();
    }
    seen.assign(std::max(n + 8, 64), 0);
    stamp = 1;
    rebuild_geom_and_grid();
  }

  // Tăng trọng số GLS toàn cục kiểu Sparrow khi kẹt ở cực trị địa phương:
  // suy giảm nhẹ các cặp cũ rồi tăng đồng loạt mọi cặp đang chồng lấn theo tỷ lệ mức chồng nặng nhất
  void sparrow_weight_update(const std::vector<int>& over) {
    decay_weights(DECAY_FACTOR);
    if (over.empty()) return;
    static thread_local std::vector<std::pair<std::pair<int, int>, double>> active_ov;
    active_ov.clear();
    double max_o = 0.0;
    if (grid_ready) {
      for (int i : over) {
        uint32_t st = next_stamp();
        const CellBox& cb = grid.pbox[i];
        for (int y = cb.y0; y <= cb.y1; ++y) {
          int row = y * grid.gx;
          for (int x = cb.x0; x <= cb.x1; ++x) {
            for (int j : grid.cells[row + x]) {
              if (j <= i || seen[j] == st) continue;
              seen[j] = st;
              double o = pair_overlap_idx(i, j);
              if (o > 0) {
                active_ov.push_back({{i, j}, o});
                if (o > max_o) max_o = o;
              }
            }
          }
        }
      }
    } else {
      int n = (int)pcs.size();
      for (int i : over) {
        for (int j = i + 1; j < n; ++j) {
          double o = pair_overlap_idx(i, j);
          if (o > 0) {
            active_ov.push_back({{i, j}, o});
            if (o > max_o) max_o = o;
          }
        }
      }
    }
    if (max_o <= 0.0) return;
    for (const auto& item : active_ov) {
      double ratio = item.second / max_o;
      bump(item.first.first, item.first.second, 0.85 * std::max(0.20, ratio));
    }
  }

  // Append 1 mảnh mới vào cuối pcs + wpool + grid (dùng trong insert_set)
  void append_piece(Piece p, const WorldConvex* wc) {
    int i = (int)pcs.size();
    if (USE_SAT) {
      p.c_beg = (int)wpool.size();
      p.c_cnt = (int)pb->types[p.type].cparts.size();
      for (int k = 0; k < p.c_cnt; ++k) wpool.push_back(wc[k]);
    }
    pcs.push_back(std::move(p));
    if (grid_ready) grid.insert(i, pcs[i]);
    if ((int)seen.size() < (int)pcs.size() + 4) seen.resize(pcs.size() + 32, 0);
  }

  inline uint32_t next_stamp() const {
    if (++stamp == 0) {
      std::fill(seen.begin(), seen.end(), 0);
      stamp = 1;
    }
    return stamp;
  }

  inline double wij(int i, int j) const {
    if (w_n > 0 && i < w_n && j < w_n) return (double)w_flat[i * w_n + j];
    uint64_t k = i < j ? ((uint64_t)i << 32 | (uint32_t)j) : ((uint64_t)j << 32 | (uint32_t)i);
    auto it = w_map.find(k);
    return it == w_map.end() ? 1.0 : it->second;
  }

  inline void bump(int i, int j, double add) {
    if (w_n > 0 && i < w_n && j < w_n) {
      int a = std::min(i, j), b = std::max(i, j);
      int idx = a * w_n + b;
      float nw = std::min(80.0f, w_flat[idx] + (float)add);
      w_flat[idx] = w_flat[b * w_n + a] = nw;
      if (!w_act_flag[idx]) {
        w_act_flag[idx] = 1;
        w_act_list.emplace_back(a, b);
      }
      return;
    }
    uint64_t k = i < j ? ((uint64_t)i << 32 | (uint32_t)j) : ((uint64_t)j << 32 | (uint32_t)i);
    auto it = w_map.find(k);
    if (it == w_map.end()) w_map[k] = 1.0 + add;
    else it->second = std::min(80.0, it->second + add);
  }

  void decay_weights(double factor) {
    if (factor >= 0.9999) return;
    if (w_n > 0) {
      size_t k = 0;
      while (k < w_act_list.size()) {
        int a = w_act_list[k].first, b = w_act_list[k].second;
        int idx = a * w_n + b;
        float nw = 1.0f + (w_flat[idx] - 1.0f) * (float)factor;
        if (nw <= 1.015f) {
          w_flat[idx] = w_flat[b * w_n + a] = 1.0f;
          w_act_flag[idx] = 0;
          w_act_list[k] = w_act_list.back();
          w_act_list.pop_back();
        } else {
          w_flat[idx] = w_flat[b * w_n + a] = nw;
          ++k;
        }
      }
      return;
    }
    for (auto it = w_map.begin(); it != w_map.end(); ) {
      double nw = 1.0 + (it->second - 1.0) * factor;
      if (nw <= 1.015) it = w_map.erase(it);
      else { it->second = nw; ++it; }
    }
  }

  inline double pair_overlap_cand(const Piece& cand, const WorldConvex* cand_wc, int j) const {
    if (!aabb(cand, pcs[j])) return 0.0;
    if (USE_SAT) {
      int nc = (int)pb->types[cand.type].cparts.size();
      return sat_pieces(cand_wc, nc, &wpool[pcs[j].c_beg], pcs[j].c_cnt);
    }
    return ov_pp_clipper(cand, pcs[j]);
  }

  inline double pair_overlap_idx(int i, int j, double* mtv_x = nullptr, double* mtv_y = nullptr) const {
    if (!aabb(pcs[i], pcs[j])) return 0.0;
    if (USE_SAT) {
      return sat_pieces(&wpool[pcs[i].c_beg], pcs[i].c_cnt, &wpool[pcs[j].c_beg], pcs[j].c_cnt, mtv_x, mtv_y);
    }
    if (mtv_x) {
      double dx = pcs[i].p.x - pcs[j].p.x, dy = pcs[i].p.y - pcs[j].p.y;
      double L = std::hypot(dx, dy);
      *mtv_x = L > 1e-9 ? dx / L : 1.0;
      *mtv_y = L > 1e-9 ? dy / L : 0.0;
    }
    return ov_pp_clipper(pcs[i], pcs[j]);
  }

  double energy_of(int i, const Piece& cand, const WorldConvex* cand_wc, int skip = -1, double bound = 1e300) const {
    double ob = oob(*pb, cand, Lx);
    double e = (ob > 0 ? lam[i] * ob : 0.0) + 4.0 * zone_overlap(*pb, cand);
    if (e >= bound) return e;
    if (grid_ready) {
      uint32_t st = next_stamp();
      CellBox cb = grid.box_of(cand);
      for (int y = cb.y0; y <= cb.y1; ++y) {
        int row = y * grid.gx;
        for (int x = cb.x0; x <= cb.x1; ++x) {
          for (int j : grid.cells[row + x]) {
            if (j == i || j == skip || seen[j] == st) continue;
            seen[j] = st;
            double o = pair_overlap_cand(cand, cand_wc, j);
            if (o > 0) {
              e += wij(i, j) * o;
              if (e >= bound) return e;
            }
          }
        }
      }
      return e;
    }
    for (int j = 0; j < (int)pcs.size(); ++j) {
      if (j == i || j == skip) continue;
      double o = pair_overlap_cand(cand, cand_wc, j);
      if (o > 0) { e += wij(i, j) * o; if (e >= bound) return e; }
    }
    return e;
  }

  void recompute_all() {
    int n = (int)pcs.size();
    if ((USE_GRID && !grid_ready) || (grid_ready && (int)grid.pbox.size() != n) ||
        (USE_SAT && wpool.empty() && n > 0)) {
      if (w_n == n || (n > 1600 && !w_map.empty())) rebuild_geom_and_grid();
      else init_structures();
    }
    pen.assign(n, 0.0);
    for (int i = 0; i < n; ++i) pen[i] = lam[i] * oob(*pb, pcs[i], Lx) + zone_overlap(*pb, pcs[i]);
    if (grid_ready) {
      for (int i = 0; i < n; ++i) {
        uint32_t st = next_stamp();
        const CellBox& cb = grid.pbox[i];
        for (int y = cb.y0; y <= cb.y1; ++y) {
          int row = y * grid.gx;
          for (int x = cb.x0; x <= cb.x1; ++x) {
            for (int j : grid.cells[row + x]) {
              if (j <= i || seen[j] == st) continue;
              seen[j] = st;
              double o = pair_overlap_idx(i, j);
              if (o > 0) { pen[i] += o; pen[j] += o; }
            }
          }
        }
      }
      return;
    }
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) {
        double o = pair_overlap_idx(i, j);
        if (o > 0) { pen[i] += o; pen[j] += o; }
      }
  }

  void apply(int i, const Piece& cand, const WorldConvex* cand_wc) {
    if (grid_ready) {
      // 1. Trừ chồng lấn cũ ở các ô cũ
      {
        uint32_t st = next_stamp();
        const CellBox cb = grid.pbox[i];
        for (int y = cb.y0; y <= cb.y1; ++y) {
          int row = y * grid.gx;
          for (int x = cb.x0; x <= cb.x1; ++x) {
            for (int j : grid.cells[row + x]) {
              if (j == i || seen[j] == st) continue;
              seen[j] = st;
              double o = pair_overlap_idx(i, j);
              if (o > 0) {
                pen[j] -= o;
                if (pen[j] < 1e-10) pen[j] = 0.0;
              }
            }
          }
        }
      }
      // 2. Ghi đè tư thế mới + WorldConvex trong wpool + di chuyển trên lưới
      int c_beg = pcs[i].c_beg, c_cnt = pcs[i].c_cnt;
      pcs[i] = cand;
      pcs[i].c_beg = c_beg;
      pcs[i].c_cnt = c_cnt;
      if (USE_SAT && cand_wc) {
        for (int k = 0; k < c_cnt; ++k) wpool[c_beg + k] = cand_wc[k];
      }
      grid.move(i, pcs[i]);
      pen[i] = lam[i] * oob(*pb, pcs[i], Lx) + zone_overlap(*pb, pcs[i]);
      // 3. Cộng chồng lấn mới ở các ô mới
      {
        uint32_t st = next_stamp();
        const CellBox cb = grid.pbox[i];
        for (int y = cb.y0; y <= cb.y1; ++y) {
          int row = y * grid.gx;
          for (int x = cb.x0; x <= cb.x1; ++x) {
            for (int j : grid.cells[row + x]) {
              if (j == i || seen[j] == st) continue;
              seen[j] = st;
              double o = pair_overlap_idx(i, j);
              if (o > 0) { pen[j] += o; pen[i] += o; }
            }
          }
        }
      }
      if (pen[i] < 1e-10) pen[i] = 0.0;
      return;
    }

    int n = (int)pcs.size();
    for (int j = 0; j < n; ++j) {
      if (j == i) continue;
      double o = pair_overlap_idx(i, j);
      if (o > 0) pen[j] -= o;
    }
    int c_beg = pcs[i].c_beg, c_cnt = pcs[i].c_cnt;
    pcs[i] = cand;
    pcs[i].c_beg = c_beg; pcs[i].c_cnt = c_cnt;
    if (USE_SAT && cand_wc) {
      for (int k = 0; k < c_cnt; ++k) wpool[c_beg + k] = cand_wc[k];
    }
    pen[i] = lam[i] * oob(*pb, pcs[i], Lx) + zone_overlap(*pb, pcs[i]);
    for (int j = 0; j < n; ++j) {
      if (j == i) continue;
      double o = pair_overlap_idx(i, j);
      if (o > 0) { pen[j] += o; pen[i] += o; }
    }
    for (int j = 0; j < n; ++j) if (pen[j] < 1e-10) pen[j] = 0.0;
  }

  // Cổng kiểm chứng cuối cùng: tính KHOẢNG CÁCH EUCLID CHÍNH XÁC FLOAT64 trên đỉnh mảnh thật
  // (khớp 100% toán học với src/checker.py mode="safe", yêu cầu min_gap >= gap + 2.5e-4 > 1.0001 mm,
  // loại bỏ hoàn toàn hiện tượng gai góc nhọn Miter từ chối nhầm nghiệm đã hợp lệ!).
  bool feasible_exact(int* bad_i = nullptr, int* bad_j = nullptr) const {
    const int n = (int)pcs.size();
    const double need = pb->gap + 2.5e-4;
    const double need2 = need * need;
    const double edge_eps = 1e-5;

    struct ExactShape {
      bool circle = false;
      double cx = 0, cy = 0, r = 0;
      double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
      std::vector<Pt2> v;
    };
    std::vector<ExactShape> sh(n);

    for (int i = 0; i < n; ++i) {
      const Type& t = pb->types[pcs[i].type];
      ExactShape& s_i = sh[i];
      if (t.circle) {
        s_i.circle = true;
        s_i.cx = pcs[i].p.x; s_i.cy = pcs[i].p.y; s_i.r = t.radius;
        s_i.x0 = s_i.cx - s_i.r; s_i.x1 = s_i.cx + s_i.r;
        s_i.y0 = s_i.cy - s_i.r; s_i.y1 = s_i.cy + s_i.r;
      } else {
        const double c = std::cos(pcs[i].p.th), s = std::sin(pcs[i].p.th);
        const double tx = pcs[i].p.x - (c * t.c0x - s * t.c0y);
        const double ty = pcs[i].p.y - (s * t.c0x + c * t.c0y);
        const size_t m = t.vx.size();
        s_i.v.resize(m);
        for (size_t k = 0; k < m; ++k) {
          const double ox = t.vx[k] + t.c0x, oy = t.vy[k] + t.c0y;
          const double wx = c * ox - s * oy + tx;
          const double wy = s * ox + c * oy + ty;
          s_i.v[k] = {wx, wy};
          s_i.x0 = std::min(s_i.x0, wx); s_i.x1 = std::max(s_i.x1, wx);
          s_i.y0 = std::min(s_i.y0, wy); s_i.y1 = std::max(s_i.y1, wy);
        }
      }
      if (s_i.x0 < edge_eps || s_i.y0 < edge_eps || s_i.x1 > Lx - edge_eps || s_i.y1 > pb->W - edge_eps) {
        if (bad_i) { *bad_i = i; *bad_j = -1; }
        return false;
      }
      if (!pb->zones.empty()) {
        Piece tmp = pcs[i];
        build_path64_only(*pb, tmp);
        if (zone_overlap(*pb, tmp) > 0) {
          if (bad_i) { *bad_i = i; *bad_j = -1; }
          return false;
        }
      }
    }

    auto pt_seg_d2 = [](const Pt2& p, const Pt2& a, const Pt2& b) -> double {
      double abx = b.x - a.x, aby = b.y - a.y;
      double apx = p.x - a.x, apy = p.y - a.y;
      double den = abx * abx + aby * aby;
      double t = den > 1e-24 ? std::clamp((apx * abx + apy * aby) / den, 0.0, 1.0) : 0.0;
      double dx = apx - t * abx, dy = apy - t * aby;
      return dx * dx + dy * dy;
    };
    auto pt_in_poly = [](const Pt2& q, const std::vector<Pt2>& V) -> bool {
      bool in = false;
      size_t m = V.size();
      for (size_t i = 0, j = m - 1; i < m; j = i++) {
        if ((V[i].y > q.y) != (V[j].y > q.y)) {
          double x = V[i].x + (q.y - V[i].y) * (V[j].x - V[i].x) / (V[j].y - V[i].y);
          if (q.x < x) in = !in;
        }
      }
      return in;
    };
    auto on_seg_f = [](const Pt2& a, const Pt2& b, const Pt2& p) -> bool {
      return std::min(a.x, b.x) - 1e-12 <= p.x && p.x <= std::max(a.x, b.x) + 1e-12 &&
             std::min(a.y, b.y) - 1e-12 <= p.y && p.y <= std::max(a.y, b.y) + 1e-12;
    };
    auto segs_hit_f = [&](const Pt2& a1, const Pt2& b1, const Pt2& a2, const Pt2& b2) -> bool {
      double d1 = cross2(a1, b1, a2), d2 = cross2(a1, b1, b2);
      double d3 = cross2(a2, b2, a1), d4 = cross2(a2, b2, b1);
      if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
      if (std::fabs(d1) <= 1e-12 && on_seg_f(a1, b1, a2)) return true;
      if (std::fabs(d2) <= 1e-12 && on_seg_f(a1, b1, b2)) return true;
      if (std::fabs(d3) <= 1e-12 && on_seg_f(a2, b2, a1)) return true;
      if (std::fabs(d4) <= 1e-12 && on_seg_f(a2, b2, b1)) return true;
      return false;
    };

    for (int i = 0; i < n; ++i) {
      const ExactShape& A = sh[i];
      for (int j = i + 1; j < n; ++j) {
        const ExactShape& B = sh[j];
        if (A.x1 + need <= B.x0 || B.x1 + need <= A.x0 || A.y1 + need <= B.y0 || B.y1 + need <= A.y0) continue;
        bool ok_pair = true;
        if (A.circle && B.circle) {
          ok_pair = (std::hypot(A.cx - B.cx, A.cy - B.cy) - A.r - B.r >= need);
        } else if (A.circle || B.circle) {
          const ExactShape& C = A.circle ? A : B;
          const ExactShape& P = A.circle ? B : A;
          if (pt_in_poly({C.cx, C.cy}, P.v)) {
            ok_pair = false;
          } else {
            double req2 = (C.r + need) * (C.r + need);
            size_t m = P.v.size();
            for (size_t k = 0; k < m; ++k) {
              if (pt_seg_d2({C.cx, C.cy}, P.v[k], P.v[(k + 1) % m]) < req2) { ok_pair = false; break; }
            }
          }
        } else {
          if (pt_in_poly(A.v[0], B.v) || pt_in_poly(B.v[0], A.v)) {
            ok_pair = false;
          } else {
            size_t ma = A.v.size(), mb = B.v.size();
            for (size_t ka = 0; ka < ma && ok_pair; ++ka) {
              const Pt2 &a1 = A.v[ka], &a2 = A.v[(ka + 1) % ma];
              double ax0 = std::min(a1.x, a2.x) - need, ax1 = std::max(a1.x, a2.x) + need;
              double ay0 = std::min(a1.y, a2.y) - need, ay1 = std::max(a1.y, a2.y) + need;
              for (size_t kb = 0; kb < mb; ++kb) {
                const Pt2 &b1 = B.v[kb], &b2 = B.v[(kb + 1) % mb];
                if (std::max(b1.x, b2.x) < ax0 || std::min(b1.x, b2.x) > ax1 ||
                    std::max(b1.y, b2.y) < ay0 || std::min(b1.y, b2.y) > ay1) continue;
                if (segs_hit_f(a1, a2, b1, b2) || pt_seg_d2(a1, b1, b2) < need2 || pt_seg_d2(b1, a1, a2) < need2) {
                  ok_pair = false;
                  break;
                }
              }
            }
          }
        }
        if (!ok_pair) {
          if (bad_i) { *bad_i = i; *bad_j = j; }
          return false;
        }
      }
    }
    return true;
  }
};

// ---------------------------------------------------------------- đọc đề + dựng phân rã lồi
static Problem load_problem(const json& J) {
  Problem pb;
  pb.L = J.at("L").get<double>();
  pb.W = J.at("W").get<double>();
  pb.gap = J.value("gap", 1.0);
  pb.zone_gap = J.value("zone_gap", 0.0);
  pb.d = pb.gap / 2.0 + 0.0005 + SAFETY;
  double sum_diag = 0;
  int cnt_diag = 0;
  pb.max_cparts = 1;

  for (const auto& p : J.at("pieces")) {
    Type t;
    t.id = p.at("id").get<std::string>();
    t.qty = p.at("quantity").get<int>();
    if (p.contains("allowed_angles") && !p["allowed_angles"].is_null()) {
      t.free_rot = false;
      for (const auto& a : p["allowed_angles"]) t.allowed.push_back(a.get<double>() * K_PI / 180.0);
    }
    PathD src;
    if (p.contains("radius")) {
      t.circle = true;
      t.radius = p["radius"].get<double>();
      t.area = K_PI * t.radius * t.radius;
      t.diag = 2.0 * t.radius;
      const int N = 64;
      double R = (t.radius + pb.d) / std::cos(K_PI / N);
      for (int k = 0; k < N; ++k) {
        t.ox.push_back(R * std::cos(2 * K_PI * k / N));
        t.oy.push_back(R * std::sin(2 * K_PI * k / N));
      }
      ConvexLocal cl;
      cl.nv = 1; cl.circle = true; cl.rad = t.radius + pb.d + SAT_EXTRA;
      t.cparts_coarse.push_back(cl);
      t.cparts_tight.push_back(cl);
      t.cparts = t.cparts_coarse;
      t.free_rot = true; t.allowed.clear();
    } else {
      const auto& V = p.at("vertices");
      double sx = 0, sy = 0;
      for (const auto& v : V) { sx += v[0].get<double>(); sy += v[1].get<double>(); }
      t.c0x = sx / V.size(); t.c0y = sy / V.size();
      double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
      std::vector<Pt2> real_pts;
      real_pts.reserve(V.size());
      for (const auto& v : V) {
        double vx = v[0].get<double>() - t.c0x, vy = v[1].get<double>() - t.c0y;
        t.vx.push_back(vx); t.vy.push_back(vy);
        real_pts.push_back({vx, vy});
        x0 = std::min(x0, vx); x1 = std::max(x1, vx);
        y0 = std::min(y0, vy); y1 = std::max(y1, vy);
        src.push_back(PointD(vx, vy));
      }
      auto hull = convex_hull(real_pts);
      for (const auto& hp : hull) { t.hx.push_back(hp.x); t.hy.push_back(hp.y); }

      t.diag = std::hypot(x1 - x0, y1 - y0);
      double a = Area(src);
      t.area = std::fabs(a);
      if (a < 0) std::reverse(src.begin(), src.end());

      auto outer = [](const PathsD& P) {
        size_t b = 0; double ba = -1;
        for (size_t k = 0; k < P.size(); ++k) {
          double aa = std::fabs(Area(P[k]));
          if (aa > ba) { ba = aa; b = k; }
        }
        return P[b];
      };
      // Đa giác nới cho Clipper2 & SAT: dùng JoinType::Round (đúng khoảng cách Euclid, bỏ hoàn toàn gai nhọn Miter ở góc áo/cổ!)
      const JoinType jt = USE_SAT ? JoinType::Round : JoinType::Miter;
      PathsD off = InflatePaths(PathsD{src}, pb.d, jt, EndType::Polygon, 2.0, 6);
      PathD ref = outer(off), use = ref;
      const double gate_e = USE_SAT ? std::min(SIMPLIFY_E, 0.02) : SIMPLIFY_E;
      for (double e = gate_e; e > 0.004; e *= 0.5) {
        PathD big = outer(InflatePaths(PathsD{src}, pb.d + e, jt, EndType::Polygon, 2.0, 6));
        PathD sp = SimplifyPath(big, e, true);
        if (sp.size() < 3) continue;
        double miss = std::fabs(Area(Difference(PathsD{ref}, PathsD{sp}, FillRule::NonZero, 6)));
        if (miss < 1e-9 && sp.size() < use.size()) { use = sp; break; }
      }
      for (const auto& q : use) { t.ox.push_back(q.x); t.oy.push_back(q.y); }

      auto build_cparts_with_tol = [&](double max_tol) {
        PathD sat_ref = outer(InflatePaths(PathsD{src}, pb.d + SAT_EXTRA, jt, EndType::Polygon, 2.0, 6));
        PathD sat_use = sat_ref;
        for (double e = max_tol; e > 0.01; e *= 0.5) {
          PathD big = outer(InflatePaths(PathsD{src}, pb.d + SAT_EXTRA + e, jt, EndType::Polygon, 2.0, 6));
          PathD sp = SimplifyPath(big, e, true);
          if (sp.size() < 3) continue;
          double miss = std::fabs(Area(Difference(PathsD{sat_ref}, PathsD{sp}, FillRule::NonZero, 6)));
          if (miss < 1e-9 && sp.size() <= sat_use.size()) { sat_use = sp; break; }
        }
        std::vector<Pt2> poly_pts;
        poly_pts.reserve(sat_use.size());
        for (const auto& q : sat_use) poly_pts.push_back({q.x, q.y});
        auto res_cp = decompose_convex(poly_pts);
        if (res_cp.empty()) res_cp = decompose_convex(convex_hull(poly_pts));
        return res_cp;
      };

      // Tầng hình học Thô (~100k steps/s) và Tầng hình học Sát biên (e = 0.055 mm, đệm +0.035 mm ngoài cổng Clipper2 để đẩy xuyên qua ngưỡng 0!)
      t.cparts_coarse = build_cparts_with_tol(std::max(SIMPLIFY_E, 0.55));
      t.cparts_tight = build_cparts_with_tol(std::min(SIMPLIFY_E, 0.055));
      t.cparts = t.cparts_coarse;
    }
    pb.max_cparts = std::max({pb.max_cparts, (int)t.cparts_coarse.size(), (int)t.cparts_tight.size()});
    sum_diag += t.diag * t.qty;
    cnt_diag += t.qty;
    pb.types.push_back(t);
  }
  double avg_diag = cnt_diag > 0 ? sum_diag / cnt_diag : 180.0;
  pb.default_cell = std::clamp(0.85 * avg_diag, 120.0, 260.0);

  if (J.contains("forbidden_zones")) {
    double zd = std::max(0.0, pb.zone_gap - pb.d);
    for (const auto& Z : J["forbidden_zones"]) {
      PathD z;
      for (const auto& v : Z) z.push_back(PointD(v[0].get<double>(), v[1].get<double>()));
      if (Area(z) < 0) std::reverse(z.begin(), z.end());
      PathsD zz = zd > 0 ? InflatePaths(PathsD{z}, zd, JoinType::Miter, EndType::Polygon, 2.0, 6) : PathsD{z};
      Path64 p64;
      double b[4] = {1e18, 1e18, -1e18, -1e18};
      for (const auto& q : zz[0]) {
        p64.emplace_back((int64_t)std::llround(q.x * SCALE), (int64_t)std::llround(q.y * SCALE));
        b[0] = std::min(b[0], q.x); b[1] = std::min(b[1], q.y);
        b[2] = std::max(b[2], q.x); b[3] = std::max(b[3], q.y);
      }
      pb.zones.push_back(p64);
      for (double v : b) pb.zb.push_back(v);
    }
  }
  return pb;
}

// ---------------------------------------------------------------- Khởi tạo & GLS Mức 2
static double rand_angle(const Type& t, std::mt19937_64& rng) {
  if (!t.free_rot) {
    std::uniform_int_distribution<int> u(0, (int)t.allowed.size() - 1);
    return t.allowed[u(rng)];
  }
  std::uniform_int_distribution<int> u(0, 23);
  return u(rng) * K_PI / 12.0;
}

static std::pair<double, double> sample_sparse_pos(const State& S, std::mt19937_64& rng, int samples = 6) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  if (!S.grid_ready) return {U(rng) * S.Lx, U(rng) * S.pb->W};
  int max_cx = std::max(1, std::min(S.grid.gx, (int)std::floor((S.Lx - EDGE) * S.grid.inv_cell) + 1));
  int max_cy = std::max(1, std::min(S.grid.gy, (int)std::floor((S.pb->W - EDGE) * S.grid.inv_cell) + 1));
  std::uniform_int_distribution<int> ux(0, max_cx - 1), uy(0, max_cy - 1);
  int best_cx = 0, best_cy = 0;
  size_t best_cnt = (size_t)-1;
  for (int s = 0; s < samples; ++s) {
    int cx = ux(rng), cy = uy(rng);
    size_t cnt = S.grid.cells[cy * S.grid.gx + cx].size();
    if (cnt < best_cnt) {
      best_cnt = cnt; best_cx = cx; best_cy = cy;
      if (cnt == 0) break;
    }
  }
  double x = std::clamp((best_cx + U(rng)) * S.grid.cell, 0.0, S.Lx);
  double y = std::clamp((best_cy + U(rng)) * S.grid.cell, 0.0, S.pb->W);
  return {x, y};
}

static void insert_set(State& S, int set_id, std::mt19937_64& rng, int tries, double x_from, int anchor_mode = 0) {
  const Problem& pb = *S.pb;
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<std::pair<double, int>> order;
  for (int t = 0; t < (int)pb.types.size(); ++t)
    for (int q = 0; q < pb.types[t].qty; ++q) {
      double jitter = (anchor_mode > 0) ? (0.92 + 0.16 * U(rng)) : 1.0;
      order.push_back({pb.types[t].area * jitter, t});
    }
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

  double minx = S.Lx, maxx = 0;
  for (const auto& p : S.pcs) { minx = std::min(minx, p.rx0); maxx = std::max(maxx, p.rx1); }
  if (USE_GRID && !S.grid_ready) S.init_structures();

  std::vector<WorldConvex> cand_wc(pb.max_cparts + 2), best_wc(pb.max_cparts + 2);

  for (const auto& item : order) {
    int t = item.second;
    Piece best;
    double be = 1e300;
    int i = (int)S.pcs.size();
    S.lam.push_back(std::sqrt(pb.types[t].area));
    int nc = (int)pb.types[t].cparts.size();
    for (int k = 0; k < tries; ++k) {
      Piece c; c.type = t; c.set_id = set_id;
      if (pb.types[t].free_rot && k < 24) c.p.th = k * K_PI / 12.0;
      else c.p.th = rand_angle(pb.types[t], rng);

      int mode = k % 5;
      if (mode <= 1 && S.grid_ready) {
        auto pos = sample_sparse_pos(S, rng, 8);
        c.p.x = pos.first; c.p.y = pos.second;
      } else if (mode == 2) {
        if (anchor_mode == 2) {
          double hi = std::max(20.0, minx + 0.12 * S.Lx);
          c.p.x = U(rng) * std::min(S.Lx, hi);
        } else {
          double x0 = std::max(0.0, std::max(x_from, std::min(maxx - 0.08 * S.Lx, S.Lx - 20.0)));
          c.p.x = x0 + U(rng) * (S.Lx - x0);
        }
        c.p.y = U(rng) * pb.W;
      } else {
        c.p.x = U(rng) * S.Lx;
        c.p.y = U(rng) * pb.W;
      }
      build_piece_clamped(pb, S.Lx, c, cand_wc.data());
      double e = S.energy_of(i, c, cand_wc.data(), -1, be);
      if (e < be) {
        be = e; best = c;
        if (USE_SAT) for (int m = 0; m < nc; ++m) best_wc[m] = cand_wc[m];
      }
      if (be == 0.0) break;
    }
    S.append_piece(best, best_wc.data());
  }
  S.init_structures();
  S.recompute_all();
}

static State build_diverse_thread_state(const Problem& pb, const std::vector<Piece>& base_pcs,
                                        int target_set_id, int tid, int nth, uint64_t seed) {
  State S;
  S.pb = &pb;
  S.Lx = pb.L;
  S.pcs = base_pcs;
  S.lam.reserve(base_pcs.size() + 32);
  for (const auto& p : S.pcs) S.lam.push_back(std::sqrt(pb.types[p.type].area));

  double minx = pb.L, maxx = 0.0;
  for (const auto& p : S.pcs) { minx = std::min(minx, p.rx0); maxx = std::max(maxx, p.rx1); }

  std::mt19937_64 rng(seed * 1315423911ULL + 9973ULL * (uint64_t)(tid + 1));
  std::uniform_real_distribution<double> J(-2.0, 2.0);
  std::vector<WorldConvex> tmp_wc(pb.max_cparts + 2);

  // Khi có >= 8 luồng và bật SAT: dành 4 luồng cuối chạy chiến lược Progressive Squeeze (dải mở rộng L_ext -> co dần về L)
  int n_squeeze = (DIVERSE_INIT && USE_SAT && nth >= 8) ? 4 : 0;
  int n_fixed = nth - n_squeeze;

  if (tid >= n_fixed) {
    int sq_id = tid - n_fixed; // 0..3
    S.Lx = pb.L * (1.022 + 0.014 * sq_id);
    S.init_structures();
    insert_set(S, target_set_id, rng, 460, std::max(0.0, maxx - 120.0), 1);
    return S;
  }

  double alpha = 1.0;
  int anchor_mode = 0;
  if (DIVERSE_INIT && n_fixed > 1 && tid > 0) {
    double frac = (double)tid / (double)(n_fixed - 1);
    alpha = 1.0 - frac * (1.0 - MIN_COMPRESS);
    anchor_mode = (tid % 4 == 2) ? 2 : ((tid % 4 == 3) ? 3 : 1);
  }

  if (alpha < 0.9999) {
    for (auto& p : S.pcs) {
      if (anchor_mode == 2) {
        p.p.x = (pb.L - EDGE) - alpha * (maxx - p.p.x);
      } else if (anchor_mode == 3) {
        double mid_old = 0.5 * (minx + maxx), mid_new = 0.5 * pb.L;
        p.p.x = mid_new + alpha * (p.p.x - mid_old);
      } else {
        p.p.x = EDGE + alpha * (p.p.x - minx);
      }
      p.p.y += J(rng);
      build_piece_clamped(pb, S.Lx, p, tmp_wc.data());
    }
  }

  S.init_structures();
  double new_maxx = 0.0;
  for (const auto& p : S.pcs) new_maxx = std::max(new_maxx, p.rx1);
  insert_set(S, target_set_id, rng, 420, alpha * new_maxx, anchor_mode);
  return S;
}

static void cluster_ruin_recreate(State& S, const std::vector<int>& over, std::mt19937_64& rng,
                                  WorldConvex* cand_wc, WorldConvex* best_wc) {
  if (over.empty()) return;
  const Problem& pb = *S.pb;
  std::uniform_real_distribution<double> U(0.0, 1.0);

  int p0 = over[std::uniform_int_distribution<int>(0, (int)over.size() - 1)(rng)];
  for (int t = 0; t < 2; ++t) {
    int c = over[std::uniform_int_distribution<int>(0, (int)over.size() - 1)(rng)];
    if (S.pen[c] > S.pen[p0]) p0 = c;
  }

  std::vector<int> cluster = {p0};
  if (S.grid_ready) {
    const CellBox cb = S.grid.pbox[p0];
    for (int y = cb.y0; y <= cb.y1 && (int)cluster.size() < 4; ++y) {
      int row = y * S.grid.gx;
      for (int x = cb.x0; x <= cb.x1 && (int)cluster.size() < 4; ++x) {
        for (int j : S.grid.cells[row + x]) {
          if (j != p0 && std::find(cluster.begin(), cluster.end(), j) == cluster.end()) {
            if (S.pair_overlap_idx(p0, j) > 0) cluster.push_back(j);
            if ((int)cluster.size() >= 4) break;
          }
        }
      }
    }
  }

  std::sort(cluster.begin(), cluster.end(), [&](int a, int b) {
    return pb.types[S.pcs[a].type].area > pb.types[S.pcs[b].type].area;
  });

  for (int idx : cluster) {
    const Type& T = pb.types[S.pcs[idx].type];
    const int nc = (int)T.cparts.size();
    Pose old_pose = S.pcs[idx].p;
    Piece best = S.pcs[idx];
    double be = 1e300;
    for (int k = 0; k < 36; ++k) {
      Piece cand = S.pcs[idx];
      cand.p.th = (k == 0) ? old_pose.th : rand_angle(T, rng);
      if (k < 18) {
        cand.p.x = old_pose.x + (U(rng) - 0.5) * 380.0;
        cand.p.y = old_pose.y + (U(rng) - 0.5) * 380.0;
      } else {
        auto pos = sample_sparse_pos(S, rng, 7);
        cand.p.x = pos.first; cand.p.y = pos.second;
      }
      build_piece_clamped(pb, S.Lx, cand, cand_wc);
      double e = S.energy_of(idx, cand, cand_wc, -1, be);
      if (e < be) {
        be = e; best = cand;
        if (USE_SAT) for (int m = 0; m < nc; ++m) best_wc[m] = cand_wc[m];
      }
      if (be == 0.0) break;
    }
    S.apply(idx, best, best_wc);
  }
}

static void refine_fine(const State& S, int i, Piece& best, WorldConvex* best_wc,
                        WorldConvex* cand_wc, double& be) {
  const Problem& pb = *S.pb;
  const Type& T = pb.types[best.type];
  const int nc = (int)T.cparts.size();
  double move_d = std::hypot(best.p.x - S.pcs[i].p.x, best.p.y - S.pcs[i].p.y);
  double step_xy = std::clamp(move_d > 0.2 ? 0.4 * move_d : 4.0, 0.4, 18.0);
  double step_th = 3.0 * K_PI / 180.0;

  for (int lv = 0; lv < 3; ++lv) {
    for (int dir : {+1, -1}) {
      Piece c;
      translate_piece_clamped(pb, S.Lx, best, best_wc, best.p.x + dir * step_xy, best.p.y, c, cand_wc);
      double e = S.energy_of(i, c, cand_wc, -1, be);
      if (e < be - 1e-12) {
        be = e; best = c;
        if (USE_SAT) for (int m = 0; m < nc; ++m) best_wc[m] = cand_wc[m];
        break;
      }
    }
    for (int dir : {+1, -1}) {
      Piece c;
      translate_piece_clamped(pb, S.Lx, best, best_wc, best.p.x, best.p.y + dir * step_xy, c, cand_wc);
      double e = S.energy_of(i, c, cand_wc, -1, be);
      if (e < be - 1e-12) {
        be = e; best = c;
        if (USE_SAT) for (int m = 0; m < nc; ++m) best_wc[m] = cand_wc[m];
        break;
      }
    }
    if (T.free_rot) {
      for (int dir : {+1, -1}) {
        Piece c = best;
        c.p.th += dir * step_th;
        build_piece_clamped(pb, S.Lx, c, cand_wc);
        double e = S.energy_of(i, c, cand_wc, -1, be);
        if (e < be - 1e-12) {
          be = e; best = c;
          if (USE_SAT) for (int m = 0; m < nc; ++m) best_wc[m] = cand_wc[m];
          break;
        }
      }
    }
    if (be == 0.0) break;
    step_xy *= 0.30;
    step_th *= 0.30;
  }
}

// Tìm vector đẩy MTV nhanh cho một ứng viên vừa xoay góc mới để tránh bị kẹt tại chỗ
static inline bool find_cand_mtv(const State& S, int i, const Piece& cand, const WorldConvex* cand_wc,
                                 double& out_mx, double& out_my) {
  out_mx = 0.0; out_my = 0.0;
  if (!USE_SAT || !S.grid_ready) return false;
  const int nc = (int)S.pb->types[cand.type].cparts.size();
  double max_e = 0.0;
  uint32_t st = S.next_stamp();
  CellBox cb = S.grid.box_of(cand);
  for (int y = cb.y0; y <= cb.y1; ++y) {
    int row = y * S.grid.gx;
    for (int x = cb.x0; x <= cb.x1; ++x) {
      for (int j : S.grid.cells[row + x]) {
        if (j == i || S.seen[j] == st) continue;
        S.seen[j] = st;
        if (!aabb(cand, S.pcs[j])) continue;
        double mx = 0.0, my = 0.0;
        double e = sat_pieces(cand_wc, nc, &S.wpool[S.pcs[j].c_beg], S.pcs[j].c_cnt, &mx, &my);
        if (e > max_e) { max_e = e; out_mx = mx; out_my = my; }
      }
    }
  }
  return max_e > 0.0 && (out_mx * out_mx + out_my * out_my) > 1e-12;
}

struct Result {
  bool ok = false;
  std::vector<Piece> pcs, best_pcs;
  long steps = 0;
  double e0 = 0, emin = 1e300;
  int nover_min = 1 << 30;
};

static Result run_gls_state(State& S, double t_end, uint64_t seed, std::atomic<bool>& found,
                            bool keep_best = false, double squeeze_deadline = -1.0) {
  const Problem& pb = *S.pb;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int n = (int)S.pcs.size();
  const double steps_mm[] = {0.5, 2.0, 8.0, 25.0, 65.0};
  const double rot_deg[] = {1.5, -1.5, 5, -5, 15, -15, 90, -90, 180};

  const int max_cp = pb.max_cparts + 2;
  std::vector<WorldConvex> cand_wc(max_cp), snap_wc(max_cp), best_wc(max_cp), swap_wc_b(max_cp), best_wc_k(max_cp);

  Result R;
  std::vector<int> over;
  over.reserve(n);
  std::vector<std::pair<int, double>> ov_nb;
  ov_nb.reserve(32);
  std::vector<std::pair<double, double>> dirs;
  dirs.reserve(32);

  long it = 0;
  long since_best = 0;
  long win_steps = 0;
  double win_emin = 1e300;
  double cur_total_e = 0.0;
  {
    double e = 0;
    for (double v : S.pen) e += v;
    R.e0 = 0.5 * e;
    cur_total_e = R.e0;
    win_emin = R.e0;
    if (S.Lx <= pb.L + 1e-6) {
      R.emin = R.e0;
      if (keep_best) R.best_pcs = S.pcs;
    }
  }

  const long ruin_period = USE_SAT ? 85000 : 8000;

  while (!found.load(std::memory_order_relaxed)) {
    if ((it & 255) == 0) {
      double t_now = now_s();
      if (t_now > t_end) break;
      // Nếu luồng Progressive Squeeze đã hết hạn co dải -> ép dải về đúng pb.L để đua giai đoạn cuối
      if (S.Lx > pb.L + 1e-6 && squeeze_deadline > 0.0 && t_now >= squeeze_deadline) {
        double ratio = pb.L / S.Lx;
        S.Lx = pb.L;
        for (auto& p : S.pcs) {
          p.p.x *= ratio;
          build_piece_clamped(pb, S.Lx, p, cand_wc.data());
        }
        S.rebuild_geom_and_grid();
        S.recompute_all();
        since_best = 0;
      }
    }
    ++it;
    ++since_best;

    if ((it & 16383) == 0) S.recompute_all();
    if (DECAY_EVERY > 0 && (it % DECAY_EVERY) == 0) S.decay_weights(DECAY_FACTOR);

    over.clear();
    double sum_pen = 0.0;
    for (int idx = 0; idx < n; ++idx) {
      if (S.pen[idx] > 0) {
        over.push_back(idx);
        sum_pen += S.pen[idx];
      }
    }
    cur_total_e = 0.5 * sum_pen;

    if (S.Lx <= pb.L + 1e-6) {
      if (cur_total_e < R.emin - 1e-8) {
        R.emin = cur_total_e;
        if (keep_best) R.best_pcs = S.pcs;
        since_best = 0;
        // Khi năng lượng SAT xuống dưới 450, kiểm tra ngay cổng Clipper2 chính xác (pb.d = 0.503 mm)!
        if (USE_SAT && cur_total_e < 450.0) {
          if (S.feasible_exact()) {
            R.ok = true; R.pcs = S.pcs; R.emin = 0.0;
            found.store(true);
            break;
          }
        }
      }
      if ((int)over.size() < R.nover_min) R.nover_min = (int)over.size();
    }

    if (over.empty()) {
      // Nếu đang ở dải mở rộng Lx > pb.L: thu ngắn Lx từng nấc (kiểu Sparrow strip compression)!
      if (S.Lx > pb.L + 1e-6) {
        double cur_mx = 0.0;
        for (const auto& p : S.pcs) cur_mx = std::max(cur_mx, p.rx1);
        double eff_L = std::min(S.Lx, cur_mx);
        double step_L = std::max(8.0, 0.28 * (eff_L - pb.L));
        double next_L = std::max(pb.L, eff_L - step_L);
        double ratio = next_L / std::max(next_L, eff_L);
        S.Lx = next_L;
        for (auto& p : S.pcs) {
          p.p.x *= ratio;
          build_piece_clamped(pb, S.Lx, p, cand_wc.data());
        }
        S.decay_weights(0.75);
        S.rebuild_geom_and_grid();
        S.recompute_all();
        since_best = 0;
        continue;
      }

      int bi = -1, bj = -1;
      if (S.feasible_exact(&bi, &bj)) {
        R.ok = true; R.pcs = S.pcs; R.emin = 0.0;
        found.store(true);
        break;
      }
      S.recompute_all();
      if (bi >= 0) {
        if (bj >= 0) S.bump(bi, bj, 2.0);
        Piece nudged = S.pcs[bi];
        nudged.p.x += (U(rng) - 0.5) * 0.05;
        nudged.p.y += (U(rng) - 0.5) * 0.05;
        build_piece_clamped(pb, S.Lx, nudged, cand_wc.data());
        S.apply(bi, nudged, cand_wc.data());
      }
      continue;
    }

    // Phá kẹt sâu bằng Cluster Ruin & Recreate (GIỮ NGUYÊN ma trận trọng số w_flat đã suy giảm nhẹ!)
    if (TWO_STAGE && since_best > ruin_period) {
      if (S.Lx <= pb.L + 1e-6 && keep_best && !R.best_pcs.empty() && cur_total_e > 2.0 * R.emin) {
        S.pcs = R.best_pcs;
        S.rebuild_geom_and_grid();
        S.recompute_all();
        over.clear();
        for (int idx = 0; idx < n; ++idx) if (S.pen[idx] > 0) over.push_back(idx);
      }
      S.decay_weights(0.70);
      if (!over.empty()) cluster_ruin_recreate(S, over, rng, cand_wc.data(), best_wc.data());
      since_best = 0;
      win_steps = 0;
      win_emin = 1e300;
      continue;
    }

    // Chọn mảnh chồng lấn: 75% roulette theo pen[i], 25% đều
    int i = over[0];
    if (over.size() > 1) {
      if (sum_pen > 0 && U(rng) < 0.75) {
        double target = U(rng) * sum_pen, acc = 0.0;
        i = over.back();
        for (int idx : over) {
          acc += S.pen[idx];
          if (acc >= target) { i = idx; break; }
        }
      } else {
        i = over[std::uniform_int_distribution<int>(0, (int)over.size() - 1)(rng)];
      }
    }

    const Type& T = pb.types[S.pcs[i].type];
    const int nc_i = (int)T.cparts.size();
    const WorldConvex* cur_wc_i = USE_SAT ? &S.wpool[S.pcs[i].c_beg] : nullptr;
    double cur = S.energy_of(i, S.pcs[i], cur_wc_i);

    dirs.clear();
    ov_nb.clear();
    double sum_mtv_x = 0.0, sum_mtv_y = 0.0, sum_mtv_w = 0.0;
    double worst_mtv_x = 0.0, worst_mtv_y = 0.0, max_wo = 0.0;

    auto collect_nb = [&](int j) {
      double mx = 0.0, my = 0.0;
      double o = S.pair_overlap_idx(i, j, &mx, &my);
      if (o <= 0) return;
      double wo = o * S.wij(i, j);
      ov_nb.emplace_back(j, o);
      if (wo > max_wo) { max_wo = wo; worst_mtv_x = mx; worst_mtv_y = my; }
      sum_mtv_x += wo * mx;
      sum_mtv_y += wo * my;
      sum_mtv_w += wo;
      double ml = std::hypot(mx, my);
      if (ml > 1e-9) dirs.emplace_back(mx / ml, my / ml);
      double dx = S.pcs[i].p.x - S.pcs[j].p.x, dy = S.pcs[i].p.y - S.pcs[j].p.y;
      double L = std::hypot(dx, dy);
      if (L > 1e-9) dirs.emplace_back(dx / L, dy / L);
    };

    if (S.grid_ready) {
      uint32_t st = S.next_stamp();
      const CellBox cb = S.grid.pbox[i];
      for (int y = cb.y0; y <= cb.y1; ++y) {
        int row = y * S.grid.gx;
        for (int x = cb.x0; x <= cb.x1; ++x) {
          for (int j : S.grid.cells[row + x]) {
            if (j == i || S.seen[j] == st) continue;
            S.seen[j] = st;
            collect_nb(j);
          }
        }
      }
    } else {
      for (int j = 0; j < n; ++j) if (j != i) collect_nb(j);
    }

    if (sum_mtv_w > 1e-12) {
      sum_mtv_x /= sum_mtv_w;
      sum_mtv_y /= sum_mtv_w;
    }
    double w_mtv_len = std::hypot(worst_mtv_x, worst_mtv_y);
    bool has_mtv = (USE_SAT && w_mtv_len > 1e-6);
    for (int k = 0; k < 8; ++k) dirs.emplace_back(std::cos(k * K_PI / 4.0), std::sin(k * K_PI / 4.0));

    // ---- Tầng 1 (Thô)
    Piece best = S.pcs[i];
    if (USE_SAT) for (int m = 0; m < nc_i; ++m) best_wc[m] = cur_wc_i[m];
    double be = cur;
    int swap_k = -1;
    Piece best_k;
    const int NC = 20;

    int rot_mtv_tries = 0;
    for (int c = 0; c < NC; ++c) {
      Piece cand = S.pcs[i];
      bool pure_trans = false;
      bool did_rot = false;
      double tx_goal = cand.p.x, ty_goal = cand.p.y;

      if (has_mtv && c == 0) {
        tx_goal += 1.03 * worst_mtv_x;
        ty_goal += 1.03 * worst_mtv_y;
        pure_trans = true;
      } else if (has_mtv && c == 1) {
        tx_goal += 1.05 * sum_mtv_x;
        ty_goal += 1.05 * sum_mtv_y;
        pure_trans = true;
      } else if (has_mtv && (c == 2 || c == 3)) {
        double sgn = (c == 2) ? 1.0 : -1.0;
        double tx = -worst_mtv_y / w_mtv_len, ty = worst_mtv_x / w_mtv_len;
        double slide = (0.4 + 2.2 * U(rng)) * std::max(3.0, w_mtv_len);
        tx_goal += 1.02 * worst_mtv_x + sgn * slide * tx;
        ty_goal += 1.02 * worst_mtv_y + sgn * slide * ty;
        pure_trans = true;
      } else {
        double r = U(rng);
        if (r < 0.58) {
          auto dv = dirs[std::uniform_int_distribution<int>(0, (int)dirs.size() - 1)(rng)];
          double st = steps_mm[std::uniform_int_distribution<int>(0, 4)(rng)] * (0.5 + U(rng));
          tx_goal += dv.first * st; ty_goal += dv.second * st;
          if (TWO_STAGE && T.free_rot && U(rng) < 0.22) {
            cand.p.x = tx_goal; cand.p.y = ty_goal;
            cand.p.th += (U(rng) - 0.5) * (8.0 * K_PI / 180.0);
          } else {
            pure_trans = true;
          }
        } else if (r < 0.80) {
          if (T.free_rot) {
            if (U(rng) < 0.60) cand.p.th += rot_deg[std::uniform_int_distribution<int>(0, 8)(rng)] * K_PI / 180.0;
            else cand.p.th = rand_angle(T, rng);
            did_rot = true;
          } else if (T.allowed.size() > 1) {
            cand.p.th = rand_angle(T, rng);
            did_rot = true;
          } else continue;
        } else if (r < 0.93) {
          auto pos = sample_sparse_pos(S, rng, 6);
          cand.p.x = pos.first; cand.p.y = pos.second;
          cand.p.th = rand_angle(T, rng);
          did_rot = true;
        } else {
          int k = std::uniform_int_distribution<int>(0, n - 1)(rng);
          if (k == i || S.pcs[k].type == S.pcs[i].type) continue;
          Piece a = S.pcs[i], b = S.pcs[k];
          std::swap(a.p.x, b.p.x); std::swap(a.p.y, b.p.y);
          translate_piece_clamped(pb, S.Lx, S.pcs[i], cur_wc_i, a.p.x, a.p.y, a, cand_wc.data());
          const WorldConvex* cur_wc_k = USE_SAT ? &S.wpool[S.pcs[k].c_beg] : nullptr;
          translate_piece_clamped(pb, S.Lx, S.pcs[k], cur_wc_k, b.p.x, b.p.y, b, swap_wc_b.data());
          double before = cur + S.energy_of(k, S.pcs[k], cur_wc_k, i);
          double e_a = S.energy_of(i, a, cand_wc.data(), k, before);
          if (e_a >= before) continue;
          double e_b = S.energy_of(k, b, swap_wc_b.data(), i, before - e_a);
          if (e_a + e_b >= before) continue;
          double ab_ov = 0.0;
          if (aabb(a, b)) {
            int nc_k = (int)pb.types[b.type].cparts.size();
            ab_ov = USE_SAT ? sat_pieces(cand_wc.data(), nc_i, swap_wc_b.data(), nc_k) : ov_pp_clipper(a, b);
          }
          double after = e_a + e_b + S.wij(i, k) * ab_ov;
          if (after - before < be - cur - 1e-12) {
            be = cur + after - before;
            best = a; swap_k = k; best_k = b;
            if (USE_SAT) {
              int nc_k = (int)pb.types[b.type].cparts.size();
              for (int m = 0; m < nc_i; ++m) best_wc[m] = cand_wc[m];
              for (int m = 0; m < nc_k; ++m) best_wc_k[m] = swap_wc_b[m];
            }
          }
          continue;
        }
      }

      if (pure_trans) {
        translate_piece_clamped(pb, S.Lx, S.pcs[i], cur_wc_i, tx_goal, ty_goal, cand, cand_wc.data());
      } else {
        build_piece_clamped(pb, S.Lx, cand, cand_wc.data());
      }

      double e = S.energy_of(i, cand, cand_wc.data(), -1, be);
      if (e < be - 1e-12) {
        be = e; best = cand; swap_k = -1;
        if (USE_SAT) for (int m = 0; m < nc_i; ++m) best_wc[m] = cand_wc[m];
      } else if (did_rot && USE_SAT && rot_mtv_tries < 2) {
        ++rot_mtv_tries;
        // Sau khi xoay sang góc mới mà chạm hàng xóm: thử đẩy 1 bước MTV tại góc mới!
        double rmx = 0.0, rmy = 0.0;
        if (find_cand_mtv(S, i, cand, cand_wc.data(), rmx, rmy)) {
          Piece snapped;
          translate_piece_clamped(pb, S.Lx, cand, cand_wc.data(),
                                  cand.p.x + 1.03 * rmx, cand.p.y + 1.03 * rmy, snapped, snap_wc.data());
          double es = S.energy_of(i, snapped, snap_wc.data(), -1, be);
          if (es < be - 1e-12) {
            be = es; best = snapped; swap_k = -1;
            for (int m = 0; m < nc_i; ++m) best_wc[m] = snap_wc[m];
          }
        }
      }
    }

    // ---- Tầng 2 (Mịn)
    if (TWO_STAGE && swap_k < 0) {
      bool endgame = (cur_total_e < (USE_SAT ? 400.0 : 4000.0) || over.size() <= 8);
      if (be < cur - 1e-9 || (endgame && U(rng) < 0.35) || U(rng) < 0.12) {
        refine_fine(S, i, best, best_wc.data(), cand_wc.data(), be);
      }
    }

    if (be < cur - 1e-9) {
      S.apply(i, best, best_wc.data());
      if (swap_k >= 0) S.apply(swap_k, best_k, best_wc_k.data());
    } else if (!ov_nb.empty()) {
      double max_o = 0.0;
      for (const auto& pr : ov_nb) max_o = std::max(max_o, pr.second);
      for (const auto& pr : ov_nb) {
        double ratio = max_o > 0 ? (pr.second / max_o) : 1.0;
        S.bump(i, pr.first, 0.50 * std::max(0.25, ratio));
      }
    }
  }
  R.steps = it;
  return R;
}

static Result run_gls(const State& init, double t_end, uint64_t seed, std::atomic<bool>& found, bool keep_best = false) {
  State S = init;
  S.init_structures();
  S.recompute_all();
  return run_gls_state(S, t_end, seed, found, keep_best);
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  std::string in, out;
  double timeout = 60;
  int threads = 0;
  uint64_t seed = 1;
  for (int a = 1; a < argc; ++a) {
    std::string s = argv[a];
    auto next = [&]() { return a + 1 < argc ? std::string(argv[++a]) : std::string(); };
    if (s == "--input") in = next();
    else if (s == "--output") out = next();
    else if (s == "--timeout") timeout = std::stod(next());
    else if (s == "--threads") threads = std::stoi(next());
    else if (s == "--seed") seed = std::stoull(next());
    else if (s == "--simplify") SIMPLIFY_E = std::stod(next());
    else if (s == "--no-fast-collide") FAST_COLLIDE = false;
    else if (s == "--no-early-stop") EARLY_STOP = false;
    else if (s == "--giveup-emin") GIVEUP_EMIN = std::stod(next());
    else if (s == "--shrink-frac") SHRINK_FRAC = std::stod(next());
    else if (s == "--ins-slice") INS_SLICE = std::stod(next());
    else if (s == "--grid") USE_GRID = (std::stoi(next()) != 0);
    else if (s == "--cell") GRID_CELL = std::stod(next());
    else if (s == "--decay") DECAY_FACTOR = std::stod(next());
    else if (s == "--decay-every") DECAY_EVERY = std::stoi(next());
    else if (s == "--two-stage") TWO_STAGE = (std::stoi(next()) != 0);
    else if (s == "--diverse-init") DIVERSE_INIT = (std::stoi(next()) != 0);
    else if (s == "--min-compress") MIN_COMPRESS = std::stod(next());
    else if (s == "--sat") USE_SAT = (std::stoi(next()) != 0);
    else if (s == "--step-budget") STEP_BUDGET = std::stod(next());
    else if (s == "--fast-giveup") FAST_GIVEUP = std::stod(next());
    else if (s == "--gate0-emin") GATE0_EMIN = std::stod(next());
    else if (s == "--gate1-emin") GATE1_EMIN = std::stod(next());
    else if (s == "--gate2-emin") GATE2_EMIN = std::stod(next());
    else if (s == "--gate3-emin") GATE3_EMIN = std::stod(next());
  }
  if (in.empty() || out.empty()) {
    std::cerr << "usage: core_solver --input task.json --output out.json --timeout S --threads N\n";
    return 2;
  }
  const double eff_shrink_frac = (SHRINK_FRAC >= 0.0) ? SHRINK_FRAC : (DIVERSE_INIT ? 0.0 : 0.15);

  const double t0 = now_s(), t_end = t0 + timeout;
  if (threads > 0) omp_set_num_threads(threads);
  json J;
  { std::ifstream f(in); f >> J; }
  Problem pb = load_problem(J);
  std::unordered_map<std::string, int> tid_map;
  for (int t = 0; t < (int)pb.types.size(); ++t) tid_map[pb.types[t].id] = t;

  State base; base.pb = &pb; base.Lx = pb.L;
  int n_sets = 0;
  for (const auto& p : J.at("init_placements")) {
    Piece pc;
    pc.type = tid_map.at(p.at("piece_id").get<std::string>());
    pc.set_id = p.at("set_id").get<int>();
    pc.p.th = p.value("theta", 0.0);
    pc.p.x = p.at("cx").get<double>();
    pc.p.y = p.at("cy").get<double>();
    build_piece(pb, pc, nullptr);
    base.pcs.push_back(pc);
    base.lam.push_back(std::sqrt(pb.types[pc.type].area));
    n_sets = std::max(n_sets, pc.set_id);
  }
  base.init_structures();
  base.recompute_all();
  const int n0 = n_sets;

  std::vector<Piece> over;
  if (J.contains("overlength_placements")) {
    for (const auto& p : J["overlength_placements"]) {
      Piece pc;
      pc.type = tid_map.at(p.at("piece_id").get<std::string>());
      pc.set_id = p.at("set_id").get<int>();
      pc.p.th = p.value("theta", 0.0);
      pc.p.x = p.at("cx").get<double>();
      pc.p.y = p.at("cy").get<double>();
      build_piece(pb, pc, nullptr);
      over.push_back(pc);
    }
  }
  double tot_area = 0;
  for (auto& t : pb.types) tot_area += t.area * t.qty;
  const int n_upper = (int)std::floor(pb.L * pb.W / tot_area);

  std::vector<Piece> best = base.pcs;
  int best_n = n0;
  long total_steps = 0;
  int attempts = 0;
  json log = json::array();
  double e0_area_stat = -1.0;
  double emin_area_stat = 1e300;
  double emin_sat_stat = 1e300;

  auto maxx_of = [&](const std::vector<Piece>& v) {
    double m = 0;
    for (auto& p : v) m = std::max(m, p.rx1);
    return m;
  };
  auto make_state = [&](const std::vector<Piece>& pcs, double Lx) {
    State st; st.pb = &pb; st.pcs = pcs; st.Lx = Lx;
    for (auto& p : st.pcs) st.lam.push_back(std::sqrt(pb.types[p.type].area));
    st.init_structures();
    return st;
  };

  auto parallel_gls = [&](const State& init, double t_slice_end, const char* kind, bool keep_best = false) -> Result {
    std::atomic<bool> found(false);
    Result win;
    std::vector<double> e0s, emins;
    int nth = 1;
#pragma omp parallel
    {
#pragma omp single
      nth = omp_get_num_threads();
      Result r = run_gls(init, t_slice_end, seed * 1000003ULL + 101ULL * omp_get_thread_num() + attempts, found, keep_best);
#pragma omp critical
      {
        total_steps += r.steps;
        e0s.push_back(r.e0);
        emins.push_back(r.emin);
        if (r.ok && !win.ok) win = r;
        if (!win.ok && keep_best && !r.best_pcs.empty() && r.emin < win.emin) {
          win.emin = r.emin;
          win.best_pcs = r.best_pcs;
        }
      }
    }
    ++attempts;
    log.push_back({{"kind", kind}, {"Lx", init.Lx}, {"n", best_n}, {"ok", win.ok},
                   {"t", now_s() - t0}, {"threads", nth}, {"e0", e0s}, {"emin", emins}});
    return win;
  };

  auto jostle = [&](std::vector<Piece>& pcs, double Lx) {
    State st = make_state(pcs, Lx);
    const int n = (int)st.pcs.size();
    std::vector<int> ord(n);
    std::vector<WorldConvex> tmp_wc(pb.max_cparts + 2);
    for (int dir : {+1, -1}) {
      for (int k = 0; k < n; ++k) ord[k] = k;
      if (dir > 0) std::sort(ord.begin(), ord.end(), [&](int a, int b) { return st.pcs[a].rx1 > st.pcs[b].rx1; });
      else std::sort(ord.begin(), ord.end(), [&](int a, int b) { return st.pcs[a].rx0 < st.pcs[b].rx0; });
      for (int i : ord) {
        for (double d = 64.0; d >= 0.5; d *= 0.5) {
          for (int rep = 0; rep < 64; ++rep) {
            Piece c = st.pcs[i]; c.p.x += dir * d;
            build_piece(pb, c, tmp_wc.data());
            if (st.energy_of(i, c, tmp_wc.data(), -1, 1e-12) > 0) break;
            st.apply(i, c, tmp_wc.data());
          }
        }
      }
    }
    pcs = st.pcs;
  };

  bool ol_done = over.empty() || n0 >= n_upper;
  if (!ol_done) {
    std::vector<Piece> cur = over, carry_o;
    double Lo = maxx_of(cur), Lt = Lo;
    int fails = 0;
    json olog = {{"start_Lx", Lo}};
    while (now_s() < t_end - 0.05) {
      if (Lo <= pb.L - EDGE) { best = cur; best_n = n0 + 1; break; }
      double remain = t_end - now_s();
      if (carry_o.empty()) {
        double st = std::max(2.0, std::min(40.0, 0.25 * (Lo - pb.L)));
        if (fails >= 2) st = std::max(1.0, st * 0.5);
        Lt = std::max(pb.L - EDGE, Lo - st);
      }
      State init;
      if (carry_o.empty()) {
        init = make_state(cur, Lt);
        for (auto& p : init.pcs) { p.p.x *= Lt / Lo; build_piece(pb, p, nullptr); }
        init.init_structures();
      } else init = make_state(carry_o, Lt);
      init.recompute_all();
      Result w = parallel_gls(init, now_s() + std::min(remain, 3.0), "ol-shrink", true);
      if (w.ok) { cur = w.pcs; Lo = maxx_of(cur); carry_o.clear(); fails = 0; continue; }
      if (carry_o.empty() && !w.best_pcs.empty()) { carry_o = w.best_pcs; continue; }
      carry_o.clear();
      if (++fails % 2 == 0) { jostle(cur, Lo); Lo = maxx_of(cur); }
    }
    log.push_back({{"kind", "overlength"}, {"Lx", Lo}, {"n", best_n}, {"ok", best_n > n0},
                   {"t", now_s() - t0}, {"threads", 0}, {"e0", json::array()},
                   {"emin", json::array({0})}, {"start_Lx", olog["start_Lx"]}});
  }

  double Lc = maxx_of(best);
  double step = 0.01 * Lc;
  const double min_step = 0.5;
  auto shrink_once = [&](double slice) {
    if (step < min_step) step = 0.004 * Lc;
    double Lt = Lc - step;
    State init = make_state(best, Lt);
    for (auto& p : init.pcs) { p.p.x *= Lt / Lc; build_piece(pb, p, nullptr); }
    init.init_structures();
    init.recompute_all();
    Result w = parallel_gls(init, now_s() + slice, "shrink");
    if (w.ok) { best = w.pcs; Lc = maxx_of(best); step *= 1.3; } else step *= 0.5;
  };
  const double t_shrink_end = (ol_done && over.empty() && eff_shrink_frac > 0.0)
                                  ? t0 + eff_shrink_frac * timeout
                                  : now_s();
  while (now_s() < t_shrink_end - 0.05) shrink_once(std::min(3.0, t_shrink_end - now_s()));

  // ---- Pha CHÈN BỘ n+1 (Multi-Island Persistent States)
  bool stopped_early = false;
  int max_threads = threads > 0 ? threads : omp_get_max_threads();
  std::vector<State> islands;
  std::vector<double> island_emin;
  std::vector<std::vector<Piece>> island_best;
  std::vector<double> slice_em;
  int target_built_for = -1;
  bool using_tight = false;
  double t_target_start = now_s();
  double eff_target_budget = timeout;

  while (now_s() < t_end - 0.05) {
    if (best_n >= n_upper) break;

    if (target_built_for != best_n) {
      t_target_start = now_s();
      double rem_all = t_end - t_target_start;
      if (STEP_BUDGET > 0.0 && best_n > n0 && rem_all < 6.0) break; // không đủ giờ thử tiếp n+2
      eff_target_budget = (STEP_BUDGET > 0.0) ? std::min(STEP_BUDGET, rem_all) : rem_all;
      if (eff_target_budget < 2.0) break;

      islands.resize(max_threads);
      island_emin.assign(max_threads, 1e300);
      island_best.assign(max_threads, {});
      std::vector<double> init_e0(max_threads, 0.0);
#pragma omp parallel num_threads(max_threads)
      {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        if (DIVERSE_INIT) {
          islands[tid] = build_diverse_thread_state(pb, best, best_n + 1, tid, nth, seed + attempts * 131ULL);
        } else {
          islands[tid] = make_state(best, pb.L);
          std::mt19937_64 rng0(seed * 7919 + attempts);
          insert_set(islands[tid], best_n + 1, rng0, 256, Lc, 0);
        }
        double e = 0;
        for (double v : islands[tid].pen) e += v;
        if (islands[tid].Lx <= pb.L + 1e-6) {
          init_e0[tid] = 0.5 * e;
          island_emin[tid] = init_e0[tid];
          island_best[tid] = islands[tid].pcs;
        } else {
          init_e0[tid] = 1e200;
          island_emin[tid] = 1e200;
        }
      }
      if (best_n == n0 && e0_area_stat < 0.0) {
        int best_tid = (int)(std::min_element(init_e0.begin(), init_e0.end()) - init_e0.begin());
        e0_area_stat = exact_clipper_overlap_mm2(pb, pb.L, islands[best_tid].pcs);
        emin_area_stat = e0_area_stat;
        emin_sat_stat = init_e0[best_tid];
      }
      target_built_for = best_n;
    }

    const double t_target_end = std::min(t_end, t_target_start + eff_target_budget);
    double remain_target = t_target_end - now_s();
    if (remain_target <= 0.05) {
      // Hết ngân sách p2_budget cho mục tiêu best_n + 1 mà chưa thành công -> dừng ngay!
      stopped_early = (now_s() < t_end - 0.5);
      break;
    }
    bool any_gate = (GATE0_EMIN > 0.0 || GATE1_EMIN > 0.0 || GATE2_EMIN > 0.0 || GATE3_EMIN > 0.0);
    // Giữ mốc 10.5s cho Island Elitism; nếu bật GATE0_EMIN thì thăm dò 5.0s đầu rồi chạy nốt đến 10.5s
    double dt_before = now_s() - t_target_start;
    double eff_slice = (STEP_BUDGET > 0.0 || any_gate)
                           ? std::min(INS_SLICE, 10.5)
                           : INS_SLICE;
    if (GATE0_EMIN > 0.0) {
      if (dt_before < 4.5) eff_slice = 5.0;
      else if (dt_before < 9.5) eff_slice = std::max(2.0, 10.5 - dt_before);
    }
    double t_slice_end = now_s() + std::min(remain_target, eff_slice);

    std::atomic<bool> found(false);
    Result win;
    std::vector<double> e0s(max_threads, 0.0), emins(max_threads, 1e300);
    const double sq_deadline = t_target_start + 0.65 * eff_target_budget;
#pragma omp parallel num_threads(max_threads)
    {
      int tid = omp_get_thread_num();
      Result r = run_gls_state(islands[tid], t_slice_end,
                               seed * 1000003ULL + 101ULL * tid + attempts * 997ULL, found, true, sq_deadline);
      e0s[tid] = r.e0;
      emins[tid] = std::min(island_emin[tid], r.emin);
      if (r.emin < island_emin[tid] && !r.best_pcs.empty()) {
        island_emin[tid] = r.emin;
        island_best[tid] = r.best_pcs;
      }
#pragma omp critical
      {
        total_steps += r.steps;
        if (r.ok && !win.ok) win = r;
        if (!win.ok && island_emin[tid] < win.emin && !island_best[tid].empty()) {
          win.emin = island_emin[tid];
          win.best_pcs = island_best[tid];
        }
      }
    }
    ++attempts;
    log.push_back({{"kind", "insert"}, {"Lx", pb.L}, {"n", best_n}, {"ok", win.ok},
                   {"t", now_s() - t0}, {"threads", max_threads}, {"e0", e0s}, {"emin", emins}});

    // Kiểm tra mọi đảo ở cuối lát bằng cổng Euclid float64 chính xác (feasible_exact) + cập nhật emin_area_stat!
    if (!win.ok && USE_SAT) {
      for (int tid = 0; tid < max_threads; ++tid) {
        if (!island_best[tid].empty()) {
          double ex_a = exact_clipper_overlap_mm2(pb, pb.L, island_best[tid]);
          if (best_n == n0) emin_area_stat = std::min(emin_area_stat, ex_a);
          if (ex_a < 2.0) {
            State chk; chk.pb = &pb; chk.Lx = pb.L; chk.pcs = island_best[tid];
            if (chk.feasible_exact()) {
              win.ok = true;
              win.pcs = island_best[tid];
              win.emin = 0.0;
              break;
            }
          }
        }
      }
    }

    if (best_n == n0) {
      if (win.ok) {
        emin_area_stat = 0.0;
        emin_sat_stat = 0.0;
      } else {
        emin_sat_stat = std::min(emin_sat_stat, win.emin);
        if (!win.best_pcs.empty()) {
          emin_area_stat = std::min(emin_area_stat, exact_clipper_overlap_mm2(pb, pb.L, win.best_pcs));
        }
      }
    }

    double cur_slice_area = win.ok ? 0.0 : ((!win.best_pcs.empty()) ? exact_clipper_overlap_mm2(pb, pb.L, win.best_pcs) : emin_area_stat);
    std::cerr << "[TTB_CORE_SLICE] t=" << std::fixed << std::setprecision(3) << (now_s() - t0)
              << " target=" << (best_n + 1) << " ok=" << (win.ok ? 1 : 0)
              << " emin_area=" << std::setprecision(4) << cur_slice_area << std::endl;

    if (win.ok) {
      best = win.pcs;
      best_n += 1;
      std::cerr << "[TTB_CORE] t=" << std::fixed << std::setprecision(3) << (now_s() - t0)
                << " n=" << best_n << " gain=+" << (best_n - n0) << std::endl;
      Lc = maxx_of(best);
      step = 0.01 * Lc;
      slice_em.clear();
      target_built_for = -1;
      if (using_tight) {
        for (auto& t : pb.types) t.cparts = t.cparts_coarse;
        using_tight = false;
      }
      continue;
    }

    double dt_target = now_s() - t_target_start;
    // Nếu đã thắng >= 1 bộ (đang thử n0+2), dừng nhanh nếu emin_area quá cao
    if (STEP_BUDGET > 0.0 && best_n > n0 && dt_target >= 4.5 && cur_slice_area > 2500.0) {
      stopped_early = true;
      break;
    }
    if (STEP_BUDGET > 0.0 && best_n > n0 && dt_target >= 9.5 && cur_slice_area > 800.0) {
      stopped_early = true;
      break;
    }
    if (GATE0_EMIN > 0.0 && dt_target >= 4.5 && dt_target < 9.5 && cur_slice_area > GATE0_EMIN) {
      stopped_early = true;
      break;
    }
    if (GATE1_EMIN > 0.0 && dt_target >= 9.5 && cur_slice_area > GATE1_EMIN) {
      stopped_early = true;
      break;
    }
    if (GATE2_EMIN > 0.0 && dt_target >= 19.5 && cur_slice_area > GATE2_EMIN) {
      stopped_early = true;
      break;
    }
    if (GATE3_EMIN > 0.0 && dt_target >= 29.0 && cur_slice_area > GATE3_EMIN) {
      stopped_early = true;
      break;
    }
    if (FAST_GIVEUP > 0.0 && dt_target >= 0.55 * eff_target_budget && cur_slice_area > FAST_GIVEUP) {
      stopped_early = true;
      break;
    }
    if (now_s() >= t_target_end - 0.05) {
      stopped_early = (now_s() < t_end - 0.5);
      break;
    }

    // Island Elitism (chỉ chạy từ mốc >= 9.5s để không phá đa dạng ở lát thăm dò 5s)
    if (DIVERSE_INIT && dt_target >= 9.5 && !win.best_pcs.empty() && win.emin < 1e200) {
#pragma omp parallel num_threads(max_threads)
      {
        int tid = omp_get_thread_num();
        double thresh = USE_SAT ? std::max(win.emin + 250.0, 2.2 * win.emin)
                                : std::max(win.emin + 1500.0, 2.2 * win.emin);
        // Không ghi đè các đảo Progressive Squeeze khi chúng vẫn đang trong pha co dải (Lx > pb.L)
        if (islands[tid].Lx <= pb.L + 1e-6 && island_emin[tid] > thresh) {
          islands[tid].pcs = win.best_pcs;
          islands[tid].decay_weights(0.50);
          islands[tid].rebuild_geom_and_grid();
          islands[tid].recompute_all();
          std::vector<int> ov;
          for (int k = 0; k < (int)islands[tid].pcs.size(); ++k)
            if (islands[tid].pen[k] > 0) ov.push_back(k);
          std::mt19937_64 rng_re(seed * 6364136223846793005ULL + tid * 1442695040888963407ULL + attempts);
          std::vector<WorldConvex> cwc(pb.max_cparts + 2), bwc(pb.max_cparts + 2);
          cluster_ruin_recreate(islands[tid], ov, rng_re, cwc.data(), bwc.data());
          double e = 0;
          for (double v : islands[tid].pen) e += v;
          island_emin[tid] = 0.5 * e;
          island_best[tid] = islands[tid].pcs;
        }
      }
    }

    // Chuyển pha Hình học Sát biên (Coarse 0.55 mm -> Tight 0.055 mm) đúng mốc ~56% ngân sách mục tiêu
    // (KHÔNG chuyển sớm theo cur_slice_area để 4 đảo Progressive Squeeze kịp co dải xong ở tốc độ Coarse 100k steps/s!)
    if (USE_SAT && !using_tight && (now_s() >= t_target_start + 0.56 * eff_target_budget)) {
      for (auto& t : pb.types) t.cparts = t.cparts_tight;
      using_tight = true;
      bool instant_ok = false;
      std::vector<Piece> instant_pcs;
#pragma omp parallel num_threads(max_threads)
      {
        int tid = omp_get_thread_num();
        if (islands[tid].Lx <= pb.L + 1e-6 && !island_best[tid].empty()) {
          islands[tid].pcs = island_best[tid];
        }
        islands[tid].decay_weights(0.55);
        islands[tid].rebuild_geom_and_grid();
        islands[tid].recompute_all();
        double e = 0;
        for (double v : islands[tid].pen) e += v;
        if (islands[tid].Lx <= pb.L + 1e-6) {
          island_emin[tid] = 0.5 * e;
          island_best[tid] = islands[tid].pcs;
          if (e == 0.0 && islands[tid].feasible_exact()) {
#pragma omp critical
            {
              if (!instant_ok) { instant_ok = true; instant_pcs = islands[tid].pcs; }
            }
          }
        }
      }
      if (instant_ok) {
        if (best_n == n0) { emin_area_stat = 0.0; emin_sat_stat = 0.0; }
        best = instant_pcs;
        best_n += 1;
        std::cerr << "[TTB_CORE] t=" << std::fixed << std::setprecision(3) << (now_s() - t0)
                  << " n=" << best_n << " gain=+" << (best_n - n0) << std::endl;
        Lc = maxx_of(best);
        step = 0.01 * Lc;
        slice_em.clear();
        target_built_for = -1;
        for (auto& t : pb.types) t.cparts = t.cparts_coarse;
        using_tight = false;
        continue;
      }
    }

    if (EARLY_STOP) {
      double area_now = (!win.best_pcs.empty()) ? exact_clipper_overlap_mm2(pb, pb.L, win.best_pcs) : win.emin;
      slice_em.push_back(area_now);
      size_t k = slice_em.size();
      bool hopeless = k >= 3 && slice_em[k - 1] > 1500.0 &&
                      (slice_em[k - 1] > GIVEUP_EMIN && slice_em[k - 1] > 0.92 * slice_em[k - 3]);
      if (hopeless) { stopped_early = true; break; }
    }
  }

  double elapsed = now_s() - t0;
  int total_cparts = 0;
  for (const auto& t : pb.types) total_cparts += (int)t.cparts.size();

  json res;
  res["n"] = best_n;
  res["n0"] = n0;
  json arr = json::array();
  for (const auto& p : best) {
    const Type& t = pb.types[p.type];
    if (t.circle) {
      arr.push_back({{"set_id", p.set_id}, {"piece_id", t.id}, {"cx", p.p.x}, {"cy", p.p.y}});
    } else {
      double c = std::cos(p.p.th), s = std::sin(p.p.th);
      double tx = p.p.x - (c * t.c0x - s * t.c0y), ty = p.p.y - (s * t.c0x + c * t.c0y);
      arr.push_back({{"set_id", p.set_id}, {"piece_id", t.id}, {"theta", p.p.th}, {"tx", tx}, {"ty", ty}});
    }
  }
  res["placements"] = arr;
  json st_json = {
      {"stopped_early", stopped_early},
      {"steps", total_steps},
      {"time", elapsed},
      {"steps_per_s", elapsed > 1e-9 ? (double)total_steps / elapsed : 0.0},
      {"use_sat", USE_SAT},
      {"total_cparts", total_cparts},
      {"attempts", log}
  };
  if (e0_area_stat >= 0.0) {
    st_json["e0_start"] = e0_area_stat;
    st_json["emin_end"] = (best_n > n0) ? 0.0 : emin_area_stat;
    st_json["emin_sat_end"] = (best_n > n0) ? 0.0 : emin_sat_stat;
  }
  res["stats"] = st_json;

  std::ofstream f(out);
  f << std::setprecision(17) << res.dump();
  return 0;
}
