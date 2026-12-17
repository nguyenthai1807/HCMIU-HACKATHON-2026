// nfp_solver — Lõi C++17 xếp mảnh bằng No-Fit Polygon CHÍNH XÁC (Clipper2 MinkowskiSum) cho nesting-py (v7.3).
//
//   nfp_solver --input task.json --output out.json --timeout 100 --threads 16 [--early-stop 1] [--seed 1]
//
// task.json (src/solver_v7.py xuất từ ProblemSpec):
//   { "L", "W", "gap", "zone_gap", "forbidden_zones": [[[x,y],...],...],
//     "pieces": [{"id","quantity","vertices"|"radius","allowed_angles"(độ, tùy chọn)}] }
// out.json: { "n", "placements": [{"set_id","piece_id","theta","tx","ty"} | {"set_id","piece_id","cx","cy"}], "stats" }
//   Đa giác cuối = V_gốc @ R(theta)^T + (tx, ty). Python dựng lại đỉnh bằng float64 rồi chạy checker (safe).
//
// Thuật toán:
//   1. Mỗi loại mảnh: đa giác nới d = gap/2 + 0.0005 + 0.002 (nối miter -> luôn chứa bản nới tròn), rút gọn BẢO THỦ.
//      Hình tròn: 32-giác bao ngoài. Góc: allowed_angles nếu đề giới hạn; tự do: 0/90/180/270 + 4 góc trục OBB.
//   2. (v7.1) Siêu mảnh từ biên NFP: cặp đối đầu 180°, cặp cùng chiều, cụm 4 cho mảnh cong (solidity < 0.65);
//      giữ nếu mật độ hộp bao nhỏ nhất tăng >= 8% và cạnh dài <= 0.6 W. Siêu mảnh có 4 góc 0/90/180/270.
//   3. Bảng NFP[(A,a)][(B,b)] = A ⊕ (−B) tính trước song song (số nguyên 0.1 µm, bỏ lỗ < 1 mm² — lỗ giả do hợp
//      hình bình hành). Vùng cấm -> NFP(vùng, B).
//   4. Đặt: cửa sổ trượt theo x; vùng khả thi = IFP ∩ cửa sổ − ∪ NFP lân cận (FillRule::Positive). (v7.1) Xét 12 đỉnh
//      trái nhất mỗi góc, điểm = mép trái + 0.35·rộng − lam·tiếp xúc (chạm mép vải, sát mảnh cũ trong 3 mm).
//   5. Mỗi luồng: tìm nhị phân n, rồi SA trên thứ tự đặt; nửa số luồng dùng siêu mảnh (ghép chéo bộ), nửa mảnh đơn;
//      lam khác nhau giữa các luồng; dừng khi n = n_upper hoặc (early-stop) đứng yên và không còn "suýt" thêm bộ.
#include <clipper2/clipper.h>
#include <nlohmann/json.hpp>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <vector>

using namespace Clipper2Lib;
using json = nlohmann::json;

static const double SCALE = 1e4;          // 1 đơn vị nguyên = 0.1 µm
static const double SAFETY = 0.002;       // nới thêm ngoài gap/2 + 0.0005 (bù làm tròn số nguyên)
static const double EDGE = 1e-4;          // mm, cách mép vải
static const double K_PI = 3.14159265358979323846;
static double SIMPLIFY_E = 0.25;          // mm
static double WIN_X = 650.0, WIN_STEP = 580.0;
static double STALL_S = 15.0, NEAR_KEEP = 0.96;
static bool EARLY_STOP = false;
static double P_BYSET = 0.7;
static int K_CAND = 12;                   // số đỉnh trái nhất xét mỗi góc
static double CONTACT_TOL = 3.0;          // mm: "sát" mảnh cũ / mép vải
static double W_WIDTH = 0.35;             // trọng số bề rộng trong điểm đặt
static int USE_CLUSTERS = 1;              // 0 tắt, 1 nửa số luồng, 2 mọi luồng
static double LAM_FIXED = -1;             // >= 0: mọi luồng dùng lam này
static double JITTER = 0.04;              // (v7.2) nhiễu riêng từng bản sao trên khóa sắp xếp
static int JOSTLE = 0;                    // (v7.2) NFP jostle; (v7.3) tắt mặc định (0/150 wins), bật bằng --jostle 1
static double JOSTLE_UNFRAC = 0.125;      // (v7.2) tối đa phần tử chưa đặt (tỉ lệ thứ tự) để thử jostle
static double JOSTLE_NEAR = 0.95;         // (v7.2) ngưỡng "hụt sát" (diện tích xếp được / diện tích Tg bộ)
static int ADAPTIVE_ANGLES = 1;           // (v7.3) thêm góc đều khi ít loại mảnh (n_base nhỏ)
static int MAX_ORIENTS = 160;             // (v7.3) ngân sách tổng số orient mảnh gốc cho chế độ góc thích ứng
static int LNS = 0;                       // (v7.3) NFP-LNS ruin-and-recreate khi hụt sát (A/B: 1 win/16 lượt, trials giảm ~1/2 -> tắt mặc định, bật --lns 1)
static double LNS_NEAR = 0.92;            // (v7.3) ngưỡng hụt sát để chạy LNS
static double ADAPTIVE_MIN_T = 40.0;     // (v7.3) chỉ thêm góc khi --timeout >= ngưỡng này (12 s: dựng NFP ăn hết giờ)
static int ANGLE_SPLIT = 1;               // (v7.3) 1: chỉ nửa số luồng (tid % 4 ∈ {1, 2}) dùng góc thích ứng; 0: mọi luồng
static thread_local bool TL_USE_EXTRA = true;
static double G_TIMEOUT = 60.0;           // (v7.3) --timeout, dùng cho quyết định góc thích ứng
static std::string STOP_FILE;             // (#6) đường dẫn file cờ dừng sớm phối hợp từ solver_race.py
static std::atomic<bool> G_EXT_STOP(false);
static double G_END_WALL = 1e300;
static std::atomic<double> G_LAST_STOP_CHK(0.0);

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline bool nfp_should_abort() {
  if (G_EXT_STOP.load(std::memory_order_relaxed)) return true;
  double t = now_s();
  if (t >= G_END_WALL) {
    G_EXT_STOP.store(true, std::memory_order_relaxed);
    return true;
  }
  if (!STOP_FILE.empty()) {
    double last = G_LAST_STOP_CHK.load(std::memory_order_relaxed);
    if (t - last >= 0.04 && G_LAST_STOP_CHK.compare_exchange_weak(last, t, std::memory_order_relaxed)) {
      if (std::ifstream(STOP_FILE).good()) {
        G_EXT_STOP.store(true, std::memory_order_relaxed);
        return true;
      }
    }
  }
  return G_EXT_STOP.load(std::memory_order_relaxed);
}
static inline int64_t I(double v) { return (int64_t)std::llround(v * SCALE); }

struct Orient {                 // một loại (mảnh hoặc siêu mảnh) ở một góc
  int type = 0;
  double th = 0;
  Paths64 offs;                 // (v7.2) đa giác nới (số nguyên, quanh gốc cục bộ); siêu mảnh có thể >= 1 thành phần
  double rx0, ry0, rx1, ry1;    // hộp bao mảnh THẬT (mm) -> IFP theo mép vải
  bool extra = false;           // (v7.3) góc do chế độ góc thích ứng thêm vào
};
struct Member { int base; double th, dx, dy; };   // tư thế của một mảnh gốc trong hệ cục bộ siêu mảnh
struct Type {
  std::string id;
  int qty = 1, base = -1, cnt = 1;
  bool circle = false, free_rot = true;
  double radius = 0, area = 0, c0x = 0, c0y = 0;
  std::vector<double> vx, vy;   // đỉnh THẬT trong hệ cục bộ (siêu mảnh: gộp đỉnh mọi thành viên)
  PathsD offds;                 // (v7.2) bản nới ở góc 0 (mảnh đơn: 1 đa giác; siêu mảnh: >= 1 đa giác rời)
  std::vector<double> angles;
  std::vector<Member> members;  // rỗng với mảnh đơn
  std::vector<int> orients;
  int cluster = -1;             // (mảnh gốc) siêu mảnh được chọn
  int n_std_angles = 1 << 30;   // (v7.3) số góc chuẩn; các góc từ chỉ số này trở đi là góc thích ứng
};
struct NFP { Paths64 p; int64_t x0, y0, x1, y1; };
struct Problem {
  double L = 6000, W = 1500, gap = 1.0, zone_gap = 0.0, d = 0.0025;
  std::vector<Type> types;      // [0, n_base) mảnh gốc, sau đó siêu mảnh
  int n_base = 0;
  std::vector<Orient> ors;
  std::vector<NFP> nfp;                 // [oa * NO + ob]
  std::vector<std::vector<NFP>> znfp;   // [ob] -> NFP của từng vùng cấm
  std::vector<Path64> zones;
  double A_set = 0;
  int n_upper = 0, NO = 0;
  int adaptive_extra = 0;               // (v7.3) số góc đều đã thêm (0 nếu không)
};

static void bbox(const Paths64& P, int64_t& x0, int64_t& y0, int64_t& x1, int64_t& y1) {
  x0 = y0 = INT64_MAX; x1 = y1 = INT64_MIN;
  for (auto& p : P) for (auto& q : p) {
    x0 = std::min(x0, q.x); y0 = std::min(y0, q.y); x1 = std::max(x1, q.x); y1 = std::max(y1, q.y);
  }
}
static PathD outer(const PathsD& P) {
  size_t b = 0; double ba = -1;
  for (size_t k = 0; k < P.size(); ++k) { double a = std::fabs(Area(P[k])); if (a > ba) { ba = a; b = k; } }
  return P.empty() ? PathD{} : P[b];
}

// hộp bao nhỏ nhất (rotating calipers trên bao lồi): trả diện tích, góc xoay phi (làm cạnh nằm ngang), w, h
struct MRect { double area, phi, w, h, hull_area; };
static MRect min_rect(std::vector<PointD> pts) {
  std::sort(pts.begin(), pts.end(), [](const PointD& a, const PointD& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  auto cross = [](const PointD& o, const PointD& a, const PointD& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
  std::vector<PointD> h;
  for (int pass = 0; pass < 2; ++pass) {
    size_t start = h.size();
    for (size_t i = 0; i < pts.size(); ++i) {
      const PointD& p = pass == 0 ? pts[i] : pts[pts.size() - 1 - i];
      while (h.size() >= start + 2 && cross(h[h.size() - 2], h.back(), p) <= 0) h.pop_back();
      h.push_back(p);
    }
    h.pop_back();
  }
  MRect r{1e300, 0, 0, 0, 0};
  for (size_t i = 0; i < h.size(); ++i) r.hull_area += h[i].x * h[(i + 1) % h.size()].y - h[(i + 1) % h.size()].x * h[i].y;
  r.hull_area = std::fabs(r.hull_area) / 2;
  for (size_t i = 0; i < h.size(); ++i) {
    const PointD &a = h[i], &b = h[(i + 1) % h.size()];
    double phi = -std::atan2(b.y - a.y, b.x - a.x), c = std::cos(phi), s = std::sin(phi);
    double x0 = 1e18, x1 = -1e18, y0 = 1e18, y1 = -1e18;
    for (auto& q : h) {
      double x = c * q.x - s * q.y, y = s * q.x + c * q.y;
      x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
    }
    double A = (x1 - x0) * (y1 - y0);
    if (A < r.area) r = {A, phi, x1 - x0, y1 - y0, r.hull_area};
  }
  return r;
}

// A ⊕ (−B): vị trí điểm tham chiếu của B làm B chồng lên A (A tại gốc). Giữ lỗ thật (khe lõm), bỏ lỗ < 1 mm².
// (v7.2) Đa thành phần: NFP(∪ai, ∪bj) = ∪_{i,j} NFP(ai, bj) -> gom mọi sweep rồi Union một lần.
static NFP make_nfp(const Paths64& A, const Paths64& B) {
  Paths64 sweep;
  for (const auto& a : A) {
    if (a.size() < 3 || Area(a) <= 0) continue;
    for (const auto& b : B) {
      if (b.size() < 3 || Area(b) <= 0) continue;
      Path64 nb;
      nb.reserve(b.size());
      for (auto& q : b) nb.emplace_back(-q.x, -q.y);
      Paths64 sw = MinkowskiSum(nb, a, true);
      for (auto& path : sw) sweep.push_back(std::move(path));
      Path64 f1, f2;                // lấp lõi: a + điểm của −b, và −b + điểm của a (b trùm trọn a)
      for (auto& q : a) f1.emplace_back(q.x + nb[0].x, q.y + nb[0].y);
      for (auto& q : nb) f2.emplace_back(q.x + a[0].x, q.y + a[0].y);
      sweep.push_back(std::move(f1)); sweep.push_back(std::move(f2));
    }
  }
  NFP r;
  for (auto& path : Union(sweep, FillRule::NonZero))
    if (Area(path) > 0 || -Area(path) >= 1.0 * SCALE * SCALE) r.p.push_back(std::move(path));
  bbox(r.p, r.x0, r.y0, r.x1, r.y1);
  return r;
}
static NFP make_nfp(const Path64& A, const Paths64& B) { return make_nfp(Paths64{A}, B); }

static PathD xform(const PathD& P, double th, double dx, double dy) {
  double c = std::cos(th), s = std::sin(th);
  PathD r; r.reserve(P.size());
  for (auto& q : P) r.push_back(PointD(c * q.x - s * q.y + dx, s * q.x + c * q.y + dy));
  return r;
}
static Path64 toI(const PathD& P) { Path64 r; for (auto& q : P) r.emplace_back(I(q.x), I(q.y)); return r; }
static Paths64 toI(const PathsD& P) { Paths64 r; for (auto& p : P) r.push_back(toI(p)); return r; }
static PathsD xform(const PathsD& P, double th, double dx, double dy) {
  PathsD r; for (auto& p : P) r.push_back(xform(p, th, dx, dy)); return r;
}

// ------------------------------------------------------------------ siêu mảnh (v7.1)
struct Group { std::vector<Member> m; };

static std::vector<PointD> group_pts(const Problem& pb, const Group& g) {
  std::vector<PointD> pts;
  for (auto& mb : g.m) {
    const Type& t = pb.types[mb.base];
    double c = std::cos(mb.th), s = std::sin(mb.th);
    for (size_t k = 0; k < t.vx.size(); ++k) pts.push_back(PointD(c * t.vx[k] - s * t.vy[k] + mb.dx, s * t.vx[k] + c * t.vy[k] + mb.dy));
  }
  return pts;
}
// (v7.2) Union các bản nới của thành viên; KHÔNG loại khi có nhiều thành phần rời (outers > 1).
// Chỉ giữ biên ngoài (Area > 0): lỗ bên trong siêu mảnh bị lấp (bảo thủ — không mảnh nào được đặt vào đó).
static PathsD group_off(const Problem& pb, const Group& g, bool& ok) {
  PathsD parts;
  for (auto& mb : g.m) for (auto& p : xform(pb.types[mb.base].offds, mb.th, mb.dx, mb.dy)) parts.push_back(p);
  PathsD u = Union(parts, FillRule::NonZero, 6), r;
  for (auto& p : u) if (Area(p) > 1e-6) r.push_back(p);
  ok = !r.empty();
  return r;
}
// ghép bản sao của g (xoay thêm phi) chạm sát g theo một đỉnh của NFP; chọn mật độ hộp bao nhỏ nhất cao nhất
static bool best_join(const Problem& pb, const Group& g, double phi, Group& out, double& fill) {
  bool ok;
  PathsD a = group_off(pb, g, ok);
  if (!ok) return false;
  Group gc;
  double c = std::cos(phi), s = std::sin(phi);
  for (auto& mb : g.m) gc.m.push_back({mb.base, mb.th + phi, c * mb.dx - s * mb.dy, s * mb.dx + c * mb.dy});
  PathsD b = group_off(pb, gc, ok);
  if (!ok) return false;
  NFP n = make_nfp(toI(a), toI(b));
  double area = 0;
  for (auto& mb : g.m) area += pb.types[mb.base].area;
  area *= 2;
  std::vector<PointD> pa = group_pts(pb, g), pbp = group_pts(pb, gc);
  fill = 0;
  bool found = false;
  for (auto& path : n.p) {
    if (Area(path) <= 0) continue;
    for (size_t k = 0; k < path.size(); k += std::max<size_t>(1, path.size() / 160)) {
      double vx = path[k].x / SCALE, vy = path[k].y / SCALE;
      std::vector<PointD> pts = pa;
      for (auto& q : pbp) pts.push_back(PointD(q.x + vx, q.y + vy));
      MRect r = min_rect(pts);
      double f = area / r.area;
      if (f > fill) {
        fill = f; found = true;
        out.m = g.m;
        for (auto& mb : gc.m) out.m.push_back({mb.base, mb.th, mb.dx + vx, mb.dy + vy});
      }
    }
  }
  return found;
}

static void add_type_orients(Problem& pb, int ti) {
  Type& t = pb.types[ti];
  for (size_t ai = 0; ai < t.angles.size(); ++ai) {
    double th = t.angles[ai];
    Orient o;
    o.type = ti;
    o.th = th;
    o.extra = (int)ai >= t.n_std_angles;
    o.offs = toI(xform(t.offds, th, 0, 0));
    double c = std::cos(th), s = std::sin(th);
    if (t.circle) { o.rx0 = o.ry0 = -t.radius; o.rx1 = o.ry1 = t.radius; }
    else {
      o.rx0 = o.ry0 = 1e18; o.rx1 = o.ry1 = -1e18;
      for (size_t k = 0; k < t.vx.size(); ++k) {
        double x = c * t.vx[k] - s * t.vy[k], y = s * t.vx[k] + c * t.vy[k];
        o.rx0 = std::min(o.rx0, x); o.rx1 = std::max(o.rx1, x); o.ry0 = std::min(o.ry0, y); o.ry1 = std::max(o.ry1, y);
      }
    }
    t.orients.push_back((int)pb.ors.size());
    pb.ors.push_back(o);
  }
}

static void build_clusters(Problem& pb, json& log) {
  const int nb = pb.n_base;
  std::vector<Type> newt(nb);
  std::vector<char> made(nb, 0);
#pragma omp parallel for schedule(dynamic)
  for (int t = 0; t < nb; ++t) {
    const Type& T = pb.types[t];
    if (T.circle || !T.free_rot || T.area < 0.03 * pb.A_set) continue;
    std::vector<PointD> pts;
    for (size_t k = 0; k < T.vx.size(); ++k) pts.push_back(PointD(T.vx[k], T.vy[k]));
    MRect r1 = min_rect(pts);
    double single = T.area / r1.area, solidity = T.area / r1.hull_area;
    Group g0; g0.m.push_back({t, 0, 0, 0});
    Group best; double bf = 0;
    for (double phi : {K_PI, 0.0}) {
      Group g; double f;
      if (best_join(pb, g0, phi, g, f) && f > bf) { bf = f; best = g; }
    }
    if (solidity < 0.65) {                         // mảnh cong: 2 cặp cùng chiều xếp chồng (spoon)
      Group g2; double f2;
      if (best_join(pb, g0, 0.0, g2, f2)) {
        Group g4; double f4;
        if (best_join(pb, g2, 0.0, g4, f4) && f4 > bf) { bf = f4; best = g4; }
      }
    }
    if (best.m.empty() || bf < 1.08 * single) continue;
    // chuẩn hóa: xoay để hộp bao nhỏ nhất thẳng trục, gốc = tâm hộp bao
    MRect r = min_rect(group_pts(pb, best));
    if (std::max(r.w, r.h) > 0.6 * pb.W) continue;
    double c = std::cos(r.phi), s = std::sin(r.phi);
    Group g;
    for (auto& mb : best.m) g.m.push_back({mb.base, mb.th + r.phi, c * mb.dx - s * mb.dy, s * mb.dx + c * mb.dy});
    auto P = group_pts(pb, g);
    double x0 = 1e18, x1 = -1e18, y0 = 1e18, y1 = -1e18;
    for (auto& q : P) { x0 = std::min(x0, q.x); x1 = std::max(x1, q.x); y0 = std::min(y0, q.y); y1 = std::max(y1, q.y); }
    for (auto& mb : g.m) { mb.dx -= (x0 + x1) / 2; mb.dy -= (y0 + y1) / 2; }
    bool ok;
    PathsD off = group_off(pb, g, ok);
    if (!ok) continue;
    Type C;
    C.id = T.id + "#c" + std::to_string(g.m.size());
    C.base = t; C.cnt = (int)g.m.size(); C.qty = 0;
    C.area = T.area * C.cnt;
    C.offds = off;
    for (auto& p : C.offds) if (Area(p) < 0) std::reverse(p.begin(), p.end());
    for (auto& q : group_pts(pb, g)) { C.vx.push_back(q.x); C.vy.push_back(q.y); }
    C.members = g.m;
    C.angles = {0, K_PI / 2, K_PI, 3 * K_PI / 2};
    newt[t] = C; made[t] = 1;
#pragma omp critical
    log.push_back({{"piece", T.id}, {"cnt", C.cnt}, {"fill", bf}, {"single", single}, {"solidity", solidity},
                   {"parts", (int)C.offds.size()}});
  }
  for (int t = 0; t < nb; ++t)
    if (made[t]) {
      pb.types[t].cluster = (int)pb.types.size();
      pb.types.push_back(newt[t]);
      add_type_orients(pb, (int)pb.types.size() - 1);
    }
}

// ------------------------------------------------------------------ đọc đề
static Problem load_problem(const json& J, int n_angles_extra) {
  Problem pb;
  pb.L = J.at("L").get<double>();
  pb.W = J.at("W").get<double>();
  pb.gap = J.value("gap", 1.0);
  pb.zone_gap = J.value("zone_gap", 0.0);
  pb.d = pb.gap / 2.0 + 0.0005 + SAFETY;
  for (const auto& p : J.at("pieces")) {
    Type t;
    t.id = p.at("id").get<std::string>();
    t.qty = p.at("quantity").get<int>();
    t.base = (int)pb.types.size();
    bool restricted = p.contains("allowed_angles") && !p["allowed_angles"].is_null();
    if (restricted) { t.free_rot = false; for (const auto& a : p["allowed_angles"]) t.angles.push_back(a.get<double>() * K_PI / 180.0); }
    if (p.contains("radius")) {
      t.circle = true;
      t.radius = p["radius"].get<double>();
      t.area = K_PI * t.radius * t.radius;
      const int N = 32;
      double R = (t.radius + pb.d) / std::cos(K_PI / N);
      PathD circ;
      for (int k = 0; k < N; ++k) circ.push_back(PointD(R * std::cos(2 * K_PI * k / N), R * std::sin(2 * K_PI * k / N)));
      t.offds = {circ};
      t.angles = {0.0};
    } else {
      const auto& V = p.at("vertices");
      double sx = 0, sy = 0;
      for (const auto& v : V) { sx += v[0].get<double>(); sy += v[1].get<double>(); }
      t.c0x = sx / V.size(); t.c0y = sy / V.size();
      PathD src;
      for (const auto& v : V) {
        t.vx.push_back(v[0].get<double>() - t.c0x);
        t.vy.push_back(v[1].get<double>() - t.c0y);
        src.push_back(PointD(t.vx.back(), t.vy.back()));
      }
      double a = Area(src);
      t.area = std::fabs(a);
      if (a < 0) std::reverse(src.begin(), src.end());
      PathD ref = outer(InflatePaths(PathsD{src}, pb.d, JoinType::Miter, EndType::Polygon, 2.0, 6)), use = ref;
      for (double e = SIMPLIFY_E; e > 0.01; e *= 0.5) {
        PathD big = outer(InflatePaths(PathsD{src}, pb.d + e, JoinType::Miter, EndType::Polygon, 2.0, 6));
        PathD sp = SimplifyPath(big, e, true);
        if (sp.size() < 3) continue;
        double miss = std::fabs(Area(Difference(PathsD{ref}, PathsD{sp}, FillRule::NonZero, 6)));
        if (miss < 1e-9 && sp.size() < use.size()) { use = sp; break; }
      }
      if (Area(use) < 0) std::reverse(use.begin(), use.end());
      t.offds = {use};
      if (!restricted) {
        std::vector<PointD> pts;
        for (size_t k = 0; k < t.vx.size(); ++k) pts.push_back(PointD(t.vx[k], t.vy[k]));
        double phi = min_rect(pts).phi;
        t.angles = {0, K_PI / 2, K_PI, 3 * K_PI / 2};
        for (int k = 0; k < 4; ++k) {
          double m = std::fmod(phi + k * K_PI / 2 + 4 * K_PI, 2 * K_PI);
          bool dup = false;
          for (double b : t.angles) if (std::fabs(std::remainder(m - b, 2 * K_PI)) < 1e-3) dup = true;
          if (!dup) t.angles.push_back(m);
        }
        for (int k = 0; k < n_angles_extra; ++k) t.angles.push_back((k + 0.5) * 2 * K_PI / n_angles_extra);
      }
    }
    pb.types.push_back(t);
  }
  pb.n_base = (int)pb.types.size();
  // (v7.3) góc thích ứng: ít loại mảnh -> thêm góc đều lệch nửa bước ((k+0.5)·2π/e) cho mảnh xoay tự do,
  // n_base <= 8: e = 8 (tối đa 16 góc/mảnh), 9..12: e = 4 (tối đa 12); giảm e nếu tổng orient vượt MAX_ORIENTS.
  pb.adaptive_extra = 0;
  if (ADAPTIVE_ANGLES && n_angles_extra == 0 && pb.n_base <= 12 && G_TIMEOUT >= ADAPTIVE_MIN_T) {
    int e = pb.n_base <= 8 ? 8 : 4;
    auto add_e = [&](const Type& t, int e_, std::vector<double>& out) {
      out = t.angles;
      if (t.circle || !t.free_rot) return;
      for (int k = 0; k < e_; ++k) {
        double m = (k + 0.5) * 2 * K_PI / e_;
        bool dup = false;
        for (double b : out) if (std::fabs(std::remainder(m - b, 2 * K_PI)) < 1e-3) dup = true;
        if (!dup) out.push_back(m);
      }
    };
    while (e > 0) {
      int tot = 0;
      std::vector<double> tmp;
      for (int t = 0; t < pb.n_base; ++t) { add_e(pb.types[t], e, tmp); tot += (int)tmp.size(); }
      if (tot <= MAX_ORIENTS) break;
      e /= 2;
      if (e < 4) e = 0;
    }
    if (e > 0) {
      for (int t = 0; t < pb.n_base; ++t) {
        std::vector<double> tmp; add_e(pb.types[t], e, tmp);
        pb.types[t].n_std_angles = (int)pb.types[t].angles.size();
        pb.types[t].angles = tmp;
      }
      pb.adaptive_extra = e;
    }
  }
  for (int t = 0; t < pb.n_base; ++t) { pb.A_set += pb.types[t].area * pb.types[t].qty; add_type_orients(pb, t); }
  pb.n_upper = (int)std::floor(pb.L * pb.W / pb.A_set);
  if (J.contains("forbidden_zones")) {
    double zd = std::max(0.0, pb.zone_gap - pb.d);
    for (const auto& Z : J["forbidden_zones"]) {
      PathD z;
      for (const auto& v : Z) z.push_back(PointD(v[0].get<double>(), v[1].get<double>()));
      if (Area(z) < 0) std::reverse(z.begin(), z.end());
      PathD zz = zd > 0 ? outer(InflatePaths(PathsD{z}, zd, JoinType::Miter, EndType::Polygon, 2.0, 6)) : z;
      pb.zones.push_back(toI(zz));
    }
  }
  return pb;
}

static void build_nfps(Problem& pb) {
  const int NO = (int)pb.ors.size();
  pb.NO = NO;
  pb.nfp.assign((size_t)NO * NO, NFP());
#pragma omp parallel for schedule(dynamic)
  for (int k = 0; k < NO * NO; ++k) pb.nfp[k] = make_nfp(pb.ors[k / NO].offs, pb.ors[k % NO].offs);
  pb.znfp.assign(NO, {});
  for (int b = 0; b < NO; ++b)
    for (auto& z : pb.zones) pb.znfp[b].push_back(make_nfp(z, pb.ors[b].offs));
}

// ------------------------------------------------------------------ bố cục + đặt mảnh
struct Placed { int o; int64_t x, y; };

static double seg_dist2(double px, double py, double ax, double ay, double bx, double by) {
  double vx = bx - ax, vy = by - ay, wx = px - ax, wy = py - ay;
  double L2 = vx * vx + vy * vy, t = L2 > 0 ? std::max(0.0, std::min(1.0, (wx * vx + wy * vy) / L2)) : 0.0;
  double dx = wx - t * vx, dy = wy - t * vy;
  return dx * dx + dy * dy;
}

struct Layout {
  const Problem* pb;
  double lam;
  std::vector<Placed> pl;
  std::vector<double> cursor;      // [orient] cửa sổ bắt đầu (vùng khả thi chỉ co lại -> đơn điệu)
  double maxx = 0, area = 0;
  Layout(const Problem* p, double lam_) : pb(p), lam(lam_), cursor(p->ors.size(), 0.0) {}

  // tiếp xúc của orient ob đặt tại (x, y): số mép vải + số mảnh cũ trong khoảng CONTACT_TOL
  double contact(int ob, int64_t x, int64_t y) const {
    const Orient& o = pb->ors[ob];
    const double tol = CONTACT_TOL, X = x / SCALE, Y = y / SCALE;
    double c = 0;
    if (Y + o.ry0 - EDGE <= tol) c += 1;
    if (pb->W - EDGE - (Y + o.ry1) <= tol) c += 1;
    if (X + o.rx0 - EDGE <= tol) c += 1;
    const int64_t T = (int64_t)(tol * SCALE);
    const double T2 = (double)T * T;
    for (const auto& p : pl) {
      const NFP& n = pb->nfp[(size_t)p.o * pb->NO + ob];
      if (x < n.x0 + p.x - T || x > n.x1 + p.x + T || y < n.y0 + p.y - T || y > n.y1 + p.y + T) continue;
      double qx = (double)(x - p.x), qy = (double)(y - p.y);
      bool near = false;
      for (const auto& path : n.p) {
        for (size_t i = 0, m = path.size(); i < m && !near; ++i) {
          const Point64 &a = path[i], &b = path[(i + 1) % m];
          if (std::min(a.x, b.x) - T > qx || std::max(a.x, b.x) + T < qx || std::min(a.y, b.y) - T > qy || std::max(a.y, b.y) + T < qy) continue;
          if (seg_dist2(qx, qy, (double)a.x, (double)a.y, (double)b.x, (double)b.y) <= T2) near = true;
        }
        if (near) break;
      }
      if (near) c += 1;
    }
    return c;
  }

  // đỉnh của vùng khả thi (IFP ∩ cửa sổ [X0, X1] − ∪ NFP) cho orient ob
  void window(int ob, int64_t X0, int64_t X1, int64_t Y0, int64_t Y1, std::vector<Point64>& cands) const {
    Paths64 subj{Path64{{X0, Y0}, {X1, Y0}, {X1, Y1}, {X0, Y1}}};
    Paths64 clip;
    for (const auto& p : pl) {
      const NFP& n = pb->nfp[(size_t)p.o * pb->NO + ob];
      if (n.x1 + p.x <= X0 || n.x0 + p.x >= X1 || n.y1 + p.y <= Y0 || n.y0 + p.y >= Y1) continue;
      for (const auto& path : n.p) {
        Path64 q; q.reserve(path.size());
        for (auto& v : path) q.emplace_back(v.x + p.x, v.y + p.y);
        clip.push_back(std::move(q));
      }
    }
    for (const auto& z : pb->znfp[ob])
      if (!(z.x1 <= X0 || z.x0 >= X1 || z.y1 <= Y0 || z.y0 >= Y1))
        for (const auto& path : z.p) clip.push_back(path);
    // Positive (không phải NonZero): lỗ của NFP này (chiều âm) không được "khoét" NFP của mảnh khác
    Paths64 feas = clip.empty() ? subj : Difference(subj, clip, FillRule::Positive);
    for (const auto& path : feas) {
      if (std::fabs(Area(path)) < 0.01 * SCALE * SCALE) continue;   // bỏ mảnh vụn suy biến (< 0.01 mm²)
      for (const auto& v : path) cands.push_back(v);
    }
  }

  // các đỉnh khả thi (tối đa K_CAND, trái nhất) trong cửa sổ đầu tiên còn chỗ cho orient ob
  bool find(int ob, std::vector<Point64>& cands) {
    cands.clear();
    const Orient& o = pb->ors[ob];
    double ix0 = EDGE - o.rx0, ix1 = pb->L - EDGE - o.rx1, iy0 = EDGE - o.ry0, iy1 = pb->W - EDGE - o.ry1;
    if (ix1 < ix0 || iy1 < iy0) return false;
    int64_t Y0 = (int64_t)std::ceil(iy0 * SCALE), Y1 = (int64_t)std::floor(iy1 * SCALE);
    for (double x0 = std::max(ix0, cursor[ob]); x0 <= ix1; x0 += WIN_STEP) {
      double xe = std::min(ix1, x0 + WIN_X);
      int64_t X0 = (int64_t)std::ceil(x0 * SCALE), X1 = (int64_t)std::floor(xe * SCALE);
      window(ob, X0, X1, Y0, Y1, cands);
      if (!cands.empty()) {
        auto cmp = [](const Point64& a, const Point64& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); };
        if ((int)cands.size() > K_CAND) {
          std::partial_sort(cands.begin(), cands.begin() + K_CAND, cands.end(), cmp);
          cands.resize(K_CAND);
        }
        return true;
      }
      if (xe >= ix1) break;
      cursor[ob] = x0 + WIN_STEP;                                    // cửa sổ này đã kín với ob
    }
    return false;
  }

  // (v7.2) jostle: đặt orient ob tại đỉnh khả thi cực trị — right=true: x LỚN nhất (cửa sổ trượt ngược từ ix1),
  // right=false: x nhỏ nhất (BLF thuần). Hòa thì y nhỏ hơn.
  bool place_extreme(int ob, bool right) {
    std::vector<Point64> cands;
    Point64 best(0, 0);
    bool found = false;
    if (!right) {
      if (!find(ob, cands)) return false;
      for (auto& v : cands) if (!found || v.x < best.x || (v.x == best.x && v.y < best.y)) { best = v; found = true; }
    } else {
      const Orient& o = pb->ors[ob];
      double ix0 = EDGE - o.rx0, ix1 = pb->L - EDGE - o.rx1, iy0 = EDGE - o.ry0, iy1 = pb->W - EDGE - o.ry1;
      if (ix1 < ix0 || iy1 < iy0) return false;
      int64_t Y0 = (int64_t)std::ceil(iy0 * SCALE), Y1 = (int64_t)std::floor(iy1 * SCALE);
      for (double xe = ix1; ; xe -= WIN_STEP) {
        double x0 = std::max(ix0, xe - WIN_X);
        int64_t X0 = (int64_t)std::ceil(x0 * SCALE), X1 = (int64_t)std::floor(xe * SCALE);
        cands.clear();
        if (X1 >= X0) window(ob, X0, X1, Y0, Y1, cands);
        for (auto& v : cands) if (!found || v.x > best.x || (v.x == best.x && v.y < best.y)) { best = v; found = true; }
        if (found || x0 <= ix0) break;
      }
    }
    if (!found) return false;
    pl.push_back({ob, best.x, best.y});
    maxx = std::max(maxx, best.x / SCALE + pb->ors[ob].rx1);
    area += pb->types[pb->ors[ob].type].area;
    return true;
  }

  // đặt 1 phần tử loại t (mảnh hoặc siêu mảnh), thử mọi góc; điểm = mép trái + W_WIDTH·rộng − lam·tiếp xúc
  bool place(int t) {
    int bo = -1; int64_t bx = 0, by = 0; double bs = 1e300;
    std::vector<Point64> cands;
    for (int ob : pb->types[t].orients) {
      if (!TL_USE_EXTRA && pb->ors[ob].extra) continue;
      if (!find(ob, cands)) continue;
      const Orient& o = pb->ors[ob];
      for (auto& v : cands) {
        double sc = v.x / SCALE + o.rx0 + W_WIDTH * (o.rx1 - o.rx0);
        if (lam > 0) sc -= lam * contact(ob, v.x, v.y);
        if (sc < bs - 1e-9 || (std::fabs(sc - bs) <= 1e-9 && (v.x < bx || (v.x == bx && v.y < by)))) {
          bs = sc; bo = ob; bx = v.x; by = v.y;
        }
      }
    }
    if (bo < 0) return false;
    pl.push_back({bo, bx, by});
    maxx = std::max(maxx, bx / SCALE + pb->ors[bo].rx1);
    area += pb->types[t].area;
    return true;
  }
};

struct PieceOut { int base, set_id; double th, x, y; };
struct Trial { int n = 0; double maxx = 1e18, area = 0; std::vector<PieceOut> pcs; };

// mở phần tử đã đặt thành các mảnh gốc (theo thứ tự đặt)
static void expand(const Problem& pb, const Placed& p, std::vector<PieceOut>& out) {
  const Orient& o = pb.ors[p.o];
  const Type& t = pb.types[o.type];
  double X = p.x / SCALE, Y = p.y / SCALE;
  if (t.members.empty()) { out.push_back({o.type, 0, o.th, X, Y}); return; }
  double c = std::cos(o.th), s = std::sin(o.th);
  for (auto& mb : t.members) out.push_back({mb.base, 0, o.th + mb.th, c * mb.dx - s * mb.dy + X, s * mb.dx + c * mb.dy + Y});
}

// số bộ trọn vẹn + danh sách mảnh gốc (gán bộ theo thứ tự đặt; chỉ giữ các bộ 1..n) của một bố cục
static Trial finalize(const Problem& pb, const Layout& L) {
  const int nb = pb.n_base;
  std::vector<int> placed(nb, 0);
  for (auto& p : L.pl) {
    const Type& ty = pb.types[pb.ors[p.o].type];
    placed[ty.members.empty() ? pb.ors[p.o].type : ty.base] += ty.cnt;
  }
  Trial r;
  r.n = 1 << 30;
  for (int k = 0; k < nb; ++k) r.n = std::min(r.n, placed[k] / pb.types[k].qty);
  r.area = L.area;
  std::vector<PieceOut> all;
  for (auto& p : L.pl) expand(pb, p, all);
  std::vector<int> cntb(nb, 0);
  r.maxx = 0;
  for (auto& q : all) {
    q.set_id = cntb[q.base]++ / pb.types[q.base].qty + 1;
    if (q.set_id > r.n) continue;
    r.pcs.push_back(q);
    const Type& t = pb.types[q.base];
    double c = std::cos(q.th), s = std::sin(q.th), mx = t.circle ? q.x + t.radius : -1e18;
    for (size_t k = 0; k < t.vx.size(); ++k) mx = std::max(mx, c * t.vx[k] - s * t.vy[k] + q.x);
    r.maxx = std::max(r.maxx, mx);
  }
  return r;
}

// (v7.2) NFP jostle: dồn phải (dựng lại từ phải sang trái theo mép phải giảm dần, x lớn nhất) rồi dồn trái
// (theo mép trái tăng dần, x nhỏ nhất). Giữ orient. Chỉ nhận khi mọi phần tử đặt lại được và maxx không tăng.
static bool jostle(const Problem& pb, Layout& L, int passes) {
  if (L.pl.empty()) return false;
  std::vector<Placed> cur = L.pl;
  double cur_maxx = L.maxx;
  for (int ps = 0; ps < passes; ++ps) {
    std::vector<Placed> s1 = cur;
    std::sort(s1.begin(), s1.end(), [&](const Placed& a, const Placed& b) {
      return a.x / SCALE + pb.ors[a.o].rx1 > b.x / SCALE + pb.ors[b.o].rx1; });
    Layout R(&pb, 0.0);
    for (auto& p : s1) if (!R.place_extreme(p.o, true)) return false;
    std::vector<Placed> s2 = R.pl;
    std::sort(s2.begin(), s2.end(), [&](const Placed& a, const Placed& b) {
      return a.x / SCALE + pb.ors[a.o].rx0 < b.x / SCALE + pb.ors[b.o].rx0; });
    Layout Lf(&pb, 0.0);
    for (auto& p : s2) if (!Lf.place_extreme(p.o, false)) return false;
    if (Lf.maxx > cur_maxx + 1e-9) break;
    cur = Lf.pl; cur_maxx = Lf.maxx;
  }
  if (cur_maxx > L.maxx + 1e-9) return false;
  L.pl = cur;
  L.maxx = cur_maxx;
  std::fill(L.cursor.begin(), L.cursor.end(), 0.0);
  return true;
}

// đặt theo thứ tự `order` (loại mảnh / siêu mảnh); dừng sớm khi chắc chắn không vượt bound.
// keep/unplaced (tùy chọn): trả bố cục và các phần tử CHƯA đặt (hỏng + còn lại khi dừng sớm) cho jostle.
static Trial run_trial(const Problem& pb, const std::vector<int>& order, int bound, double lam,
                       Layout* keep = nullptr, std::vector<int>* unplaced = nullptr) {
  Layout L(&pb, lam);
  const int nt = (int)pb.types.size(), nb = pb.n_base;
  std::vector<int> remain(nt, 0), placed(nb, 0);
  std::vector<char> dead(nt, 0);
  if (unplaced) unplaced->clear();
  for (int t : order) remain[t]++;
  for (size_t idx = 0; idx < order.size(); ++idx) {
    if ((idx & 7) == 0 && bound >= 0 && nfp_should_abort()) {
      if (unplaced) for (size_t j = idx; j < order.size(); ++j) unplaced->push_back(order[j]);
      if (keep) *keep = L;
      Trial r; r.n = 0; r.area = L.area; return r;
    }
    int t = order[idx];
    remain[t]--;
    if (dead[t]) { if (unplaced) unplaced->push_back(t); continue; }
    const Type& ty = pb.types[t];
    int b = ty.members.empty() ? t : ty.base;
    if (!L.place(t)) {
      dead[t] = 1;
      if (unplaced) unplaced->push_back(t);
      std::vector<int> poss(placed);
      for (int k = 0; k < nt; ++k) if (!dead[k]) poss[pb.types[k].members.empty() ? k : pb.types[k].base] += remain[k] * pb.types[k].cnt;
      int np = 1 << 30;
      for (int k = 0; k < nb; ++k) np = std::min(np, poss[k] / pb.types[k].qty);
      if (np <= bound) {
        if (unplaced) for (size_t j = idx + 1; j < order.size(); ++j) unplaced->push_back(order[j]);
        if (keep) *keep = L;
        Trial r; r.n = np; r.area = L.area; return r;
      }
      continue;
    }
    placed[b] += ty.cnt;
  }
  if (keep) *keep = L;
  return finalize(pb, L);
}

// (v7.3) NFP-LNS: ruin-and-recreate cục bộ. Giữ phần đã xếp khít bên trái (hoặc ngoài một dải dọc), gỡ vùng đuôi /
// dải, rồi xếp lại [mảnh còn thiếu (lớn trước)] + [mảnh bị gỡ (diện tích giảm dần có nhiễu)] với MỌI orient.
// Trả bố cục mới và danh sách phần tử chưa đặt được.
static Layout lns_step(const Problem& pb, const Layout& B, const std::vector<int>& missing, std::mt19937_64& rng,
                       std::vector<int>& un_out) {
  std::uniform_real_distribution<double> U(0, 1);
  const double lams[3] = {0.0, 15.0, 30.0};
  Layout L2(&pb, lams[std::uniform_int_distribution<int>(0, 2)(rng)]);
  const double mx = std::max(1.0, B.maxx);
  bool tail = U(rng) < 0.7 || mx < 0.45 * pb.L;
  double xa, xb;
  if (tail) { xa = (0.35 + 0.40 * U(rng)) * mx; xb = 1e18; }
  else { double w = 0.30 * pb.L; xa = U(rng) * std::max(0.0, mx - w); xb = xa + w; }
  std::vector<int> removed;
  for (const auto& p : B.pl) {
    const Orient& o = pb.ors[p.o];
    double l = p.x / SCALE + o.rx0, r = p.x / SCALE + o.rx1;
    bool hit = tail ? (r > xa) : (r > xa && l < xb);
    if (hit) removed.push_back(o.type);
    else {
      L2.pl.push_back(p);
      L2.maxx = std::max(L2.maxx, r);
      L2.area += pb.types[o.type].area;
    }
  }
  double c0 = std::max(0.0, xa - 400.0);
  for (size_t ob = 0; ob < L2.cursor.size(); ++ob) L2.cursor[ob] = c0;   // vùng trái đã kín -> find() bỏ qua ngay
  std::vector<std::pair<double, int>> a, b;
  for (int t : missing) a.push_back({pb.types[t].area * (1.0 + 0.05 * (2 * U(rng) - 1)), t});
  for (int t : removed) b.push_back({pb.types[t].area * (1.0 + 0.15 * (2 * U(rng) - 1)), t});
  std::sort(a.begin(), a.end(), [](auto& x, auto& y) { return x.first > y.first; });
  std::sort(b.begin(), b.end(), [](auto& x, auto& y) { return x.first > y.first; });
  un_out.clear();
  for (auto& q : a) if (!L2.place(q.second)) un_out.push_back(q.second);
  for (auto& q : b) if (!L2.place(q.second)) un_out.push_back(q.second);
  return L2;
}

// thứ tự: phần tử lớn xen kẽ theo bộ (hoặc gom theo loại), nhiễu diện tích; mảnh nhỏ (< 3% A_set) luôn ở cuối.
// use_cl: mảnh gốc có siêu mảnh -> dùng tối đa số siêu mảnh (ghép chéo bộ), phần dư là mảnh đơn.
static std::vector<int> make_order(const Problem& pb, int T, std::mt19937_64& rng, double noise, bool by_set, bool use_cl,
                                   int& n_big_items) {
  std::uniform_real_distribution<double> U(0, 1);
  struct It { int t; double key, round; };
  std::vector<It> big, small;
  for (int b = 0; b < pb.n_base; ++b) {
    const Type& B = pb.types[b];
    int need = B.qty * T;
    std::vector<std::pair<int, int>> parts;            // (loại, số phần tử)
    if (use_cl && B.cluster >= 0) {
      int c = pb.types[B.cluster].cnt, k = need / c;
      if (k > 0) parts.push_back({B.cluster, k});
      if (need - k * c > 0) parts.push_back({b, need - k * c});
    } else parts.push_back({b, need});
    bool is_small = B.area < 0.03 * pb.A_set;
    for (auto& pr : parts) {
      double key = pb.types[pr.first].area * (1.0 + noise * (2 * U(rng) - 1));
      for (int i = 0; i < pr.second; ++i) {
        double round = by_set ? std::floor((double)i * T / pr.second) : 0.0;
        // (v7.2) nhiễu riêng từng bản sao: phá thế các bản sao cùng loại luôn đứng liền nhau (round giữ cấu trúc by_set)
        double ki = key * (1.0 + JITTER * (2 * U(rng) - 1));
        (is_small ? small : big).push_back({pr.first, ki, round});
      }
    }
  }
  auto cmp = [](const It& a, const It& b) { return a.round < b.round || (a.round == b.round && a.key > b.key); };
  std::stable_sort(big.begin(), big.end(), cmp);
  std::stable_sort(small.begin(), small.end(), cmp);
  std::vector<int> ord;
  for (auto& x : big) ord.push_back(x.t);
  for (auto& x : small) ord.push_back(x.t);
  n_big_items = (int)big.size();
  return ord;
}

static void mutate(std::vector<int>& ord, std::mt19937_64& rng, int n_big) {
  if (n_big < 2) return;
  std::uniform_int_distribution<int> P(0, n_big - 1);
  int r = std::uniform_int_distribution<int>(0, 2)(rng);
  if (r == 0) { int a = P(rng), b = P(rng); std::swap(ord[a], ord[b]); }
  else if (r == 1) {                                     // dời khối 2–4 phần tử lên trước
    int len = std::uniform_int_distribution<int>(2, 4)(rng);
    int a = P(rng); if (a + len > n_big) return;
    int b = std::uniform_int_distribution<int>(0, a)(rng);
    std::rotate(ord.begin() + b, ord.begin() + a, ord.begin() + a + len);
  } else {                                               // đảo 2 phần tử kề
    int a = P(rng); if (a + 1 < n_big) std::swap(ord[a], ord[a + 1]);
  }
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
  std::string in, out;
  double timeout = 60;
  int threads = 0, extra_angles = 0;
  uint64_t seed = 1;
  for (int a = 1; a < argc; ++a) {
    std::string s = argv[a];
    auto next = [&]() { return a + 1 < argc ? std::string(argv[++a]) : std::string(); };
    if (s == "--input") in = next();
    else if (s == "--output") out = next();
    else if (s == "--timeout") timeout = std::stod(next());
    else if (s == "--threads") threads = std::stoi(next());
    else if (s == "--seed") seed = std::stoull(next());
    else if (s == "--early-stop") EARLY_STOP = std::stoi(next()) != 0;
    else if (s == "--simplify") SIMPLIFY_E = std::stod(next());
    else if (s == "--extra-angles") extra_angles = std::stoi(next());
    else if (s == "--stall") STALL_S = std::stod(next());
    else if (s == "--p-byset") P_BYSET = std::stod(next());
    else if (s == "--k-cand") K_CAND = std::stoi(next());
    else if (s == "--w-width") W_WIDTH = std::stod(next());
    else if (s == "--clusters") USE_CLUSTERS = std::stoi(next());
    else if (s == "--lam") LAM_FIXED = std::stod(next());
    else if (s == "--jitter") JITTER = std::stod(next());
    else if (s == "--jostle") JOSTLE = std::stoi(next());
    else if (s == "--jostle-near") JOSTLE_NEAR = std::stod(next());
    else if (s == "--jostle-unfrac") JOSTLE_UNFRAC = std::stod(next());
    else if (s == "--adaptive-angles") ADAPTIVE_ANGLES = std::stoi(next());
    else if (s == "--max-orients") MAX_ORIENTS = std::stoi(next());
    else if (s == "--lns") LNS = std::stoi(next());
    else if (s == "--lns-near") LNS_NEAR = std::stod(next());
    else if (s == "--angle-split") ANGLE_SPLIT = std::stoi(next());
    else if (s == "--adaptive-min-time") ADAPTIVE_MIN_T = std::stod(next());
    else if (s == "--stop-file") STOP_FILE = next();
  }
  if (in.empty() || out.empty()) {
    std::cerr << "usage: nfp_solver --input task.json --output out.json --timeout S --threads N [--early-stop 1]\n";
    return 2;
  }
  const double t0 = now_s(), t_end = t0 + timeout;
  G_TIMEOUT = timeout;
  G_END_WALL = t_end;
  G_EXT_STOP.store(false);
  G_LAST_STOP_CHK.store(t0);
  if (threads > 0) omp_set_num_threads(threads);
  json J;
  { std::ifstream f(in); f >> J; }
  Problem pb = load_problem(J, extra_angles);
  json cl_log = json::array();
  if (USE_CLUSTERS) build_clusters(pb, cl_log);
  bool any_cl = false;
  for (int b = 0; b < pb.n_base; ++b) if (pb.types[b].cluster >= 0) any_cl = true;
  build_nfps(pb);
  const double t_nfp = now_s() - t0;
  std::cerr << "[TTB_V7] nfp_done t=" << std::fixed << std::setprecision(3) << t_nfp << std::endl;

  std::mutex mu;
  Trial best;                                  // kỷ lục chung (n lớn nhất, rồi max_x nhỏ nhất)
  best.n = 0;
  std::atomic<int> g_best(0);
  std::atomic<bool> stop(false);
  std::atomic<long> trials(0), jostle_calls(0), jostle_wins(0), jostle_maxx(0), lns_calls(0), lns_improve(0), lns_wins(0);
  double t_last = now_s(), near = 0.0;         // near: tỉ lệ diện tích bộ đích xếp được ở lượt hụt tốt nhất
  json timeline = json::array();
  std::vector<int> wins_cl(2, 0);
  const int n_upper = pb.n_upper;

  auto publish = [&](const Trial& r, bool cl) {
    std::lock_guard<std::mutex> g(mu);
    if (r.n > best.n || (r.n == best.n && r.maxx < best.maxx - 1e-6)) {
      if (r.n > best.n) {
        t_last = now_s(); near = 0.0;
        double dt = now_s() - t0;
        timeline.push_back({dt, r.n, cl});
        wins_cl[cl ? 1 : 0]++;
        std::cerr << "[TTB_V7] t=" << std::fixed << std::setprecision(3) << dt << " n=" << r.n << std::endl;
      }
      best = r;
      g_best = best.n;
      if (best.n >= n_upper) stop = true;
    }
  };
  auto report_near = [&](int T, double area) {
    std::lock_guard<std::mutex> g(mu);
    if (T == best.n + 1) near = std::max(near, area / (T * pb.A_set));
  };

#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    TL_USE_EXTRA = !ANGLE_SPLIT || (tid % 4 == 1 || tid % 4 == 2);
    std::mt19937_64 rng(seed * 1000003ULL + 7919ULL * tid);
    std::uniform_real_distribution<double> U(0, 1);
    const bool use_cl = any_cl && (USE_CLUSTERS == 2 || (USE_CLUSTERS == 1 && tid % 2 == 1));
    const double lams[4] = {0.0, 10.0, 20.0, 35.0};       // (v7.2) lam = 0: luôn có luồng BLF thuần
    const double lam = LAM_FIXED >= 0 ? LAM_FIXED : lams[(tid / 2) % 4];
    int nbi = 0;
    // 1) tìm nhị phân số bộ khả thi
    auto check_ext_stop = [&]() {
      if (nfp_should_abort()) stop = true;
    };
    int lo = 0, hi = n_upper + 1;
    int T = std::max(1, (int)(0.8 * n_upper));
    while (hi - lo > 1 && !stop && now_s() < t_end) {
      check_ext_stop();
      auto ord = make_order(pb, T, rng, 0.05 + 0.1 * U(rng), U(rng) < P_BYSET, use_cl, nbi);
      Trial r = run_trial(pb, ord, std::max(lo, g_best.load()), lam);
      trials++;
      if (r.n >= T) { publish(r, use_cl); lo = T; } else { hi = T; }
      lo = std::max(lo, g_best.load());
      T = (lo + hi) / 2;
      if (T <= lo) T = lo + 1;
      if (T >= hi) break;
    }
    if (tid == 0) {
      std::lock_guard<std::mutex> g(mu);
      std::cerr << "[TTB_V7] init_done t=" << std::fixed << std::setprecision(3) << (now_s() - t0)
                << " best=" << best.n << std::endl;
    }
    // 2) cải thiện: nhắm best+1, SA trên thứ tự (đánh giá bằng diện tích xếp được khi hụt)
    std::vector<int> cur; double cur_sc = -1; int cur_T = -1, cur_nbi = 0;
    double temp = 0.02;
    while (!stop && now_s() < t_end) {
      int Tg = g_best.load() + 1;
      if (Tg > n_upper) break;
      if (Tg != cur_T || cur.empty() || U(rng) < 0.05) {
        cur = make_order(pb, Tg, rng, 0.25 * U(rng), U(rng) < P_BYSET, use_cl, cur_nbi);
        cur_T = Tg; cur_sc = -1;
      }
      std::vector<int> cand = cur;
      if (cur_sc >= 0) { int m = 1 + (int)(U(rng) * 3); for (int k = 0; k < m; ++k) mutate(cand, rng, cur_nbi); }
      Layout Lk(&pb, lam);
      std::vector<int> un;
      Trial r = run_trial(pb, cand, Tg - 1, lam, &Lk, &un);
      trials++;
      if (r.n >= Tg) {
        if (JOSTLE) {                                    // (v7.2) kỷ lục mới: jostle để giảm maxx
          jostle_calls++;
          if (jostle(pb, Lk, 2)) {
            Trial r2 = finalize(pb, Lk);
            if (r2.n >= r.n && r2.maxx < r.maxx - 1e-6) { r = std::move(r2); jostle_maxx++; }
          }
        }
        publish(r, use_cl); cur.clear(); continue;
      }
      double sc = r.area / (Tg * pb.A_set);
      // (v7.3) NFP-LNS: hụt sát -> chạy trọn thứ tự (không dừng sớm) để có đúng tập còn thiếu, rồi 3–6 bước LNS
      if (LNS && sc >= LNS_NEAR) {
        Layout Bf(&pb, lam);
        std::vector<int> unf;
        run_trial(pb, cand, -1, lam, &Bf, &unf);
        trials++;
        int steps = 3 + (int)(U(rng) * 4);
        bool won = false;
        for (int k = 0; k < steps && !stop && now_s() < t_end; ++k) {
          std::vector<int> un2;
          Layout L2 = lns_step(pb, Bf, unf, rng, un2);
          lns_calls++;
          Trial r2 = finalize(pb, L2);
          if (r2.n >= Tg) { lns_wins++; publish(r2, use_cl); won = true; break; }
          if (L2.area > Bf.area + 1e-6) { lns_improve++; Bf = std::move(L2); unf = std::move(un2); }
        }
        if (won) { cur.clear(); continue; }
      }
      // (v7.2) hụt rất sát: jostle mở khe rồi thử đặt lại các phần tử còn thiếu của bộ Tg
      if (JOSTLE && sc >= JOSTLE_NEAR && !un.empty() && (int)un.size() <= std::max(8, (int)(JOSTLE_UNFRAC * cand.size()))) {
        jostle_calls++;
        if (jostle(pb, Lk, 1)) {
          for (int t : un) Lk.place(t);
          Trial r2 = finalize(pb, Lk);
          if (r2.n >= Tg) { jostle_wins++; publish(r2, use_cl); cur.clear(); continue; }
        }
      }
      report_near(Tg, r.area);
      if (cur_sc < 0 || sc > cur_sc || U(rng) < std::exp((sc - cur_sc) / temp)) { cur = cand; cur_sc = sc; }
      temp = std::max(0.002, temp * 0.995);
      check_ext_stop();
      if (EARLY_STOP && tid == 0) {
        std::lock_guard<std::mutex> g(mu);
        if (best.n > 0 && now_s() - t_last > STALL_S && near < NEAR_KEEP) stop = true;
      }
    }
  }

  // (v7.3) lưới an toàn: hết giờ ngay sau khi dựng NFP (đề lớn, timeout ngắn) -> vẫn chạy 1 lượt BLF trọn thứ tự
  if (best.n == 0) {
    std::mt19937_64 rng(seed);
    int nbi = 0, T = std::max(1, (int)(0.8 * n_upper));
    auto ord = make_order(pb, T, rng, 0.05, true, false, nbi);
    Trial r = run_trial(pb, ord, -1, 15.0);
    trials++;
    if (r.n > 0) best = r;
  }
  json res;
  res["n"] = best.n;
  json arr = json::array();
  for (const auto& q : best.pcs) {
    const Type& t = pb.types[q.base];
    if (t.circle) arr.push_back({{"set_id", q.set_id}, {"piece_id", t.id}, {"cx", q.x}, {"cy", q.y}});
    else {
      double c = std::cos(q.th), s = std::sin(q.th);
      arr.push_back({{"set_id", q.set_id}, {"piece_id", t.id}, {"theta", q.th},
                     {"tx", q.x - (c * t.c0x - s * t.c0y)}, {"ty", q.y - (s * t.c0x + c * t.c0y)}});
    }
  }
  res["placements"] = arr;
  res["stats"] = {{"nfp_build_s", t_nfp}, {"n_orients", pb.NO}, {"trials", trials.load()}, {"best_maxx", best.maxx},
                  {"time", now_s() - t0}, {"n_upper", n_upper}, {"timeline", timeline}, {"near", near},
                  {"clusters", cl_log}, {"n_clusters", (int)cl_log.size()}, {"jostle_calls", jostle_calls.load()},
                  {"jostle_wins", jostle_wins.load()}, {"jostle_maxx", jostle_maxx.load()},
                  {"lns_calls", lns_calls.load()}, {"lns_improve", lns_improve.load()}, {"lns_wins", lns_wins.load()},
                  {"adaptive_extra", pb.adaptive_extra}, {"wins_single_cluster", wins_cl}};
  std::ofstream f(out);
  f << std::setprecision(17) << res.dump();
  return 0;
}
