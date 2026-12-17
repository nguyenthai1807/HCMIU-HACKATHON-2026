# Giác sơ đồ cắt vải — IT Hackathon 2026 (Python)

Giai đoạn 1: khung dự án, checker, SVG, baseline. Giai đoạn 2–3: `src/solver_optimized.py` (BLF đa góc trên lưới bảo thủ + tìm kiếm đa tiến trình + nén chính xác).

## Cài đặt

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt    # numpy, shapely, numba, pytest
git clone https://github.com/miqua2308/ITHackathon.git data/ITHackathon   # 1000 file đề mẫu
```

## Chạy

```bash
python main.py --warmup                               # biên dịch numba vào cache (1 lần, ~10-20 s)
python -m pytest -q                                   # kiểm thử checker + pipeline + solver tối ưu
python main.py data/set_000000.json --solver optimized --workers 14 --timeout 115
python main.py data/set_000000.json                   # 1 file -> outputs/set_000000.out.json + .svg
python main.py --batch data/ITHackathon/train --start 0 --end 250 --workers 16
                                                      # hàng loạt -> outputs/summary.csv
```

## Cấu trúc

| File | Vai trò |
| --- | --- |
| `main.py` | Đọc JSON -> giải -> ghi output -> đọc lại file và kiểm tra -> vẽ SVG; chế độ hàng loạt dùng `ProcessPoolExecutor` |
| `src/geometry.py` | Đọc đề, diện tích, phép xoay, hộp bao nhỏ nhất, đa giác bao ngoài hình tròn |
| `src/checker.py` | Kiểm định float64 theo đúng cách checker BTC; chế độ `safe` (khe >= 1.0001) và `official` |
| `src/visualizer.py` | Xuất SVG, lật trục y cho đúng hệ tọa độ đề |
| `src/solver_baseline.py` | Xếp hộp bao theo kệ (FFDH), khe 1.001 mm |
| `src/raster_blf.py` | Lõi numba: mặt nạ lưới bảo thủ (nới 0.5005 mm), tìm vị trí Bottom-Left có nhảy bước |
| `src/solver_optimized.py` | Đa tiến trình: mỗi tiến trình thử liên tục "xếp kỷ lục + 1 bộ" với thứ tự/góc xáo trộn |
| `src/compaction.py` | Nén cục bộ chính xác bằng shapely (khe về 1.0005 mm) + thử nhét thêm bộ trọn vẹn |
| `tests/` | Ca biên (khe 1.0/0.9999, chữ thập, lồng nhau, hõm chữ U, lật, biến dạng, hình tròn) + so chéo với Shapely |

## Quy tắc an toàn đã cài sẵn

- Output in 10 chữ số thập phân, sau đó **đọc lại chính file đã ghi** để kiểm tra.
- Có bộ lỗi thì bỏ các bộ đó, đánh số lại và ghi lại (không để mất cả lời giải).
- Mảnh cách mép vải 1e-5 mm, khe giữa mảnh 1.001 mm.
- Checker không dùng Shapely cho hình tròn (đa giác 64 cạnh của Shapely hụt vào trong r·(1−cos(π/64)), ~0.6 mm với r = 500).

## Solver tối ưu hoạt động thế nào

1. **Mặt nạ lưới bảo thủ** (ô 1 mm): mỗi mảnh ở mỗi góc được nới 0.5005 mm + nửa đường chéo ô; ô nào đa giác nới chạm vào đều bị đánh dấu. Hai mặt nạ không trùng ô ⇒ hai mảnh thật cách nhau ≥ 1.001 mm, không phụ thuộc làm tròn.
2. **Bottom-Left nhanh**: lưới lưu số ô trống/ô bận liên tiếp theo mỗi cột, mặt nạ lưu dạng đoạn theo cột. Gặp ô bận thì nhảy qua cả khối, và nhớ vị trí lần trước (lưới chỉ đầy thêm nên vị trí BL không bao giờ lùi). Một lượt xếp ~300–500 mảnh mất ~1 s.
3. **Góc xoay**: 0/90/180/270° + 4 góc của hộp bao nhỏ nhất (+8 góc đều ở một nửa số tiến trình). Mỗi mảnh chọn góc cho điểm BL trái nhất.
4. **Tìm kiếm đa tiến trình** (`ProcessPoolExecutor`): pha 1 tăng dần số bộ mục tiêu; pha 2 liên tục thử "kỷ lục + 1" với thứ tự diện tích có nhiễu, tập góc ngẫu nhiên, đôi khi xếp theo từng bộ.
5. **Hậu xử lý chính xác**: trượt từng mảnh sang trái/xuống (tìm nhị phân, khoảng cách shapely ≥ 1.0005 mm), tô lại lưới từ vị trí thật rồi thử nhét thêm bộ trọn vẹn. Mỗi bước phải qua checker mới được giữ; cuối cùng `main.py` ghi file, đọc lại và kiểm tra lần nữa.

Đã thử và bỏ (kém hơn trên 21 file mẫu): tiêu chí "mép phải nhỏ nhất" (−6% số bộ), khối lặp 1–3 bộ (−17% đến −33%), 16 góc đều (chậm gấp đôi, −3%).

## Bản p4 (8/12): nâng cấp theo 2 file md mới

Bản cũ được lưu ở `src/legacy_p23/`. Mọi tham số mới truyền qua `solver_optimized.solve(problem, time_limit, workers, **kw)`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `pair_mode` | 2 | 0: tắt ghép cặp; 1: cặp cạnh tranh với mảnh đơn; 2: ưu tiên cặp khi vừa |
| `crit`, `lam` | 3, 30 | crit 3: điểm = x − lam × tỉ lệ ô viền tiếp xúc (mảnh khác hoặc mép vải) |
| `topk` | 1 | số ứng viên mỗi góc (top-K trong cửa sổ 20 mm) |
| `r` | 1.0 | bước lưới; 0.5 chính xác hơn nhưng chậm khoảng 5 lần |
| `tile_frac` | 0.0 | tỉ lệ worker chạy Tile Mode (k = 1, 2, 3 theo mật độ) |
| `hill` | False | Pha 2 hill-climbing từ (order, allowed) tốt nhất |
| `compact_dirs`, `micro_rot` | 4, True | nén 4 hướng + xoay vi mô ±1.5° |
| `add_r` | 1.0 | lưới đề xuất khi thêm bộ (mỗi vị trí đều kiểm tra vector chính xác) |

Kết quả 000–250 ở 12 s, 4 lõi: n = 4486/5638, dùng vải trung bình 77.22%, 251/251 hợp lệ, chậm nhất 11.13 s (`outputs/p4_000_250_12s.csv`).

## Bản v5 (9/12): kiến trúc 4 lớp

```
nesting-py/
├── main.py                  # LỚP 4: --input --output --workers --timeout --svg --solver {v5,optimized,baseline}
├── src/
│   ├── problem.py           # LỚP 1: ProblemSpec (L, W, gap, allowed_angles(), forbidden_zones)
│   ├── checker.py           #        kiểm định, đọc mọi ràng buộc từ ProblemSpec
│   ├── geometry_kernel.py   # LỚP 2: giao diện hình học (RasterGrid, VectorEngine, cụm siêu mảnh)
│   ├── kernel_config.py     #        khe dẫn xuất từ ProblemSpec (configure(spec))
│   ├── raster_blf.py        #        cài đặt raster numba (RLE theo cột, top-K, tiếp xúc)
│   ├── compaction.py        #        cài đặt vector (nén đa hướng, VectorBLF, thêm bộ)
│   ├── pairing.py           #        cặp / spoon-stacking 2–4 mảnh
│   ├── solver_v5.py         # LỚP 3: engine tối ưu (chỉ gọi problem + geometry_kernel)
│   ├── solver_optimized.py  #        bản p4 (giữ để so sánh)
│   ├── visualizer.py        # LỚP 4: SVG
│   └── legacy_p23/          #        bản p2–3
└── tests/                   # 24 test
```

Ràng buộc mới cho Chung kết chỉ cần thêm vào JSON đề (không sửa thuật toán):
`"gap": 1.0`, `"forbidden_zones": [[[x, y], ...], ...]`, mỗi mảnh `"allowed_angles": [0, 180]` (độ), `"zone_gap"`.

Kiểm chứng nhanh 3 ca khó (20 s mỗi ca), rồi cả tập:
```
python main.py --input data/set_000048.json --output outputs/ --timeout 20 --workers 14 --svg
python main.py --input data/set_000223.json --output outputs/ --timeout 20 --workers 14 --svg
python main.py --input data/set_000167.json --output outputs/ --timeout 20 --workers 14 --svg
python main.py --input path/to/train --start 0 --end 250 --output outputs/ --timeout 20 --workers 14
```
Tham số v5 (solver_v5.solve): `r` (1.0 | "auto"), `cl_mode`, `crit`, `lam`, `tiling`, `lns`, `search_frac`, `mix`.
Đo ở 20 s / 4 lõi trên 24 file (3 ca khó + 21 mẫu): p4 371 bộ, v5 370, v5 không LNS/tiling 371,
v5 r="auto" kém hẳn (r = 0.4 chậm, nhiều lượt bị cắt). Tiling thắng 0/24, LNS chưa cải thiện được bộ nào.

## Bản v6 (9/12): Pha 1 Python + lõi C++ (thử nghiệm)
`--solver v6`: chạy `solver_v5` ~25% thời gian (tối đa 20 s) để có lời giải nền n0, rồi giao phần còn lại cho
`cpp_core/core_solver` (C++17, Clipper2, OpenMP): **nén dải** (co hoành độ rồi gỡ chồng lấn bằng GLS) và khi
dải đủ ngắn thì **chèn thêm 1 bộ** và gỡ chồng lấn. Kết quả từ C++ luôn được checker (chế độ safe) kiểm lại;
sai, lỗi hay thiếu file thực thi thì tự lùi về n0, nên v6 không bao giờ cho lời giải hỏng.

Build lõi C++ (cần CMake ≥ 3.16, trình biên dịch C++17; lần đầu tự tải Clipper2 + nlohmann/json):
```
cmake -S cpp_core -B cpp_core/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_core/build --config Release -j
python main.py --solver v6 --input data/set_000000.json --timeout 110
```
Tham số riêng của lõi: `--simplify` (mm, sai số rút gọn đa giác bảo thủ, mặc định 0.25), `--shrink-frac`
(phần thời gian nén dải trước khi chèn, mặc định 0.15), `--ins-slice` (s, mỗi lát GLS chèn, mặc định 12; trạng thái
chồng lấn thấp nhất được kế thừa sang lát sau thay vì reset).
Pha 1 của v6: 40% thời gian (tối đa 40 s) khi `--timeout` ≥ 60, ngược lại 25% (tối đa 20 s).
Đo 110 s/4 nhân trên 8 file (048, 223, 167, 000, 012, 024, 036, 060): v6 126 bộ, v5 125 bộ
(lõi thêm +1 bộ ở 000 và 012; thua 1 bộ ở 223 vì Pha 1 ngắn hơn). Số liệu: `outputs/v6_bench/`.
Có thể trỏ thẳng file thực thi qua biến môi trường `NESTING_CORE`.

Các thay đổi Pha 1 trong file md v6 (r="auto" cho mọi tiến trình, `small_uniform=12`, `p_set=0.75`,
`item_noise`, tiling r=0.5 + cụm, hậu xử lý r=0.5) được cài thành **tuỳ chọn**, không bật mặc định vì đo
ở 20 s/4 nhân cho kết quả xấu hơn (xem báo cáo trong thread).

### v6.1 (9/12): over-length, jostle, lọc va chạm nhanh, quy tắc an toàn
- Lõi C++: lọc va chạm nhanh (giao cạnh + điểm trong đa giác) trước khi gọi Clipper (+34% bước/giây),
  rút gọn bảo thủ `--simplify 0.5`. Chế độ over-length (nạp `overlength_placements`, co dải về L, kế thừa trạng thái,
  jostle phải/trái khi kẹt) có sẵn nhưng TẮT mặc định (`solve(..., overlength=True)` để bật): đo trên 5 file không thêm
  được bộ nào, còn chèn thẳng + GLS kế thừa thì có.
- `solver_v6.solve`: ca `n_upper < 16` (ít bộ, mảnh lớn: 048/167/223…) chạy v5 TRỌN thời gian vì lõi chưa từng thêm
  bộ ở nhóm này mà cắt giờ v5 thì có lúc thua. Ca còn lại: Pha 1 25% (tối đa 25 s), phần còn lại cho lõi C++.
  `parallel_v5=True`: v5 tìm tiếp song song với lõi (chia đôi luồng) — trên 4 nhân kém hơn nên tắt mặc định.

### Dừng sớm thông minh (9/12, tie-breaker thời gian) — bật trong `--solver v6`
- v5 (bên trong v6): dừng tìm kiếm khi đứng yên 10 s (sau ít nhất 12 s), TRỪ KHI lượt thử tốt nhất đã xếp được
  ≥ 96% diện tích bộ đích (tín hiệu "còn hy vọng": set_000223 đạt 98% rồi tìm ra bộ thứ 9 ở giây 76; 11 file ít bộ
  không thêm được bộ đều ≤ 96.8%). Hậu xử lý sau khi dừng sớm: tối đa 4 s. `--solver v5` giữ nguyên hành vi cũ.
- Lõi C++: dừng ngay khi đạt n_upper; dừng khi chồng lấn nhỏ nhất của lát GLS (từ lát 2) > 5000 mm² hoặc
  > 0.75 lần lát trước (ca thành công giảm ~0.1–0.6 lần mỗi lát). `--no-early-stop` để tắt.
- Đo 25 file, 4 nhân: tổng thời gian 2683 s → 1212 s (−55%), n 349 → 347. Hai bộ chênh (000, 228) do lõi C++
  ngẫu nhiên lần này không chèn được (228 vẫn chạy tới 104 s, không bị dừng sớm). Số liệu:
  `outputs/v6_bench/early_stop_vs_full_110.csv`. Tắt: `solver_v6.solve(..., early_stop=False)`.

## Bản v7 (9/12, thử nghiệm): lõi NFP chính xác `cpp_core/nfp_solver.cpp`
- NFP = A ⊕ (−B) bằng Clipper2 MinkowskiSum (số nguyên 0.1 µm, giữ khe lõm), tính trước song song; vùng khả thi
  = IFP ∩ cửa sổ − ∪ NFP lân cận (FillRule::Positive), đặt theo mép trái nhỏ nhất qua mọi góc ứng viên
  (0/90/180/270 + 4 góc trục OBB, hoặc allowed_angles). Tìm kiếm nhị phân n + SA trên thứ tự đặt, đa luồng OpenMP,
  dừng sớm `--early-stop 1`. Không còn sai số lưới; mọi lời giải đều qua checker safe.
- `python main.py --solver v7 ...` (build target `nfp_solver` cùng lệnh cmake ở trên). Lỗi/thiếu -> tự chạy v5.
- Đo 110 s/4 nhân, 8 file: v7 122 bộ, v5 125 (thua ở 223: 8/9, 012: 21/22, 036: 22/23). Lý do chính: chưa có
  ghép cặp/cụm mảnh và tiêu chí tiếp xúc như v5, chỉ dùng BLF thuần. Số liệu: `outputs/v6_bench/r7_v7_110.csv`.

## Bản v7.1 (9/12, thử nghiệm): NFP + ghép cụm + điểm tiếp xúc
- `nfp_solver.cpp` thêm: ghép cụm bằng NFP chính xác (cặp 180°, cặp cùng chiều, chồng 4 mảnh khi solidity < 0.65;
  giữ cụm nếu độ lấp đầy tăng >= 8% và cạnh dài <= 0.6 W; cụm dùng góc 0/90/180/270). Nửa số luồng dùng cụm, nửa dùng mảnh lẻ.
- Chọn vị trí: xét 12 đỉnh khả thi trái nhất, điểm = (x + 0.35*rộng) - lam*tiếp xúc (mép vải + mảnh lân cận trong gap+3 mm),
  lam 15/25/40 theo luồng. Cờ: `--k-cand --w-width --clusters --lam`. Early stop giữ nguyên.
- 110 s/4 nhân, 8 file: v7.1 124 bộ, v7 122, v5 125; util TB 74.66% (v7 73.80%). Gỡ lại 012 (22) và 036 (23);
  còn thua v5 ở 223 (8/9). Vẫn để thử nghiệm, v5/v6.1 là mặc định. Số liệu: `outputs/v6_bench/r71_v71_110.csv`.
