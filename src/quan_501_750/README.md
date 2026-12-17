# Cụm dữ liệu 501 – 750 (Nguyễn Anh Quân)

## Kết quả đạt được trên 250 tập (`set_000501` – `set_000750`)
- **Hợp lệ (`checker.py` & C++ verifier):** `250 / 250` (`100%`, `min_gap >= 1.0010 mm`)
- **Tổng số bộ hoàn chỉnh (`Tổng n`):** `4684 / 5639` (`% Trần = 83.06%`)
- **Tỉ lệ dùng vải trung bình:** `80.73%` (`178 / 250` tập đạt `> 80%`)
- **Thời gian chạy trung bình:** `11.62 giây/tập` (nhanh nhất trong 4 cụm dữ liệu)

## Các công nghệ & bộ giải chính trong `src/quan_501_750/`
1. **`sparrow_v15.hpp` + `nfp_exact.hpp` + `v15_solver.cpp`**:
   - Bộ tăng tốc kiểm tra chồng lấn 16 dải ngang (`16-slab proxy`) kết hợp chia thùng theo trục Y (`exactPolySepFast15`) đạt `50k–120k` vòng lặp/giây.
   - Danh mục ghép cặp chính xác theo `No-Fit Polygon` (`probePairNFP`) + quy hoạch cột động đa trọng số (`Multi-Weight DynCol`) + nén dải `Wave-Push SA/GLS` đồng bộ đa luồng (`Relay SparrowV15`).
2. **`v15_fast_retime.cpp` (Tiered Early-Stop)**:
   - Phân tầng `Tier 1 (Ortho) -> Tier 2 (MinRect + NFP Pairs) -> Tier 3 (Relay SparrowV15 + OverflowRuin)` với cơ chế dừng sớm ngay khi xác nhận nghiệm hợp lệ đạt mục tiêu, kéo thời gian chạy trung bình toàn cụm từ `40.75s` xuống dưới `12s`.
3. **`v16_solver.cpp` & `v17_warm_sparrow.cpp`**:
   - Mở rộng ngân hàng góc xoay chéo `45°` + tinh chỉnh góc vi mô (`±2°, ±4.5°`) quanh nghiệm mồi (`Hybrid Warm-Start`) và nén tỷ lệ ngang toàn cục (`Global Horizontal Squeeze`).
4. **`v30/solver_v30.cpp` (`Relay-Ratchet Super-Sparrow`)**:
   - Kế thừa kiến trúc `Sub-strip + SheetBitset` của `v29`, bổ sung cơ chế chốt mốc trung gian không va chạm (`Relay-Ratchet`) giữa 12 luồng Sparrow, mở rộng `28` cặp ghép chéo (`cross-pairs`) + `18` dải ghép khác loại (`hetero-strips`) và tối ưu tần suất `LNS Blocker Cavity Rescue` nhanh gấp 50 lần.

## Biên dịch nhanh (C++17 / OpenMP / Pthreads)
```bash
# V15 / V15-Fast / V17 (Exact-NFP + Relay SparrowV15)
g++ -O3 -std=c++17 -fopenmp -I src/quan_501_750 -I src/quan_501_750/benchmark src/quan_501_750/v15_solver.cpp -o v15_solver
g++ -O3 -std=c++17 -fopenmp -I src/quan_501_750 -I src/quan_501_750/benchmark src/quan_501_750/v15_fast_retime.cpp -o v15_fast_retime
g++ -O3 -std=c++17 -fopenmp -I src/quan_501_750 -I src/quan_501_750/benchmark src/quan_501_750/v17_warm_sparrow.cpp -o v17_warm_sparrow

# V30 Relay-Ratchet Super-Sparrow
g++ -O3 -std=c++17 -pthread src/quan_501_750/v30/solver_v30.cpp -o solver_v30
```
