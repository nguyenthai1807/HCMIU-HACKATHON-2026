# nesting-py race9: bản đạt 81,65% (set 000–250)

Thư mục này là bản solver tốt nhất của nhóm, chạy bằng `python main.py --solver v29`.

## Kết quả

Số liệu lấy từ `outputs/race9_000_250/summary.csv` và `outputs/race9_751_999/summary.csv`. Mỗi file chạy tối đa 110 giây, dùng 14 worker.

| Tập đề | Số file | Số bộ xếp được / cận trên | Hiệu suất TB | Thời gian TB | Thời gian lớn nhất | Hợp lệ (safe + official) |
|---|---|---|---|---|---|---|
| set_000000–000250 | 251 | 4753 / 5638 | **81,65%** | 19,76 s | 79,57 s | 251/251 |
| set_000751–000999 (tập kiểm tra, không dùng để chỉnh tham số) | 249 | 4684 / 5569 | 81,45% | 19,37 s | 72,38 s | 249/249 |

## Pipeline

1. **Pha 1, lõi v29x:** sinh các bố cục trực giao theo cột và theo dải, rồi tách chồng lấn (overlap separation). Nếu sau 15 giây không cải thiện thì dừng sớm (`--stall 15`).
2. **Pha 2, `core_solver`:** khi còn khả năng xếp thêm, thử chèn bộ thứ n+1.
3. **Pha 3, NFP xoay tự do:** chạy v7.3 song song với v10 và core. Pha này chỉ bật khi đề vượt qua một cổng hình học (geometric gate), vì với đề hợp xếp cột thì nó tốn thời gian mà không tăng kết quả.

Mọi lời giải đều được kiểm lại bằng `src/checker.py` ở cả hai chế độ, `safe` và `official`, trước khi ghi ra file.

## Build (Windows, MSVC)

Mở shell đã nạp môi trường MSVC (`VsDevCmd.bat -arch=x64`), rồi chạy:

```bat
cmake -S cpp_core -B cpp_core/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_core/build --config Release --target nfp_solver core_solver -j
```

CMake tự tải Clipper2 và nlohmann/json bằng FetchContent.

Lõi v29 và v29x (file .exe đặt trong `exe_ab/`):

```bat
mkdir exe_ab
cd cpp_core\third_party\v29
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /FI msvc_shim29.h solver.cpp /Fe:..\..\..\exe_ab\v29.exe
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /FI msvc_shim29.h solver_v29x.cpp /Fe:..\..\..\exe_ab\v29x.exe
```

`build.bat` trong thư mục đó là script nhóm dùng trên máy mình, có đường dẫn tuyệt đối, nên cần sửa lại trước khi dùng.

Lõi v10 (đặt tại `exe_ab/v10.exe`):

```bat
cd cpp_core\third_party
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /FI msvc_shim.h v10_contact_compact4.cpp /Fe:..\..\exe_ab\v10.exe
```

## Chạy

```bat
pip install -r requirements.txt
python main.py --solver v29 --input data --output outputs/run --timeout 110 --workers 14
```

Test: `python -m pytest -q`. Ba test `test_v29_exe_present`, `test_v29_valid_and_events` và `test_race_constrained_skips_v10` cần các file .exe ở trên. Nếu chưa build thì ba test này sẽ báo lỗi. Trên máy đã build đủ thì toàn bộ test đều qua.

## Nguồn gốc mã

- `cpp_core/third_party/v29/solver.cpp` lấy từ branch `hoangvuong-v29-substrip` của repo này. `solver_v29x.cpp` là bản sao có sửa, thêm tùy chọn `--stall`. File gốc được giữ nguyên.
- `cpp_core/third_party/v10_contact_compact4.cpp`: engine v10 của đồng đội nguyenthai1807.
- Clipper2 (Angus Johnson, Boost Software License 1.0) và nlohmann/json (MIT) là thư viện bên thứ ba, được tải lúc build và không nằm trong repo.
- Phần Python (pipeline, checker, các pha 2–3) và các script trong `agent_sync/` do nhóm viết.

## Sử dụng AI có trách nhiệm

Nhóm dùng hai công cụ AI: **Claude Opus 5.5** (Anthropic) và **Gemini Neon** (Google). Hai công cụ này hỗ trợ viết code C++/Python, phân tích thuật toán và đề xuất thử nghiệm. Cách nhóm dùng chúng:

- **Không tin kết quả khi chưa kiểm.** Mọi bố cục AI giúp sinh ra đều phải qua `src/checker.py` ở cả hai chế độ `safe` và `official`. Bảng kết quả ở trên chỉ tính các file hợp lệ: 251/251 và 249/249.
- **Kiểm tra trên tập chưa từng thấy.** Tham số chỉ được chỉnh trên đề 000–250. Tập 751–999 chỉ dùng để chạy kiểm tra, nhờ đó con số 81,65% không phải do khớp quá mức (overfit) vào một tập đề.
- **Đo lại thay vì nghe theo.** Mỗi đề xuất của AI được chạy benchmark (`agent_sync/bench_*.py`, `sweep_*.py`, `probe_*.py`). Đề xuất nào không làm tăng kết quả thực tế thì bị bỏ, ví dụ Pha 3 chỉ được bật sau một cổng hình học.
- **Đối chiếu giữa hai công cụ.** Việc được giao cho Claude và Gemini qua file trong `agent_sync/`, và kết quả của bên này được bên kia hoặc thành viên nhóm kiểm lại trước khi gộp.
- **Ghi rõ nguồn.** Mã của đồng đội và của bên thứ ba được ghi tên tác giả và giấy phép. Khi cần sửa thì nhóm sửa trên bản sao, không sửa đè file gốc.
- **Con người quyết định.** Nhóm chọn hướng thuật toán, chọn bản nộp và chịu trách nhiệm về kết quả. AI chỉ là công cụ hỗ trợ.
- **Không đưa dữ liệu nhạy cảm cho AI.** AI chỉ được xem đề benchmark công khai và mã nguồn của nhóm, không được xem mật khẩu, token hay thông tin cá nhân.
