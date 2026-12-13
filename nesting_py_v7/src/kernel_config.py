"""kernel_config.py — Các khe dẫn xuất từ ProblemSpec, dùng chung cho lõi hình học.
Giá trị mặc định ứng với khe dao 1 mm; geometry_kernel.configure(spec) ghi đè theo đề (gọi trong MỌI tiến trình)."""


class _Cfg:
    gap = 1.0
    half_gap = 0.5005        # nới mỗi mảnh: 2 mảnh nới không giao => cách nhau >= gap + 0.001
    compact_gap = 1.0005     # khe tối thiểu khi nén / kiểm tra vector
    pair_gap = 1.002         # khe trong siêu mảnh ghép cặp


CFG = _Cfg()
