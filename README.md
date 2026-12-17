<div align="center">

# TesseraX

### A Multi-Stage Hybrid Engine for Continuous-Rotation 2D Irregular Garment Nesting

[![C++17](https://img.shields.io/badge/C%2B%2B-17%20Multi--Core-00599C?style=flat-square&logo=cplusplus)](./solver.cpp)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./web/server.py)
[![Validated](https://img.shields.io/badge/Verified-1000%20%2F%201000%20VALID-10B981?style=flat-square)](#benchmark-results-1000-official-datasets)
[![Avg Util](https://img.shields.io/badge/Mean%20Utilization-81.52%25-0EA5E9?style=flat-square)](#benchmark-results-1000-official-datasets)
[![Ceiling](https://img.shields.io/badge/Ceiling%20Ratio-84.05%25-6366F1?style=flat-square)](#benchmark-results-1000-official-datasets)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](./LICENSE)

**TesseraX** solves fixed-sheet 2D irregular garment marker making (`6000 × 1500 mm`, free continuous rotation `[0, 2π)`, no mirroring, exact kerf `g ≥ 1.0 mm`, double-precision tolerance `ε = 10⁻⁶ mm`, `≤ 120 s/file`) — maximizing complete garment sets `n` while guaranteeing **100% exact `float64` geometric validity**.

[30-Second Overview](#30-second-overview) &bull; [Benchmark Results](#benchmark-results-1000-official-datasets) &bull; [How It Works](#how-tesserax-works) &bull; [Quick Start](#quick-start) &bull; [TesseraX Studio (Web Demo)](#tesserax-studio-web-demo) &bull; [License](#license)

</div>

---

## 30-Second Overview

In industrial garment cutting (*Marker Making*), fabric accounts for the largest share of production cost. Adding even **+1 complete garment set** on a fixed `6,000 × 1,500 mm` fabric roll directly reduces material waste (`WA`).

Built by team **UIT.CodongCanTinIU** for **IT Hackathon 2026 (HCMIU)**, **TesseraX** bridges fast combinatorial search with zero-tolerance vector verification:

- **Hard Contest Constraints:** Fixed `6000 × 1500 mm` fabric sheet, concave polygons (up to 256 vertices) + exact circles, continuous rotation `θ ∈ [0, 2π)` without mirroring, minimum piece-to-piece kerf **`g ≥ 1.0 mm`** (`0 mm` to fabric edge), verified in IEEE-754 `float64` at **`ε = 10⁻⁶ mm`** within **`≤ 120 s`** per test case.
- **Zero Unverified Claims:** Every single solution JSON in this repository passes independent exact vector verification ([`src/checker.py`](./src/checker.py)) with **`0` errors** and a conservative safety margin (**`min_gap ≥ 1.0010 mm`**).
- **Verified Across All 1,000 Official Datasets:** **`18,919 / 22,508` complete sets (`84.05%` of theoretical area ceiling)**, **`81.52%` mean fabric utilization**, **`16.0 s` average runtime**, and **`1,000 / 1,000 VALID`**.

---

## Benchmark Results (1,000 Official Datasets)

Evaluated on the full official **IT Hackathon 2026** benchmark (`set_000000.json` – `set_000999.json`), split across 4 clusters and cross-checked with exact `float64` geometry:

| Cluster | Lead Author | Primary Engines | Valid | Total `n / n_upper` | % Ceiling | Mean Util | Avg Time | Total WA (`mm²`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`000–250`** | Nguyễn Đức Tiến | `race9` (`v29x` + `n+1` core + NFP) | `251/251` ✅ | `4,753 / 5,638` | `84.30%` | `81.65%` | `19.8 s` | `414,498,758` |
| **`251–500`** | Cao Nguyên Thái | `v29x`, `v6.1`, `v10`, `Sparrow v7–v9`, `v11` | `250/250` ✅ | `4,737 / 5,662` | `83.66%` | `81.24%` | `23.9 s` | `422,148,932` |
| **`501–750`** | Nguyễn Anh Quân | `v29`, `v15` (Exact-NFP Fast), `v12`, `v30` | `250/250` ✅ | `4,703 / 5,639` | `83.40%` | `80.96%` | **`8.4 s`** | `429,264,510` |
| **`751–999`** | Nguyễn Hoàng Vượng | `v28_strip`, `v29_substrip`, `v32`, `v35` | `249/249` ✅ | `4,726 / 5,569` | **`84.86%`** | **`82.22%`** | `12.0 s` | `398,561,383` |
| **TOTAL** | **UIT.CodongCanTinIU** | **TesseraX Multi-Stage Hybrid** | **`1,000/1,000` ✅** | **`18,919 / 22,508`** | **`84.05%`** | **`81.52%`** | **`16.0 s`** | **`1,664,473,583`** |

> **Trust & Reproducibility:** All per-file CSV metrics are committed in [`results/`](./results/), 753 verified placement JSONs are stored directly in [`outputs/`](./outputs/) & [`solutions/`](./solutions/), and any solution can be re-verified in one command using [`src/checker.py`](./src/checker.py) or inspected visually at 30× zoom inside **TesseraX Studio**.

---

## How TesseraX Works

Pure raster Bottom-Left Fill stalls around `70–75%` density and risks rounding violations at `1.0 mm`, while pure MILP / analytical NFP exceeds the `120 s` budget on 400+ concave pieces. **TesseraX** combines four synergistic layers:

```mermaid
flowchart LR
    A["Input JSON<br/>(6000×1500 mm, polygons + circles)"] --> B["Stage 1: Geometric Pre-Clustering<br/>5-Angle Rotated-MBR Pairs<br/>Homo & Hetero Sub-Strips"]
    B --> C["Stage 2: Fast Placement<br/>SheetBitset Per-Row NFP-Contour<br/>20+ Parallel Constructive Strategies"]
    C --> D["Stage 3: Deep Separation & Rotation<br/>Sparrow-Style GLS + Progressive Ratchet<br/>Right-Tail Squeeze + Continuous θ"]
    D --> E["Stage 4: Exact float64 Compaction<br/>Spatial Grid + EdgeChunk Vector Check<br/>SAFE_KERF = 1.0015 mm"]
    E --> F["Independent Exact Checker<br/>src/checker.py (ε = 1e-6 mm)<br/>VALID JSON + SVG Marker"]
```

1. **Pre-Clustering (`Sub-Strip` & `Pairwise`):** Pre-packs interlocking identical/cross-type pairs and full-height vertical column strips (`W = 1,500 mm`) to eliminate vertical fragmentation before sheet placement.
2. **Two-Tier Collision Engine:** Ultra-fast `SheetBitset` scans NFP-contour candidates per row, then `SpatialChecker` + 8-edge `EdgeChunk` AABBs perform exact `float64` segment-vertex & circle distance checks with **`SAFE_KERF = 1.0015 mm`**.
3. **Parallel Portfolio & Sparrow Ratchet (`v29x` / `v30` / `v35`):** Runs parallel evolutionary constructive strategies alongside multi-threaded Sparrow-style Guided Local Search overlap separation, progressive ratchet checkpointing, right-tail local squeezing, and continuous free-rotation refinement.
4. **Adaptive Multi-Phase Orchestration (`race9`):** Uses stall-based early stopping (`--stall`) and geometry-gated secondary phases (`core_solver` `n+1` insertion + Clipper2 Minkowski NFP) to maximize `n` while keeping mean runtime low for tie-breakers.

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/nguyenthai1807/HCMIU-HACKATHON-2026.git
cd HCMIU-HACKATHON-2026
```

### 2. Build & run the C++17 core solver (`v35` or `v29x`)
```bash
# Linux / macOS / WSL (GCC 11+ or Clang 14+)
g++ -O3 -std=c++17 -march=native -pthread -o solver_v35 solver.cpp

# Solve a contest JSON file (e.g. 25s budget, 16 base angles + continuous refinement)
./solver_v35 path/to/set_000268.json out_set_000268.json --time=25 --threads=4 --angles=16 --step=3.0

# Or build v29x (with --stall early stopping)
g++ -O3 -std=c++17 -march=native -pthread -o solver_v29x src/solver_v29x.cpp
./solver_v29x path/to/set_000268.json out_set_000268.json --time=30 --stall=10 --threads=4
```

### 3. Verify any solution with the independent exact `float64` checker
```bash
python src/checker.py path/to/set_000268.json outputs/251_300/out_set_000268.json
# Expected output:
# VALID=True | n=15 | WA=2002937.10 mm2 | Util=77.75% | min_gap=1.0015 mm | errors=0
```

---

## TesseraX Studio (Web Demo)

Inspect marker layouts at up to **30× zoom** (verify `1.0 mm` kerf gaps visually), explore all **1,000 benchmarked datasets**, or upload a new contest `.json` to run **live solving + exact `float64` verification**:

```bash
pip install -r web/requirements.txt
python web/server.py
# Open http://127.0.0.1:8080 in your browser
```

**Features inside TesseraX Studio:**
- **Marker Explorer & SVG Inspector:** Filter/sort 1,000 datasets by cluster, utilization, runtime, or solver; zoom/pan SVG marker sheets; color by `set_id` or `piece_id`; highlight individual sets; export SVG; re-run `src/checker.py` on click.
- **Live Solve & Verify:** Upload any problem `.json` (or select an ID), run the best available local C++/WSL engine (with a guaranteed pure-Python fallback), automatically verify via `src/checker.py`, and inspect/download the resulting JSON.
- **4-Cluster Dashboard:** Real-time KPI summary and utilization distribution across all 1,000 official datasets.

---

## Repository Structure

```text
HCMIU-HACKATHON-2026/
├── solver.cpp                       # TesseraX v35 (Sub-strip + Sparrow Ratchet + Continuous Rotation)
├── web/                             # TesseraX Studio Web Demo (FastAPI + Interactive SVG Inspector)
│   ├── server.py
│   ├── requirements.txt
│   └── static/index.html
├── src/                             # Solvers, exact checker & multi-core runners
│   ├── checker.py                   # Independent IEEE-754 float64 geometric verifier (ε = 1e-6 mm)
│   ├── solver_v29x.cpp              # v29_substrip + stall-based early stop
│   ├── v10_contact_compact4.cpp     # Pairwise + POPCNT bitboard contact-BLF + 4-way compaction
│   ├── v11_lns.cpp                  # Ruin-and-Recreate LNS + 1.0 mm compaction
│   ├── hoangvuong_v29/              # Original v29_substrip solver & batch runner
│   ├── quan_501_750/                # V11–V17 Exact-NFP Fast & V30 Relay-Ratchet solvers
│   ├── run_v29x_hpc.py              # Multi-core HPC batch runner
│   ├── turbo_80_wsl.py              # 4-stage WSL/Sparrow boost pipeline
│   └── sync_sheet.py                # Google Sheets benchmark synchronization
├── nesting-py-race9/                # 4-layer Python/C++ race9 pipeline (Clipper2 NFP + core_solver + 37 tests)
├── results/                         # Verified benchmark CSVs for all 1,000 datasets (000–999)
├── outputs/                         # Verified JSON marker solutions (000–750)
├── solutions/                       # Additional verified v35 JSON solutions (751–999)
├── LICENSE                          # MIT License
└── THIRD_PARTY_NOTICES.md           # Dependency & contest dataset license notices
```

---

## Team — `UIT.CodongCanTinIU`

Students at **Faculty of Information Science and Engineering, University of Information Technology (UIT – VNU-HCM)**:

| Member | Cluster Owned | Key Technical Contributions |
| :--- | :---: | :--- |
| **Cao Nguyên Thái** *(Team Lead)* | `251–500` | `v6.1–v11` C++ solvers, HPC/WSL parallel pipelines, `checker.py`, **TesseraX Studio** web demo, Sheet/Git integration |
| **Nguyễn Hoàng Vượng** | `751–999` | Core `v28_strip` / `v29_substrip` / `v32` / `v35` (column strips, Sparrow ratchet, right-tail squeeze, continuous rotation) |
| **Nguyễn Đức Tiến** | `000–250` | `nesting-py-race9` 4-layer CLI pipeline, Clipper2 Minkowski NFP, `core_solver` `n+1` insertion, `--stall` early stop, 37 unit tests |
| **Nguyễn Anh Quân** | `501–750` | `v11–v17` Exact-NFP fast solvers (8.4s avg runtime), `v30` Relay-Ratchet multi-thread solver |

---

## References

1. Bennell, J. A., & Oliveira, J. F. (2008). *The geometry of nesting problems: A tutorial*. European Journal of Operational Research, 184(2), 397–415.
2. Elkeran, A. (2013). *A new approach for sheet nesting problem using guided cuckoo search and pairwise clustering*. European Journal of Operational Research, 231(3), 757–769.
3. Gardeyn, J., Vanden Berghe, G., & Wauters, T. (2025). *Decoupling geometry from optimization in 2D irregular cutting and packing problems: An open-source collision detection engine (jagua-rs)*. KU Leuven, arXiv:2508.08341.
4. Gardeyn, J., Vanden Berghe, G., & Wauters, T. (2025). *Sparrow: An open-source heuristic to reboot 2D nesting research*. KU Leuven, arXiv:2509.13329.
5. Gomes, A. M., & Oliveira, J. F. (2006). *Solving irregular strip packing problems by hybridising simulated annealing and linear programming*. European Journal of Operational Research, 171(3), 811–829.
6. Leão, A. A. S., et al. (2020). *Irregular packing problems: A review of mathematical models*. European Journal of Operational Research, 282(3), 803–822.
7. Martínez-Sykora, A., et al. (2017). *Matheuristics for the irregular bin packing problem with free rotations*. European Journal of Operational Research, 258(2), 440–455.
8. Ngô Quốc Vinh, Phạm Thành Tâm, Phan Phước Tùng, & Nguyễn Quốc Chí (2023). *Thiết kế và phát triển máy cắt vải tự động*. Tạp chí Khoa học Đại học Cần Thơ, 59(4), 50–56.

---

## License

Released under the **[MIT License](./LICENSE)** by team **UIT.CodongCanTinIU (2026)**. See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for third-party library licenses and contest dataset terms.
