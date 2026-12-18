<div align="center">

# TesseraX

### A Multi-Stage Hybrid Engine for Continuous-Rotation 2D Irregular Garment Nesting

[![C++17](https://img.shields.io/badge/C%2B%2B-17%20Multi--Core-00599C?style=flat-square&logo=cplusplus)](./solver.cpp)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./web/server.py)
[![Validated](https://img.shields.io/badge/Verified-1000%20%2F%201000%20VALID-15803D?style=flat-square)](#benchmark-results-000999)
[![Avg Util](https://img.shields.io/badge/Mean%20Utilization-81.52%25-C2410C?style=flat-square)](#benchmark-results-000999)
[![Ceiling](https://img.shields.io/badge/Ceiling%20Ratio-84.05%25-334155?style=flat-square)](#benchmark-results-000999)
[![License: MIT](https://img.shields.io/badge/License-MIT-B45309?style=flat-square)](./LICENSE)

**TesseraX** solves fixed-sheet 2D irregular garment marker making (`6000 × 1500 mm`, free continuous rotation `[0, 2π)`, no mirroring, exact kerf `g ≥ 1.0 mm`, double-precision tolerance `ε = 10⁻⁶ mm`, `≤ 120 s/file`) — maximizing complete garment sets `n` while guaranteeing **100% exact `float64` geometric validity**.

[30-Second Overview](#30-second-overview) &bull; [Benchmark Results](#benchmark-results-000999) &bull; [How It Works](#how-tesserax-works) &bull; [Quick Start](#quick-start) &bull; [Web CAD Guide](#tesserax-web-cad--user-guide) &bull; [License](#license)

</div>

---

## 30-Second Overview

In industrial garment cutting (*Marker Making*), fabric accounts for the largest share of production cost. Adding even **+1 complete garment set** on a fixed `6,000 × 1,500 mm` fabric roll directly reduces waste area (`WA = L·W − n·A_set`).

Developed by team **UIT.CodongCanTinIU**, **TesseraX** pairs high-throughput C++17 combinatorial nesting with zero-tolerance IEEE-754 `float64` verification:

- **Strict Industrial Constraints:** Fixed `6000 × 1500 mm` fabric sheet, concave polygons (up to 256 vertices) + exact circles, continuous rotation `θ ∈ [0, 2π)` without mirroring, minimum piece-to-piece kerf **`g ≥ 1.0 mm`** (`0 mm` to fabric edge), verified at **`ε = 10⁻⁶ mm`** within **`≤ 120 s`** per test case.
- **Zero Unverified Claims:** Every solution in [`outputs/000_999/`](./outputs/000_999/) passes independent exact vector verification ([`src/checker.py`](./src/checker.py)) with **`0` errors** and a conservative safety margin (**`min_gap ≥ 1.0010 mm`**).
- **Verified Across All 1,000 Datasets (`000–999`):** **`18,919 / 22,508` complete sets (`84.05%` of theoretical area ceiling)**, **`81.52%` mean fabric utilization**, **`16.0 s` average runtime**, and **`1,000 / 1,000 VALID`**.

---

## Benchmark Results (`000–999`)

Unified benchmark metrics are consolidated in [`results/results_000_999.csv`](./results/results_000_999.csv) and cross-checked with exact `float64` geometry:

| Dataset Range | Primary Engines | Valid | Total `n / n_upper` | % Ceiling | Mean Util | Avg Time | Total WA (`mm²`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`000–250`** | `race9` (`v29x` + `n+1` core + NFP) | `251/251` | `4,753 / 5,638` | `84.30%` | `81.65%` | `19.8 s` | `414,498,758` |
| **`251–500`** | `v29x`, `v6.1`, `v10`, `Sparrow v7–v9`, `v11` | `250/250` | `4,737 / 5,662` | `83.66%` | `81.24%` | `23.9 s` | `422,148,932` |
| **`501–750`** | `v29`, `v15` (Exact-NFP Fast), `v12`, `v30` | `250/250` | `4,703 / 5,639` | `83.40%` | `80.96%` | **`8.4 s`** | `429,264,510` |
| **`751–999`** | `v28_strip`, `v29_substrip`, `v32`, `v35` | `249/249` | `4,726 / 5,569` | **`84.86%`** | **`82.22%`** | `12.0 s` | `398,561,383` |
| **`000–999` (All)** | **TesseraX Multi-Stage Hybrid** | **`1,000/1,000`** | **`18,919 / 22,508`** | **`84.05%`** | **`81.52%`** | **`16.0 s`** | **`1,664,473,583`** |

> **Auditability:** All 1,000 benchmark rows live in one file ([`results/results_000_999.csv`](./results/results_000_999.csv)), verified placement JSONs are unified in [`outputs/000_999/`](./outputs/000_999/), and any solution can be re-checked with [`src/checker.py`](./src/checker.py) or inspected at up to **35× zoom** in the **TesseraX Web CAD** tool.

---

## How TesseraX Works

Pure raster Bottom-Left Fill typically stalls at `70–75%` density and risks rounding errors at the `1.0 mm` kerf boundary, while exact MILP / analytical NFP exceeds the `120 s` limit on 400+ concave pieces. **TesseraX** combines four layers:

```mermaid
flowchart LR
    A["Input JSON<br/>(6000×1500 mm, polygons + circles)"] --> B["Stage 1: Geometric Pre-Clustering<br/>5-Angle Rotated-MBR Pairs<br/>Homo & Hetero Sub-Strips"]
    B --> C["Stage 2: Fast Placement<br/>SheetBitset Per-Row NFP-Contour<br/>20+ Parallel Constructive Strategies"]
    C --> D["Stage 3: Deep Separation & Rotation<br/>Sparrow-Style GLS + Progressive Ratchet<br/>Right-Tail Squeeze + Continuous θ"]
    D --> E["Stage 4: Exact float64 Compaction<br/>Spatial Grid + EdgeChunk Vector Check<br/>SAFE_KERF = 1.0015 mm"]
    E --> F["Independent Exact Checker<br/>src/checker.py (ε = 1e-6 mm)<br/>VALID JSON + SVG Marker"]
```

1. **Geometric Pre-Clustering (`Sub-Strip` & `Pairwise`):** Pre-packs interlocking identical/cross-type pairs and vertical column strips tailored to sheet width `W = 1,500 mm` to cut vertical fragmentation before sheet placement.
2. **Two-Tier Collision Engine:** `SheetBitset` scans NFP-contour candidates per row, followed by `SpatialChecker` + 8-edge `EdgeChunk` AABBs performing exact `float64` segment-vertex and circle distance checks with **`SAFE_KERF = 1.0015 mm`**.
3. **Parallel Portfolio & Sparrow Ratchet (`v29x` / `v30` / `v35`):** Runs parallel evolutionary constructive strategies alongside multi-threaded Sparrow-style Guided Local Search overlap separation, progressive ratchet checkpointing, right-tail local squeezing, and continuous free-rotation refinement.
4. **Adaptive Multi-Phase Orchestration (`race9`):** Uses stall-based early stopping (`--stall`) and geometry-gated secondary phases (`core_solver` `n+1` insertion + Clipper2 Minkowski NFP) to balance maximum `n` with low tie-breaker runtime.

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/nguyenthai1807/TesseraX.git
cd TesseraX
```

### 2. Build & run the C++17 core solver (`v35` or `v29x`)
```bash
# Linux / macOS / WSL (GCC 11+ or Clang 14+)
g++ -O3 -std=c++17 -march=native -pthread -o solver_v35 solver.cpp

# Solve a contest JSON file (e.g. 25s budget, 16 base angles + continuous refinement)
./solver_v35 path/to/set_000268.json out_set_000268.json --time=25 --threads=4 --angles=16 --step=3.0

# Or build v29x (with --stall early stopping)
g++ -O3 -std=c++17 -march=native -pthread -o solver_v29x engine/solver_v29x.cpp
./solver_v29x path/to/set_000268.json out_set_000268.json --time=30 --stall=10 --threads=4

# Or build all engines (v35, v29x, Clipper2 core_solver & nfp_solver) via CMake
cmake -S engine/nfp_core -B engine/nfp_core/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/nfp_core/build --config Release -j
```

### 3. Verify any solution with the independent exact `float64` checker
```bash
python src/checker.py path/to/set_000268.json outputs/000_999/set_000268.json
# Expected output:
# VALID=True | n=15 | WA=2002937.10 mm2 | Util=77.75% | min_gap=1.0015 mm | errors=0
```

---

## TesseraX Web CAD — User Guide

TesseraX ships with a lightweight local web interface (`web/`) for inspecting all 1,000 benchmarked layouts, zooming up to **35×** to verify `1.0 mm` kerf clearances, and running live solving + `float64` verification without touching the command line.

### Launch in 2 Commands

```bash
pip install -r web/requirements.txt
python web/server.py
```

Open **`http://127.0.0.1:8080`** in your browser (to use a custom port: `PORT=8090 python web/server.py`).

### How to Use the 3 Views

| Tab | What You Can Do | Key Controls |
| :--- | :--- | :--- |
| **1. Xem sơ đồ (`000–999`)** | Browse all 1,000 datasets, inspect exact SVG marker geometry, and verify kerf clearances visually. | • Use quick filter chips (**Đạt ≥ 80%**, **Rất cao ≥ 85%**, **Ca khó < 75%**) or search by dataset ID.<br/>• **Mouse wheel** zooms up to **35×**; **drag** pans across the `6000 × 1500 mm` sheet.<br/>• **Click any piece** to isolate its complete garment set (click empty space or **Hiện lại tất cả** to reset).<br/>• Click **Kiểm định lại** to re-run `src/checker.py` live, or **Tải SVG** to export vector artwork. |
| **2. Chạy giải & Kiểm định** | Solve a preset or newly uploaded `.json` problem live and verify any external solution JSON. | • **Step 1:** Click a 1-click preset (`Đề #000`, `Đề #268`, `Đề #502`), type any ID (`0–999`), or **drag-and-drop** a custom problem `.json`.<br/>• **Step 2:** Pick a time budget (`3–60 s`) and solver engine (auto-detects local C++/WSL binaries with a zero-dependency Python fallback), then click **Bắt đầu giải & Kiểm định tự động**.<br/>• **Step 3:** Drop any solution `.json` to run standalone exact `float64` verification via `src/checker.py`. |
| **3. Thống kê 1.000 đề** | Review aggregate metrics from `results/results_000_999.csv`, utilization distribution, and exact optimization constraints. | • Compares all four ranges (`000–250`, `251–500`, `501–750`, `751–999`) plus the combined `000–999` totals (`1,000/1,000 VALID`, `81.52%` mean util). |

> **Tip:** To run live solving on the full `000–999` dataset locally, place the training JSONs in `_train_data/train/` (or upload any `.json` file directly via drag-and-drop in Tab 2).

---

## Repository Structure

```text
TesseraX/
├── solver.cpp                       # Flagship TesseraX v35 (Sub-strip + Sparrow Ratchet + Continuous Rotation)
├── engine/                          # Latest production C++17 solver engines
│   ├── solver_v29x.cpp              # v29x Sub-strip + stall-based early stop
│   ├── solver_v30.cpp               # v30 Relay-Ratchet multi-thread solver
│   ├── v15_fast/                    # v15 Exact-NFP fast engine (8.4s avg runtime)
│   └── nfp_core/                    # Clipper2 Minkowski NFP & n+1 core_solver (CMake)
├── src/
│   └── checker.py                   # Independent IEEE-754 float64 geometric verifier (ε = 1e-6 mm)
├── web/                             # TesseraX Web CAD Demo (FastAPI + Interactive SVG Inspector)
│   ├── server.py
│   ├── requirements.txt
│   └── static/index.html
├── results/
│   └── results_000_999.csv          # Unified benchmark metrics for all 1,000 datasets (000–999)
├── outputs/
│   └── 000_999/                     # Full 1,000/1,000 verified JSON marker solutions (set_000000..set_000999.json)
├── docs/
│   └── research_notes.md            # Literature review & mathematical problem formulation
├── LICENSE                          # MIT License
└── THIRD_PARTY_NOTICES.md           # Dependency & dataset provenance notices
```

---

## Team

Built by **UIT.CodongCanTinIU** — University of Information Technology, VNU-HCM.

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

Released under the **[MIT License](./LICENSE)** by **UIT.CodongCanTinIU (2026)**. See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for third-party library licenses and contest dataset terms.
