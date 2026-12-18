# Third-Party Notices & License Scope

The **MIT License** in [`LICENSE`](./LICENSE) applies to all original source code, C++17 engines, geometric verifier (`src/checker.py`), **TesseraX Web CAD** (`web/`), benchmark summaries (`results/`), generated solution JSONs (`outputs/000_999/`), and documentation authored by **UIT.CodongCanTinIU**.

No third-party source code or contest input files are vendored inside this repository.

## Build-Time & Runtime Dependencies

| Component | Usage | Upstream License | MIT Compatibility |
| :--- | :--- | :--- | :--- |
| **Clipper2** (`v1.5.4`) | Fetched via CMake `FetchContent` in `engine/nfp_core/CMakeLists.txt` | Boost Software License 1.0 (BSL-1.0) | Compatible (permissive) |
| **nlohmann/json** (`v3.11.3`) | Fetched via CMake `FetchContent` in `engine/nfp_core/CMakeLists.txt` | MIT License | Compatible (permissive) |
| **FastAPI / Uvicorn** | Local Web CAD demo (`web/`) | MIT / BSD-3-Clause | Compatible (permissive) |
| **NumPy** | Python numerical utilities | BSD-3-Clause | Compatible (permissive) |

## Contest Problem Datasets

Official IT Hackathon 2026 problem input files (`set_000000.json` – `set_000999.json`) are **not** bundled in this repository and remain subject to the competition organizers' terms. To run live solving locally against the full benchmark suite, clone the official input dataset separately into `_train_data/train/`.
