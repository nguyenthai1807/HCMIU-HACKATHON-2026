# Third-Party Notices & License Scope

The **MIT License** in [`LICENSE`](./LICENSE) covers all original source code, C++17 solvers, Python runners, geometric checkers, the **TesseraX Studio** web application, benchmark summaries, solution JSON outputs, and documentation authored by team **UIT.CodongCanTinIU**.

## 1. Third-Party Libraries (Not Vendored — Fetched/Installed at Build or Runtime)

| Component | Usage in TesseraX | Upstream License | MIT Compatibility |
| :--- | :--- | :--- | :--- |
| **Clipper2** (`v1.5.4`) | Fetched via CMake `FetchContent` for `core_solver` / `nfp_solver` | Boost Software License 1.0 (BSL-1.0) | Compatible (permissive) |
| **nlohmann/json** (`v3.11.3`) | Fetched via CMake `FetchContent` for C++ JSON I/O | MIT License | Compatible (permissive) |
| **NumPy** | Python numerical operations | BSD-3-Clause | Compatible (permissive) |
| **Numba** | Optional JIT acceleration in `nesting-py-race9` | BSD-2-Clause | Compatible (permissive) |
| **Shapely** (links `GEOS`) | Optional geometry utilities in `nesting-py-race9` | BSD-3-Clause (`GEOS`: LGPL-2.1, dynamically linked wheel) | Compatible |
| **FastAPI / Uvicorn / Pytest** | Web demo (`web/`) & automated test suite | MIT / BSD-3-Clause | Compatible (permissive) |

## 2. Optional External CLI Integration (Not Bundled)

- **Sparrow & `jagua-rs`** (Gardeyn, Vanden Berghe & Wauters, KU Leuven — **MPL-2.0**):
  - No source code or compiled binary of Sparrow / `jagua-rs` is vendored in this repository.
  - Optional wrapper scripts (`src/run_sparrow_sota.py`, `src/turbo_80_wsl.py`) only invoke an externally built `sparrow` binary via CLI subprocess if installed separately by the user. Therefore, MPL-2.0 does not restrict the MIT licensing of TesseraX's own source code.

## 3. Contest Problem Input Data

- Any sample problem input JSON files from the **IT Hackathon 2026** official training dataset (such as the 8 small sample files in `nesting-py-race9/data/`) originate from the competition organizers (**Faculty of IT, International University – VNU-HCM** / `miqua2308/ITHackathon`) and remain subject to the competition organizers' terms rather than the team's MIT copyright grant.
