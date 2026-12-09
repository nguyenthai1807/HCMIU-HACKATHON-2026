#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# 1. Fetch official training dataset if not present
if [ ! -d "_train_data/train" ]; then
    echo "Cloning official ITHackathon dataset into _train_data..."
    git clone --depth 1 https://github.com/miqua2308/ITHackathon.git _train_data
fi

# 2. Compile Solver v9 with full native optimizations
echo "Compiling sparrow_v9..."
g++ -O3 -std=c++14 -march=native src/sparrow_v9.cpp -o src/sparrow_v9

# 3. Run across all available CPU cores (default: nproc-1 workers, 45s budget, target <82%)
CORES=$(nproc 2>/dev/null || echo 8)
WORKERS=${1:-$((CORES > 2 ? CORES - 1 : 1))}
BUDGET=${2:-45}
echo "Detected $CORES cores -> running with $WORKERS workers, budget=${BUDGET}s/dataset..."

python3 src/run_v9_linux.py "$WORKERS" "$BUDGET" 82.0

echo "Done! You can now commit & push results/ and outputs/ back to GitHub."
