"""Kiểm tra `--solver race` (v7.3 ∥ v10)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.problem import ProblemSpec
from src.checker import check
from src import solver_race

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = json.load(open(os.path.join(ROOT, "data", "set_000000.json"), encoding="utf-8"))


def test_race_valid():
    spec = ProblemSpec(RAW)
    sol, info = solver_race.solve(spec, time_limit=10, workers=8)
    a, b = check(spec, sol, mode="safe"), check(spec, sol, mode="official")
    assert a["valid"] and b["valid"] and a["n"] > 0
    assert info["method"].startswith("race[")


def test_race_constrained_skips_v10():
    raw = json.loads(json.dumps(RAW))
    raw["gap"] = 2.0
    spec = ProblemSpec(raw)
    sol, info = solver_race.solve(spec, time_limit=8, workers=8)
    assert check(spec, sol, mode="safe")["valid"]
    assert "v10=off" in info["method"]
