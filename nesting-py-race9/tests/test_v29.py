"""Kiểm tra `--solver v29` (lõi v29 + fallback ràng buộc + tùy chọn Pha 2 core_solver)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.problem import ProblemSpec
from src.checker import check
from src import solver_v29

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = json.load(open(os.path.join(ROOT, "data", "set_000000.json"), encoding="utf-8"))


def test_v29_exe_present():
    assert solver_v29.find_v29() is not None


def test_v29_valid_and_events():
    spec = ProblemSpec(RAW)
    sol, info = solver_v29.solve(spec, time_limit=12, workers=8, phase2=False)
    a, b = check(spec, sol, mode="safe"), check(spec, sol, mode="official")
    assert a["valid"] and b["valid"] and a["n"] > 0
    assert info["method"].startswith("v29[")
    assert info["t_best"] is not None and info["t_best"] >= 0.0
    assert len(info["events"]) >= 1


def test_v29_constrained_fallback():
    raw = json.loads(json.dumps(RAW))
    raw["gap"] = 2.0
    spec = ProblemSpec(raw)
    sol, info = solver_v29.solve(spec, time_limit=8, workers=8, phase2=False)
    a, b = check(spec, sol, mode="safe"), check(spec, sol, mode="official")
    assert a["valid"] and b["valid"] and a["n"] > 0
    assert "fallback" in info["method"]
