"""Kiểm tra portfolio solver (`--solver auto`)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.problem import ProblemSpec
from src.checker import check
from src import solver_portfolio

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")
RAW = json.load(open(DATA))


def test_portfolio_auto_valid():
    spec = ProblemSpec(RAW)
    sol, info = solver_portfolio.solve(spec, time_limit=10, workers=4)
    rep_safe = check(spec, sol, mode="safe")
    rep_off = check(spec, sol, mode="official")
    assert rep_safe["valid"] and rep_off["valid"] and rep_safe["n"] > 0
    assert info["winner"] in ("v4", "v7")
    assert f"auto[{info['winner']}]" in info["method"]
