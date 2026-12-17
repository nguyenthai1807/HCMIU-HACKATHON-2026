"""Solver tối ưu: chạy ngắn trên set_000000, phải hợp lệ và tốt hơn baseline."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main


def test_optimized_beats_baseline():
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")
    with tempfile.TemporaryDirectory() as d:
        base = main.run_one(data, d, svg=False)
        opt = main.run_one(data, d, svg=False, solver="optimized", workers=2, timeout=8)
        assert opt["valid_safe"] and opt["valid_official"]
        assert opt["n"] >= base["n"]
