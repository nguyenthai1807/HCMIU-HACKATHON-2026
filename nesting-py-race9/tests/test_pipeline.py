"""Chạy thông pipeline trên set_000000.json: giải -> ghi -> đọc lại -> checker -> SVG."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main


def test_baseline_end_to_end():
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")
    with tempfile.TemporaryDirectory() as d:
        r = main.run_one(data, d)
        assert r["valid_safe"] and r["valid_official"] and r["n"] > 0
        assert os.path.exists(os.path.join(d, "set_000000.svg"))
