"""solver_v7: lùi an toàn về v5 khi lõi NFP thiếu hoặc trả lời giải sai; lõi thật (nếu đã build) phải ra lời giải hợp lệ."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from src.problem import ProblemSpec
from src.checker import check
from src import solver_v7

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")
RAW = json.load(open(DATA))


def test_v7_missing_falls_back(monkeypatch):
    monkeypatch.setattr(solver_v7, "find_nfp", lambda: None)
    spec = ProblemSpec(RAW)
    sol, info = solver_v7.solve(spec, time_limit=12, workers=2)
    rep = check(spec, sol)
    assert info["v7"] == "missing" and rep["valid"] and rep["n"] > 0


def test_v7_bad_core_rejected(monkeypatch, tmp_path):
    fake = tmp_path / "fake_nfp.py"
    fake.write_text(
        "import json, sys\n"
        "a = sys.argv; t = json.load(open(a[a.index('--input') + 1]))\n"
        "pl = [dict(set_id=1, piece_id=p['id'], theta=0.0, tx=10.0, ty=10.0)\n"
        "      for p in t['pieces'] for _ in range(p['quantity'])]\n"
        "json.dump({'n': 1, 'placements': pl, 'stats': {}}, open(a[a.index('--output') + 1], 'w'))\n")
    monkeypatch.setattr(solver_v7, "find_nfp", lambda: str(fake))
    spec = ProblemSpec(RAW)
    sol, info = solver_v7.solve(spec, time_limit=12, workers=2)
    rep = check(spec, sol)
    assert info["v7"] == "rejected" and rep["valid"] and rep["n"] > 0


@pytest.mark.skipif(solver_v7.find_nfp() is None, reason="nfp_solver chưa build")
def test_v7_real_core_valid():
    spec = ProblemSpec(RAW)
    sol, info = solver_v7.solve(spec, time_limit=15, workers=2)
    rep = check(spec, sol, mode="safe")
    assert rep["valid"] and rep["n"] > 0 and info["v7"] == "ok"
