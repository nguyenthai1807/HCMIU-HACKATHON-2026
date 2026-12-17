"""solver_v6: luôn lùi an toàn về kết quả Pha 1 khi lõi C++ thiếu, lỗi, hay trả lời giải sai."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.problem import ProblemSpec
from src.checker import check
from src import solver_v6

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "set_000000.json")
RAW = json.load(open(DATA))


def _run(monkeypatch, core):
    if core is None:
        monkeypatch.setattr(solver_v6, "find_core", lambda: None)
    else:
        monkeypatch.setattr(solver_v6, "find_core", lambda: core)
    spec = ProblemSpec(RAW)
    sol, info = solver_v6.solve(spec, time_limit=20, workers=2, phase1_max=12)
    rep = check(spec, sol)
    return spec, sol, info, rep


def test_v6_core_missing(monkeypatch):
    _, _, info, rep = _run(monkeypatch, None)
    assert info["core"] == "missing" and rep["valid"] and rep["n"] == info["phase1_n"] > 0


def test_v6_rejects_bad_core(monkeypatch, tmp_path):
    # lõi "giả": khai báo thêm 1 bộ nhưng đặt mọi mảnh chồng lên nhau -> checker phải loại, giữ n0
    fake = tmp_path / "fake_core.py"            # chạy bằng python hiện tại -> đa nền tảng
    fake.write_text(
        "import json, sys\n"
        "a = sys.argv; t = json.load(open(a[a.index('--input') + 1]))\n"
        "n0 = max(p['set_id'] for p in t['init_placements'])\n"
        "pl = [dict(set_id=s, piece_id=p['id'], theta=0.0, tx=10.0, ty=10.0)\n"
        "      for s in range(1, n0 + 2) for p in t['pieces'] for _ in range(p['quantity'])]\n"
        "json.dump({'n': n0 + 1, 'n0': n0, 'placements': pl, 'stats': {}}, open(a[a.index('--output') + 1], 'w'))\n")
    _, _, info, rep = _run(monkeypatch, str(fake))
    assert info["core"] == "rejected" and rep["valid"] and rep["n"] == info["phase1_n"]


def test_v6_core_crash(monkeypatch, tmp_path):
    fake = tmp_path / "fake_core.py"
    fake.write_text("import sys\nsys.exit(3)\n")
    _, _, info, rep = _run(monkeypatch, str(fake))
    assert info["core"].startswith("error") and rep["valid"] and rep["n"] == info["phase1_n"]
