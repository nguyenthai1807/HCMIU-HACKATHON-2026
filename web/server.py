#!/usr/bin/env python3
"""
TesseraX Studio — Interactive Web Demo & Exact Geometric Verifier
for IT Hackathon 2026 (2D Irregular Garment Nesting, L=6000mm, W=1500mm, g>=1.0mm).

Run:
    python web/server.py
    # or: uvicorn web.server:app --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
RESULTS_DIR = ROOT / "results"
OUTPUTS_DIR = ROOT / "outputs"
SOLUTIONS_DIR = ROOT / "solutions"
CHECKER_PY = ROOT / "src" / "checker.py"

TRAIN_CANDIDATES = [
    ROOT / "_train_data" / "train",
    ROOT.parent / "repo" / "train",
    ROOT.parent / "ITHackathon" / "train",
    ROOT / "nesting-py-race9" / "data",
]

CLUSTERS = [
    ("000-250", 0, 250, "Nguyễn Đức Tiến"),
    ("251-500", 251, 500, "Cao Nguyên Thái"),
    ("501-750", 501, 750, "Nguyễn Anh Quân"),
    ("751-999", 751, 999, "Nguyễn Hoàng Vượng"),
]

RE_CHECKER = re.compile(
    r"VALID=(True|False)\s*\|\s*n=(\d+)\s*\|\s*WA=([0-9.]+)\s*mm2\s*\|\s*Util=([0-9.]+)%\s*\|\s*min_gap=([0-9.inf]+)\s*mm\s*\|\s*errors=(\d+)"
)

app = FastAPI(title="TesseraX Studio", version="1.0.0")

# In-memory cache of 1,000 benchmark records
_RECORDS: Dict[int, Dict[str, Any]] = {}


def cluster_of(sid: int) -> str:
    for name, a, b, _ in CLUSTERS:
        if a <= sid <= b:
            return name
    return "other"


def find_solution_path(sid: int) -> Optional[Path]:
    fname_out = f"out_set_{sid:06d}.json"
    fname_raw = f"set_{sid:06d}.json"
    if sid <= 250:
        p = OUTPUTS_DIR / "000_250" / fname_out
        if p.is_file():
            return p
    elif sid <= 500:
        b = 251 + ((sid - 251) // 50) * 50
        p = OUTPUTS_DIR / f"{b}_{b + 49}" / fname_out
        if p.is_file():
            return p
    elif sid <= 750:
        b = 501 + ((sid - 501) // 50) * 50
        for fn in (fname_raw, fname_out):
            p = OUTPUTS_DIR / f"{b}_{b + 49}" / fn
            if p.is_file():
                return p
    else:
        for base in (SOLUTIONS_DIR, OUTPUTS_DIR / "751_999"):
            for fn in (fname_raw, fname_out):
                p = base / fn
                if p.is_file():
                    return p
    return None


def find_input_path(sid: int) -> Optional[Path]:
    fn = f"set_{sid:06d}.json"
    for d in TRAIN_CANDIDATES:
        p = d / fn
        if p.is_file():
            return p
    return None


def load_benchmarks() -> Dict[int, Dict[str, Any]]:
    records: Dict[int, Dict[str, Any]] = {}
    csv_files = sorted(RESULTS_DIR.glob("results_*.csv"))
    for p in csv_files:
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    sid = int(r["id"])
                except (KeyError, ValueError):
                    continue
                n_val = int(r["n"])
                n_up = int(r["n_upper"])
                wa = float(r["wa"])
                util = float(r["util"])
                gap = float(r["min_gap"])
                ms = float(r["solver_ms"])
                sol_path = find_solution_path(sid)
                inp_path = find_input_path(sid)
                records[sid] = {
                    "id": sid,
                    "file": r.get("file") or f"set_{sid:06d}.json",
                    "cluster": cluster_of(sid),
                    "n": n_val,
                    "n_upper": n_up,
                    "ceil_pct": round(100.0 * n_val / n_up, 2) if n_up > 0 else 0.0,
                    "wa": round(wa, 2),
                    "util": round(util, 2),
                    "min_gap": round(gap, 4),
                    "runtime_s": round(ms / 1000.0, 2),
                    "grid": r.get("grid", ""),
                    "valid": str(r.get("valid", "True")).strip().lower() == "true",
                    "version": r.get("version", ""),
                    "has_solution": sol_path is not None,
                    "has_input": inp_path is not None,
                }
    return records


def get_records() -> Dict[int, Dict[str, Any]]:
    global _RECORDS
    if not _RECORDS:
        _RECORDS = load_benchmarks()
    return _RECORDS


def run_exact_checker(problem_path: Path, solution_path: Path) -> Dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(CHECKER_PY), str(problem_path), str(solution_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = proc.stdout.strip()
    m = RE_CHECKER.search(out)
    errors = [line.replace("  ERR:", "").strip() for line in out.splitlines() if "ERR:" in line]
    if not m:
        return {
            "valid": False,
            "n": 0,
            "wa": 9000000.0,
            "util": 0.0,
            "min_gap": 0.0,
            "error_count": max(1, len(errors)),
            "errors": errors or [out or proc.stderr.strip() or "Checker error"],
        }
    return {
        "valid": m.group(1) == "True" and int(m.group(6)) == 0,
        "n": int(m.group(2)),
        "wa": float(m.group(3)),
        "util": float(m.group(4)),
        "min_gap": float(m.group(5)) if m.group(5) != "inf" else 9999.0,
        "error_count": int(m.group(6)),
        "errors": errors,
    }


def detect_solvers() -> List[Dict[str, str]]:
    found = []
    # 1. Native Linux/Windows solver_v29x
    for cand in (ROOT / "src" / "solver_v29x", ROOT / "src" / "solver_v29x.exe"):
        if cand.is_file():
            found.append({"id": "v29x_native", "label": "TesseraX v29x (Native C++17)", "path": str(cand)})
            break
    # 2. WSL solver_v29x (when on Windows with WSL deployed)
    if os.name == "nt" and shutil.which("wsl"):
        try:
            chk = subprocess.run(
                ["wsl", "--cd", "~", "-e", "bash", "-c", "test -x ~/hack_run/solver_v29x && echo OK"],
                capture_output=True,
                text=True,
                timeout=6,
            )
            if "OK" in chk.stdout:
                found.append({"id": "v29x_wsl", "label": "TesseraX v29x (WSL C++17 Multi-Core)", "path": "~/hack_run/solver_v29x"})
        except Exception:
            pass
    # 3. Local Windows C++ binaries if built
    for fn, label in (("v11_lns_check.exe", "TesseraX v11 LNS (Windows C++)"), ("v12_solver.exe", "TesseraX v12 (Windows C++)")):
        p = ROOT / fn
        if p.is_file():
            found.append({"id": fn, "label": label, "path": str(p)})
    # 4. Guaranteed pure-Python shelf baseline fallback
    found.append({"id": "python_shelf", "label": "Python Safe-Shelf Baseline (Zero-Dependency Fallback)", "path": "builtin"})
    return found


def solve_python_shelf_fallback(problem: Dict[str, Any], gap: float = 1.05) -> Dict[str, Any]:
    """Guaranteed valid pure-Python bounding-box shelf packer for any environment without C++ binaries."""
    L = float(problem.get("L", 6000.0))
    W = float(problem.get("W", 1500.0))
    pieces = problem["pieces"]

    # Normalize each piece to bounding box at origin
    norm_pieces = []
    for p in pieces:
        if "radius" in p:
            r = float(p["radius"])
            norm_pieces.append(("circle", p["id"], int(p["quantity"]), r, 2 * r, 2 * r, None))
        else:
            verts = p["vertices"]
            minx = min(v[0] for v in verts)
            miny = min(v[1] for v in verts)
            maxx = max(v[0] for v in verts)
            maxy = max(v[1] for v in verts)
            shifted = [[v[0] - minx, v[1] - miny] for v in verts]
            norm_pieces.append(("poly", p["id"], int(p["quantity"]), 0.0, maxx - minx, maxy - miny, shifted))

    # Build one complete set template ordered by height desc
    set_items = []
    for item in norm_pieces:
        for _ in range(item[2]):
            set_items.append(item)
    set_items.sort(key=lambda x: (-x[5], -x[4]))

    placements = []
    cur_x = 0.05
    cur_y = 0.05
    row_h = 0.0
    set_id = 1

    while True:
        trial = []
        tx, ty, trh = cur_x, cur_y, row_h
        ok = True
        for kind, pid, _, rad, pw, ph, shifted in set_items:
            if tx + pw > L - 0.05:
                tx = 0.05
                ty = ty + trh + gap
                trh = 0.0
            if ty + ph > W - 0.05 or tx + pw > L - 0.05:
                ok = False
                break
            if kind == "circle":
                trial.append({"set_id": set_id, "piece_id": pid, "center": [round(tx + rad, 9), round(ty + rad, 9)]})
            else:
                verts = [[round(x + tx, 9), round(y + ty, 9)] for x, y in shifted]
                trial.append({"set_id": set_id, "piece_id": pid, "vertices": verts})
            tx += pw + gap
            if ph > trh:
                trh = ph
        if not ok:
            break
        placements.extend(trial)
        cur_x, cur_y, row_h = tx, ty, trh
        set_id += 1
        if set_id > 80:
            break

    return {"placements": placements}


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.is_file():
        raise HTTPException(status_code=500, detail="Missing web/static/index.html")
    return FileResponse(html_path)


@app.get("/api/summary")
def api_summary():
    recs = list(get_records().values())
    total_n = sum(r["n"] for r in recs)
    total_up = sum(r["n_upper"] for r in recs)
    total_wa = sum(r["wa"] for r in recs)
    valid_cnt = sum(1 for r in recs if r["valid"])
    ge80 = sum(1 for r in recs if r["util"] >= 80.0)
    ge85 = sum(1 for r in recs if r["util"] >= 85.0)
    lt75 = sum(1 for r in recs if r["util"] < 75.0)
    avg_util = round(sum(r["util"] for r in recs) / len(recs), 2) if recs else 0.0
    avg_time = round(sum(r["runtime_s"] for r in recs) / len(recs), 2) if recs else 0.0
    min_gap = round(min((r["min_gap"] for r in recs if r["min_gap"] > 0), default=0.0), 4)

    clusters_out = []
    for cname, a, b, owner in CLUSTERS:
        sub = [r for r in recs if a <= r["id"] <= b]
        cn = sum(r["n"] for r in sub)
        cup = sum(r["n_upper"] for r in sub)
        cwa = sum(r["wa"] for r in sub)
        clusters_out.append({
            "cluster": cname,
            "owner": owner,
            "count": len(sub),
            "valid": sum(1 for r in sub if r["valid"]),
            "n": cn,
            "n_upper": cup,
            "ceil_pct": round(100.0 * cn / cup, 2) if cup else 0.0,
            "avg_util": round(sum(r["util"] for r in sub) / len(sub), 2) if sub else 0.0,
            "avg_time_s": round(sum(r["runtime_s"] for r in sub) / len(sub), 2) if sub else 0.0,
            "total_wa": round(cwa, 2),
            "ge80": sum(1 for r in sub if r["util"] >= 80.0),
            "lt75": sum(1 for r in sub if r["util"] < 75.0),
            "svg_ready": sum(1 for r in sub if r["has_solution"]),
        })

    # Histogram buckets
    buckets = [
        ("<75%", sum(1 for r in recs if r["util"] < 75.0)),
        ("75-80%", sum(1 for r in recs if 75.0 <= r["util"] < 80.0)),
        ("80-83%", sum(1 for r in recs if 80.0 <= r["util"] < 83.0)),
        ("83-85%", sum(1 for r in recs if 83.0 <= r["util"] < 85.0)),
        (">=85%", sum(1 for r in recs if r["util"] >= 85.0)),
    ]

    return {
        "brand": "TesseraX",
        "team": "UIT.CodongCanTinIU",
        "total_datasets": len(recs),
        "valid_count": valid_cnt,
        "total_n": total_n,
        "total_n_upper": total_up,
        "ceil_pct": round(100.0 * total_n / total_up, 2) if total_up else 0.0,
        "avg_util": avg_util,
        "avg_time_s": avg_time,
        "total_wa": round(total_wa, 2),
        "min_gap": min_gap,
        "ge80": ge80,
        "ge85": ge85,
        "lt75": lt75,
        "svg_ready": sum(1 for r in recs if r["has_solution"]),
        "clusters": clusters_out,
        "histogram": [{"label": k, "count": v} for k, v in buckets],
        "solvers": detect_solvers(),
    }


@app.get("/api/datasets")
def api_datasets(
    cluster: str = Query(default="all"),
    min_util: float = Query(default=0.0),
    max_util: float = Query(default=100.0),
    search: str = Query(default=""),
    only_svg: bool = Query(default=False),
    sort_by: str = Query(default="id"),
    desc: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
):
    recs = list(get_records().values())
    if cluster != "all":
        recs = [r for r in recs if r["cluster"] == cluster]
    recs = [r for r in recs if min_util <= r["util"] <= max_util]
    if only_svg:
        recs = [r for r in recs if r["has_solution"]]
    if search.strip():
        q = search.strip().lower()
        recs = [r for r in recs if q in r["file"].lower() or q in str(r["id"]) or q in r["version"].lower() or q in r["grid"].lower()]

    key_map = {
        "id": lambda r: r["id"],
        "util": lambda r: r["util"],
        "n": lambda r: r["n"],
        "ceil_pct": lambda r: r["ceil_pct"],
        "runtime_s": lambda r: r["runtime_s"],
        "wa": lambda r: r["wa"],
        "min_gap": lambda r: r["min_gap"],
    }
    recs.sort(key=key_map.get(sort_by, key_map["id"]), reverse=desc)
    total = len(recs)
    return {"total": total, "items": recs[offset : offset + limit]}


@app.get("/api/dataset/{sid}")
def api_dataset_detail(sid: int):
    recs = get_records()
    if sid not in recs:
        raise HTTPException(status_code=404, detail=f"Dataset {sid} not found")
    meta = recs[sid]
    sol_path = find_solution_path(sid)
    inp_path = find_input_path(sid)

    placements = []
    L, W = 6000.0, 1500.0
    radii: Dict[str, float] = {}
    if inp_path:
        inp = json.loads(inp_path.read_text(encoding="utf-8"))
        L = float(inp.get("L", 6000.0))
        W = float(inp.get("W", 1500.0))
        for p in inp.get("pieces", []):
            if "radius" in p:
                radii[p["id"]] = float(p["radius"])

    if sol_path:
        sol = json.loads(sol_path.read_text(encoding="utf-8"))
        for pl in sol.get("placements", []):
            item = dict(pl)
            if "center" in item and "radius" not in item:
                item["radius"] = radii.get(item.get("piece_id", ""), 25.0)
            placements.append(item)

    return {
        "meta": meta,
        "L": L,
        "W": W,
        "has_solution": sol_path is not None,
        "solution_file": str(sol_path.relative_to(ROOT)) if sol_path else None,
        "placements": placements,
    }


class VerifyRequest(BaseModel):
    sid: Optional[int] = None
    problem: Optional[Dict[str, Any]] = None
    solution: Dict[str, Any]


@app.post("/api/verify")
def api_verify(req: VerifyRequest):
    with tempfile.TemporaryDirectory(prefix="tx_verify_") as td:
        td_p = Path(td)
        if req.problem is not None:
            prob_path = td_p / "problem.json"
            prob_path.write_text(json.dumps(req.problem), encoding="utf-8")
        elif req.sid is not None:
            found = find_input_path(req.sid)
            if not found:
                raise HTTPException(status_code=404, detail=f"Input JSON for set_{req.sid:06d} not found on disk")
            prob_path = found
        else:
            raise HTTPException(status_code=400, detail="Provide either 'problem' JSON or 'sid'")

        sol_path = td_p / "solution.json"
        sol_path.write_text(json.dumps(req.solution), encoding="utf-8")
        res = run_exact_checker(prob_path, sol_path)
        return res


class SolveRequest(BaseModel):
    sid: Optional[int] = None
    problem: Optional[Dict[str, Any]] = None
    solver: str = "auto"
    time_limit: int = 10


@app.post("/api/solve")
def api_solve(req: SolveRequest):
    time_limit = max(3, min(60, int(req.time_limit)))
    solvers = detect_solvers()
    chosen = solvers[0] if req.solver == "auto" else next((s for s in solvers if s["id"] == req.solver), solvers[-1])

    with tempfile.TemporaryDirectory(prefix="tx_solve_") as td:
        td_p = Path(td)
        if req.problem is not None:
            prob_data = req.problem
            prob_path = td_p / "problem.json"
            prob_path.write_text(json.dumps(prob_data), encoding="utf-8")
        elif req.sid is not None:
            found = find_input_path(req.sid)
            if not found:
                raise HTTPException(status_code=404, detail=f"Input JSON for set_{req.sid:06d} not found on disk")
            prob_path = found
            prob_data = json.loads(prob_path.read_text(encoding="utf-8"))
        else:
            raise HTTPException(status_code=400, detail="Provide either 'problem' JSON or 'sid'")

        sol_path = td_p / "solution.json"
        t0 = time.perf_counter()
        solver_used = chosen["id"]

        if chosen["id"] == "v29x_native":
            subprocess.run(
                [chosen["path"], str(prob_path), str(sol_path), f"--time={time_limit}", f"--stall={max(4, time_limit // 2)}", "--threads=4", "--angles=16", "--step=3.0"],
                capture_output=True, text=True, timeout=time_limit + 20,
            )
        elif chosen["id"] == "v29x_wsl":
            # Stage into Windows TEMP accessible from WSL /mnt/c/...
            win_in = td_p / "wsl_in.json"
            win_out = td_p / "wsl_out.json"
            shutil.copy2(prob_path, win_in)
            wsl_in = subprocess.check_output(["wsl", "--cd", "~", "wslpath", "-a", str(win_in)], text=True).strip()
            wsl_out = subprocess.check_output(["wsl", "--cd", "~", "wslpath", "-a", str(win_out)], text=True).strip()
            subprocess.run(
                ["wsl", "--cd", "~", "-e", "bash", "-c", f"~/hack_run/solver_v29x '{wsl_in}' '{wsl_out}' --time={time_limit} --stall={max(4, time_limit // 2)} --threads=4 --angles=16 --step=3.0"],
                capture_output=True, text=True, timeout=time_limit + 25,
            )
            if win_out.is_file():
                shutil.copy2(win_out, sol_path)
        elif chosen["id"].endswith(".exe"):
            subprocess.run(
                [chosen["path"], str(prob_path), str(sol_path), str(time_limit)],
                capture_output=True, text=True, timeout=time_limit + 20,
            )

        # Fallback to guaranteed valid shelf solver if binary produced nothing
        if not sol_path.is_file() or sol_path.stat().st_size < 10:
            sol_obj = solve_python_shelf_fallback(prob_data)
            sol_path.write_text(json.dumps(sol_obj), encoding="utf-8")
            solver_used = "python_shelf"
        else:
            sol_obj = json.loads(sol_path.read_text(encoding="utf-8"))

        elapsed_s = round(time.perf_counter() - t0, 2)
        chk = run_exact_checker(prob_path, sol_path)

        radii = {p["id"]: float(p["radius"]) for p in prob_data.get("pieces", []) if "radius" in p}
        placements = []
        for pl in sol_obj.get("placements", []):
            item = dict(pl)
            if "center" in item and "radius" not in item:
                item["radius"] = radii.get(item.get("piece_id", ""), 25.0)
            placements.append(item)

        # Compute n_upper
        a_set = 0.0
        for p in prob_data.get("pieces", []):
            if "radius" in p:
                a_set += math.pi * float(p["radius"]) ** 2 * int(p["quantity"])
            else:
                pts = p["vertices"]
                area = abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))) * 0.5
                a_set += area * int(p["quantity"])
        L = float(prob_data.get("L", 6000.0))
        W = float(prob_data.get("W", 1500.0))
        n_upper = int((L * W) // a_set) if a_set > 0 else 0

        return {
            "solver_used": solver_used,
            "runtime_s": elapsed_s,
            "L": L,
            "W": W,
            "n_upper": n_upper,
            "checker": chk,
            "placements": placements,
            "raw_solution": sol_obj,
        }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    print(f"TesseraX Studio running at http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
