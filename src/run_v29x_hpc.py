#!/usr/bin/env python3
"""
Parallel runner for solver_v29x across 251..500 on uit-hpc (or local Linux).
- Verifies every candidate with exact src/checker.py (VALID=True, min_gap >= 1.0005 mm).
- Atomically updates outputs/<batch>/out_set_XXXXXX.json and results/results_<batch>.csv
  whenever new_n > old_n (or same n with >=15% faster runtime & min_gap >= 1.0010).
- Supports filtering by --max-util (e.g. 80.0 for Pass 2 boost) and --start/--end.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKER_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checker.py")
BATCHES = [
    (251, 300, "251_300"),
    (301, 350, "301_350"),
    (351, 400, "351_400"),
    (401, 450, "401_450"),
    (451, 500, "451_500"),
]
CSV_FIELDS = ["id", "file", "n", "n_upper", "wa", "util", "min_gap", "solver_ms", "grid", "valid", "version"]
RE_NEW_BEST = re.compile(r"\[(\d+\.\d+)s\] New best: N=(\d+)/(\d+) .* via (\S+)")
RE_CHECKER = re.compile(
    r"VALID=(True|False)\s*\|\s*n=(\d+)\s*\|\s*WA=([0-9.]+)\s*mm2\s*\|\s*Util=([0-9.]+)%\s*\|\s*min_gap=([0-9.]+)\s*mm\s*\|\s*errors=(\d+)"
)

csv_lock = threading.Lock()


def batch_for(idx: int) -> str:
    for a, b, name in BATCHES:
        if a <= idx <= b:
            return name
    raise ValueError(f"ID out of 251..500: {idx}")


def load_all_csvs():
    rows = {}
    for _, _, bname in BATCHES:
        p = os.path.join(ROOT, "results", f"results_{bname}.csv")
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[int(r["id"])] = r
    return rows


def save_batch_csv(bname: str, all_rows: dict):
    a, b = [x[:2] for x in BATCHES if x[2] == bname][0]
    p = os.path.join(ROOT, "results", f"results_{bname}.csv")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for idx in range(a, b + 1):
            if idx in all_rows:
                w.writerow({k: all_rows[idx].get(k, "") for k in CSV_FIELDS})
    os.replace(tmp, p)


def solve_one(idx: int, old_row: dict, args, solver_bin: str, train_dir: str):
    inp = os.path.join(train_dir, f"set_{idx:06d}.json")
    bname = batch_for(idx)
    out_dst = os.path.join(ROOT, "outputs", bname, f"out_set_{idx:06d}.json")
    os.makedirs(os.path.dirname(out_dst), exist_ok=True)

    fd, tmp_out = tempfile.mkstemp(prefix=f"v29x_{idx}_", suffix=".json")
    os.close(fd)
    try:
        cmd = [
            solver_bin,
            inp,
            tmp_out,
            f"--time={args.time}",
            f"--stall={args.stall}",
            f"--threads={args.threads}",
            f"--angles={args.angles}",
            f"--step={args.step}",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.time + 30)
        dt = time.perf_counter() - t0
        if proc.returncode != 0 or not os.path.exists(tmp_out) or os.path.getsize(tmp_out) < 10:
            return idx, "ERR", old_row, None, dt

        chk = subprocess.run([sys.executable, CHECKER_PY, inp, tmp_out], capture_output=True, text=True, timeout=240)
        mc = RE_CHECKER.search(chk.stdout)
        if chk.returncode != 0 or not mc or mc.group(1) != "True" or int(mc.group(6)) != 0:
            return idx, f"INVALID({chk.stdout.strip()[:60]})", old_row, None, dt

        new_n = int(mc.group(2))
        new_wa = float(mc.group(3))
        new_util = float(mc.group(4))
        new_gap = float(mc.group(5))
        if new_gap < 1.0005:
            return idx, f"LOW_GAP({new_gap:.4f})", old_row, None, dt

        n_up = int(old_row["n_upper"]) if old_row and old_row.get("n_upper") else 0
        if n_up == 0 and new_n > 0:
            a_set = (9000000.0 - new_wa) / new_n
            n_up = int(9000000.0 // a_set) if a_set > 0 else new_n
        new_ms = round(dt * 1000.0, 1)

        best_method = "v29x_substrip"
        for line in proc.stderr.splitlines():
            m = RE_NEW_BEST.search(line)
            if m and int(m.group(2)) == new_n:
                meth = m.group(4)
                if ":" in meth:
                    meth = meth.split(":", 1)[1]
                best_method = meth

        old_n = int(old_row["n"]) if old_row else 0
        old_ms = float(old_row["solver_ms"]) if old_row else 1e9

        improved_n = new_n > old_n
        improved_t = (new_n == old_n and new_n > 0 and new_gap >= 1.0010 and new_ms < old_ms * 0.85 and args.keep_faster)

        if improved_n or improved_t:
            shutil.move(tmp_out, out_dst)
            new_row = {
                "id": str(idx),
                "file": f"set_{idx:06d}.json",
                "n": str(new_n),
                "n_upper": str(n_up),
                "wa": f"{new_wa:.2f}",
                "util": f"{new_util:.2f}",
                "min_gap": f"{new_gap:.4f}",
                "solver_ms": f"{new_ms:.1f}",
                "grid": best_method,
                "valid": "True",
                "version": args.tag,
            }
            status = f"+{new_n - old_n}" if improved_n else "FASTER"
            return idx, status, old_row, new_row, dt

        return idx, "KEEP", old_row, None, dt
    except Exception as e:
        return idx, f"EXC:{e}", old_row, None, 0.0
    finally:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=251)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--time", type=int, default=25)
    ap.add_argument("--stall", type=int, default=8)
    ap.add_argument("--angles", type=int, default=16)
    ap.add_argument("--step", type=float, default=3.0)
    ap.add_argument("--max-util", type=float, default=100.0)
    ap.add_argument("--tag", type=str, default="v29x_substrip")
    ap.add_argument("--keep-faster", action="store_true")
    ap.add_argument("--train-dir", type=str, default=os.path.join(ROOT, "_train_data", "train"))
    ap.add_argument("--solver", type=str, default=os.path.join(ROOT, "src", "solver_v29x"))
    args = ap.parse_args()

    all_rows = load_all_csvs()
    targets = []
    for idx in range(args.start, args.end + 1):
        r = all_rows.get(idx)
        util = float(r["util"]) if r else 0.0
        n_cur = int(r["n"]) if r else 0
        n_up = int(r["n_upper"]) if r else 999
        if util < args.max_util and n_cur < n_up:
            targets.append(idx)

    # Run weakest sets first so biggest gains happen immediately
    targets.sort(key=lambda i: float(all_rows[i]["util"]) if i in all_rows else 0.0)

    print(
        f"=== v29x SWEEP: {len(targets)} sets ({args.start}..{args.end}, max_util<{args.max_util}%) | "
        f"workers={args.workers} x threads={args.threads} | time={args.time}s stall={args.stall}s tag={args.tag} ===",
        flush=True,
    )

    t_start = time.time()
    done = 0
    upgraded_n = 0
    upgraded_t = 0
    gain_n = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(solve_one, idx, all_rows.get(idx), args, args.solver, args.train_dir): idx for idx in targets}
        for fut in as_completed(futs):
            idx, status, old_row, new_row, dt = fut.result()
            done += 1
            old_n = int(old_row["n"]) if old_row else 0
            old_u = float(old_row["util"]) if old_row else 0.0
            if new_row is not None:
                with csv_lock:
                    all_rows[idx] = new_row
                    save_batch_csv(batch_for(idx), all_rows)
                dn = int(new_row["n"]) - old_n
                if dn > 0:
                    upgraded_n += 1
                    gain_n += dn
                    print(
                        f"[{done:3d}/{len(targets)}] UPGRADE set_{idx:06d}: n {old_n}->{new_row['n']}/{new_row['n_upper']} (+{dn}) | "
                        f"util {old_u:.2f}%->{new_row['util']}% | gap={new_row['min_gap']} | {dt:.1f}s ({new_row['grid']})",
                        flush=True,
                    )
                else:
                    upgraded_t += 1
                    print(
                        f"[{done:3d}/{len(targets)}] FASTER  set_{idx:06d}: n={new_row['n']}/{new_row['n_upper']} ({new_row['util']}%) | "
                        f"{float(old_row['solver_ms'])/1000:.1f}s->{dt:.1f}s",
                        flush=True,
                    )
            elif status != "KEEP":
                print(f"[{done:3d}/{len(targets)}] {status} set_{idx:06d} ({dt:.1f}s)", flush=True)
            elif done % 20 == 0 or done == len(targets):
                elapsed = time.time() - t_start
                print(
                    f"... progress {done}/{len(targets)} ({elapsed:.0f}s) | +{upgraded_n} sets upgraded (+{gain_n} total n), {upgraded_t} faster",
                    flush=True,
                )

    # Final summary across 251..500
    vals = [all_rows[i] for i in range(251, 501) if i in all_rows]
    tot_n = sum(int(r["n"]) for r in vals)
    tot_up = sum(int(r["n_upper"]) for r in vals)
    mean_u = sum(float(r["util"]) for r in vals) / len(vals)
    ge80 = sum(1 for r in vals if float(r["util"]) >= 80.0)
    lt75 = sum(1 for r in vals if float(r["util"]) < 75.0)
    tot_wa = sum(float(r["wa"]) for r in vals)
    avg_t = sum(float(r["solver_ms"]) for r in vals) / len(vals) / 1000.0
    print(
        f"=== DONE in {time.time()-t_start:.1f}s | +{upgraded_n} upgraded (+{gain_n} n), {upgraded_t} faster ===\n"
        f"251..500 TOTAL: n={tot_n}/{tot_up} ({100*tot_n/tot_up:.2f}% cap) | mean={mean_u:.2f}% | >=80%: {ge80}/250 | <75%: {lt75} | WA={tot_wa:,.1f} | avg_t={avg_t:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
