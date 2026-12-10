import csv
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = r"g:\My Drive\ITHackathon_2026_Test"
SUB_REPO = os.path.join(ROOT, "HCMIU-HACKATHON-2026")
V11_EXE = os.path.join(ROOT, "v11_lns.exe")
CHECKER = os.path.join(ROOT, "checker.py")
SYNC = os.path.join(ROOT, "sync_sheet.py")
TRAIN_DIR = os.path.join(ROOT, "repo", "train")


def upgrade_one(row, out_dir, sub_out_dir, max_util, budget_sec, seed, cell_mm):
    fname = row["file"]
    old_n = int(row["n"])
    n_up = int(row["n_upper"])
    old_util = float(row["util"])

    if old_n >= n_up or old_util >= max_util:
        return row, False

    in_path = os.path.join(TRAIN_DIR, fname)
    final_out = os.path.join(out_dir, f"out_{fname}")
    tmp_out = os.path.join(out_dir, f"tmp_v11_{fname}")
    if os.path.exists(tmp_out):
        os.remove(tmp_out)

    res = subprocess.run(
        [V11_EXE, in_path, tmp_out, str(old_n), str(budget_sec), str(seed), str(cell_mm)],
        capture_output=True,
        text=True,
    )
    out_txt = res.stdout.strip()
    m = re.search(
        r"IMPROVED=(\d+)\s*\|\s*n=(\d+)/(\d+)\s*\|\s*WA=([\d.]+)\s*\|\s*Util=([\d.]+)%\s*\|\s*iters=(\d+)\s*\|\s*total=([\d.]+)ms\s*\[([^\]]+)\]",
        out_txt,
    )
    if not m or int(m.group(1)) == 0:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        return row, False

    new_n = int(m.group(2))
    new_wa = float(m.group(4))
    new_util = float(m.group(5))
    new_ms = float(m.group(7))
    new_grid = m.group(8)

    chk = subprocess.run(
        [sys.executable, CHECKER, in_path, tmp_out],
        capture_output=True,
        text=True,
    )
    chk_out = chk.stdout.strip()
    valid = (chk.returncode == 0) and ("VALID=True" in chk_out)
    if valid and new_n > old_n:
        shutil.move(tmp_out, final_out)
        shutil.copy2(final_out, os.path.join(sub_out_dir, f"out_{fname}"))
        mg = re.search(r"min_gap=([\d.]+)", chk_out)
        min_gap = float(mg.group(1)) if mg else 1.0012
        new_row = dict(row)
        new_row["n"] = str(new_n)
        new_row["wa"] = f"{new_wa:.2f}"
        new_row["util"] = f"{new_util:.2f}"
        new_row["min_gap"] = f"{min_gap:.4f}"
        new_row["solver_ms"] = f"{new_ms:.1f}"
        new_row["grid"] = new_grid
        new_row["valid"] = "True"
        new_row["version"] = "v11-lns"
        return new_row, True
    else:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        return row, False


def process_batch(s, e, max_util, budget_sec, seed, cell_mm, workers):
    csv_path = os.path.join(ROOT, f"results_{s}_{e}.csv")
    out_dir = os.path.join(ROOT, f"out_{s}_{e}")
    sub_out_dir = os.path.join(SUB_REPO, "outputs", f"{s}_{e}")

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    target_cnt = sum(1 for r in rows if float(r["util"]) < max_util and int(r["n"]) < int(r["n_upper"]))
    if target_cnt == 0:
        return 0
    old_n = sum(int(r["n"]) for r in rows)
    old_u = sum(float(r["util"]) for r in rows) / len(rows)

    print(f"\n=== V11 LNS BATCH {s}..{e} ({target_cnt} sets <{max_util}%, budget={budget_sec}s, cell={cell_mm}, seed={seed}) ===", flush=True)
    t0 = time.perf_counter()
    new_rows = []
    imp_cnt = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(upgrade_one, r, out_dir, sub_out_dir, max_util, budget_sec, seed, cell_mm): r for r in rows}
        for fut in as_completed(futs):
            nr, imp = fut.result()
            new_rows.append(nr)
            if imp:
                imp_cnt += 1
                print(
                    f"  [+] {nr['file']} UPGRADED => n={nr['n']}/{nr['n_upper']} "
                    f"Util={nr['util']}% gap={nr['min_gap']}mm t={nr['solver_ms']}ms [{nr['grid']}]",
                    flush=True,
                )

    new_rows.sort(key=lambda x: int(x["id"]))
    fieldnames = ["id", "file", "n", "n_upper", "wa", "util", "min_gap", "solver_ms", "grid", "valid", "version"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in new_rows:
            w.writerow({k: r.get(k, "v10-opt-p4") for k in fieldnames})
    shutil.copy2(csv_path, os.path.join(SUB_REPO, "results", f"results_{s}_{e}.csv"))

    new_n = sum(int(r["n"]) for r in new_rows)
    new_u = sum(float(r["util"]) for r in new_rows) / len(new_rows)
    rem_lt75 = sum(1 for r in new_rows if float(r["util"]) < 75.0)
    print(
        f"Batch {s}..{e} DONE in {time.perf_counter()-t0:.1f}s | Improved: {imp_cnt}/{target_cnt} | "
        f"n: {old_n}->{new_n} (+{new_n-old_n}) | Util: {old_u:.2f}%->{new_u:.2f}% | remaining <75%: {rem_lt75}",
        flush=True,
    )
    if imp_cnt > 0:
        subprocess.run([sys.executable, SYNC, "upload", csv_path, "v11-lns"], check=True)
    return imp_cnt


if __name__ == "__main__":
    max_util = float(sys.argv[1]) if len(sys.argv) > 1 else 75.0
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    cell_mm = float(sys.argv[4]) if len(sys.argv) > 4 else 1.25
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    tot_imp = 0
    for s, e in [(251, 300), (301, 350), (351, 400), (401, 450), (451, 500)]:
        tot_imp += process_batch(s, e, max_util, budget, seed, cell_mm, workers)
    print(f"\n=== V11 PASS COMPLETE | TOTAL UPGRADED: {tot_imp} ===")
