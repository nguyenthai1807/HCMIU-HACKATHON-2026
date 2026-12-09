import csv
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = r"g:\My Drive\ITHackathon_2026_Test"
SPARROW8 = os.path.join(ROOT, "sparrow_v8.exe")
CHECKER = os.path.join(ROOT, "checker.py")
SYNC = os.path.join(ROOT, "sync_sheet.py")
TRAIN_DIR = os.path.join(ROOT, "repo", "train")
SUB_REPO = os.path.join(ROOT, "HCMIU-HACKATHON-2026")


def upgrade_one(row, out_dir, sub_out_dir, budget_sec):
    fname = row["file"]
    old_n = int(row["n"])
    n_up = int(row["n_upper"])
    old_util = float(row["util"])

    if old_n >= n_up or old_util >= 84.0:
        row.setdefault("version", "v6.1")
        return row, False

    in_path = os.path.join(TRAIN_DIR, fname)
    final_out = os.path.join(out_dir, f"out_{fname}")
    tmp_out = os.path.join(out_dir, f"tmp_v8_{fname}")
    if os.path.exists(tmp_out):
        os.remove(tmp_out)

    res = subprocess.run(
        [SPARROW8, in_path, tmp_out, str(old_n), str(budget_sec)],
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
        row.setdefault("version", "v6.1")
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
        min_gap = float(mg.group(1)) if mg else 1.003
        new_row = dict(row)
        new_row["n"] = str(new_n)
        new_row["wa"] = f"{new_wa:.2f}"
        new_row["util"] = f"{new_util:.2f}"
        new_row["min_gap"] = f"{min_gap:.4f}"
        new_row["solver_ms"] = f"{new_ms:.1f}"
        new_row["grid"] = new_grid
        new_row["valid"] = "True"
        new_row["version"] = "v8-sparrow"
        return new_row, True
    else:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        row.setdefault("version", "v6.1")
        return row, False


def process_batch(s, e, workers=6, budget_sec=18.0):
    csv_path = os.path.join(ROOT, f"results_{s}_{e}.csv")
    out_dir = os.path.join(ROOT, f"out_{s}_{e}")
    sub_out_dir = os.path.join(SUB_REPO, "outputs", f"{s}_{e}")
    os.makedirs(sub_out_dir, exist_ok=True)

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    old_total_n = sum(int(r["n"]) for r in rows)
    old_avg_util = sum(float(r["util"]) for r in rows) / len(rows)

    print(f"\n=== V8 SPARROW (1mm+24ang+compact) BATCH {s}..{e} (budget={budget_sec}s) ===", flush=True)
    t0 = time.perf_counter()
    new_rows = []
    improved_cnt = 0
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(upgrade_one, r, out_dir, sub_out_dir, budget_sec): r for r in rows}
        for fut in as_completed(futs):
            nr, imp = fut.result()
            new_rows.append(nr)
            done += 1
            if imp:
                improved_cnt += 1
                print(
                    f"  [+] {nr['file']} UPGRADED => n={nr['n']}/{nr['n_upper']} "
                    f"Util={nr['util']}% gap={nr['min_gap']}mm [{nr['grid']}]",
                    flush=True,
                )
            elif done % 15 == 0:
                print(f"  ... progress {done}/{len(rows)} ({improved_cnt} improved so far)", flush=True)

    new_rows.sort(key=lambda x: int(x["id"]))
    fieldnames = ["id", "file", "n", "n_upper", "wa", "util", "min_gap", "solver_ms", "grid", "valid", "version"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in new_rows:
            w.writerow({k: r.get(k, "v6.1") for k in fieldnames})
    shutil.copy2(csv_path, os.path.join(SUB_REPO, "results", f"results_{s}_{e}.csv"))

    new_total_n = sum(int(r["n"]) for r in new_rows)
    new_avg_util = sum(float(r["util"]) for r in new_rows) / len(new_rows)
    dt = time.perf_counter() - t0
    print(
        f"Batch {s}..{e} DONE in {dt:.1f}s | Improved: {improved_cnt}/50 | "
        f"n: {old_total_n} -> {new_total_n} (+{new_total_n - old_total_n}) | "
        f"Avg Util: {old_avg_util:.2f}% -> {new_avg_util:.2f}% (+{new_avg_util - old_avg_util:.2f}%)",
        flush=True,
    )

    subprocess.run([sys.executable, SYNC, "upload", csv_path, "v8-sparrow"], check=True)


if __name__ == "__main__":
    batches = [(251, 300), (301, 350), (351, 400), (401, 450), (451, 500)]
    for s, e in batches:
        process_batch(s, e, workers=6, budget_sec=18.0)
    print("\n=== ALL 5 BATCHES (251..500) V8 SPARROW UPGRADE COMPLETE ===")
