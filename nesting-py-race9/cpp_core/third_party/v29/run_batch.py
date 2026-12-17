import os
import re
import sys
import json
import time
import subprocess
import checker


def get_batch_label(idx: int) -> str:
    if idx <= 800:
        return "751-800"
    if idx <= 850:
        return "801-850"
    if idx <= 900:
        return "851-900"
    if idx <= 950:
        return "901-950"
    return "951-999"


def fmt_num(val: float, decimals: int) -> str:
    return f"{val:.{decimals}f}".replace(".", "\\,")


def make_row_str(idx: int, p_data: dict, res: dict, runtime: float, method: str, version: str) -> str:
    pieces = p_data["pieces"]
    n_types = len(pieces)
    qty_per_set = sum(p["quantity"] for p in pieces)
    set_area = res["set_area"]
    n_upper = int(9000000.0 // set_area)
    n = int(res["n_sets"])
    wa = res["waste_area"]
    util_pct = res["utilization"] * 100.0
    min_gap = res["min_gap"]
    valid_mark = "✅" if res["valid"] else "❌"
    note = "Tốt (>=80%)" if util_pct >= 80.0 and res["valid"] else ""
    fields = [
        str(idx),
        f"set_{idx:06d}.json",
        get_batch_label(idx),
        str(n_types),
        str(qty_per_set),
        f"{n} / {n_upper}",
        str(n),
        str(n_upper),
        fmt_num(wa, 2),
        fmt_num(util_pct, 2),
        fmt_num(min_gap, 4),
        fmt_num(runtime, 2),
        valid_mark,
        method,
        version,
        note,
    ]
    return ",".join(fields)


def main():
    start_id = int(sys.argv[1]) if len(sys.argv) > 1 else 761
    end_id = int(sys.argv[2]) if len(sys.argv) > 2 else 770
    time_s = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    version = sys.argv[4] if len(sys.argv) > 4 else "v23"

    os.makedirs("solutions", exist_ok=True)

    tn10 = tn20 = tnf = tup = 0
    usum = tsum = 0.0
    n_files = 0
    pat = re.compile(r"\[(\d+\.\d+)s\] New best: N=(\d+)/(\d+) .* via (\S+)")
    rows = []

    print_hdr = f"{'File':<15} | {'N@10s':<5} | {'N@20s':<5} | {'N@'+str(time_s)+'s':<6} | {'Up':<3} | {'%Trần':<7} | {'Util%':<7} | {'Best@t':<6} | {'TotalT':<6} | {'MinGap':<7} | {'Valid':<5}"
    print(print_hdr)
    print("-" * 101)

    for idx in range(start_id, end_id + 1):
        inp = f"ITHackathon/train/set_{idx:06d}.json"
        out = f"solutions/set_{idx:06d}.json"
        t0 = time.time()
        p = subprocess.run(
            ["./solver.exe", inp, out, f"--time={time_s}", "--angles=16", "--step=3.0"],
            capture_output=True, text=True
        )
        dt = time.time() - t0
        with open(inp) as f:
            p_data = json.load(f)
        with open(out) as f:
            s_data = json.load(f)
        res = checker.check_solution(p_data, s_data)

        n_up = int(9000000.0 // res["set_area"])
        n_final = int(res["n_sets"])
        n10 = n20 = 0
        best_t = 0.0
        best_method = "colfit_ortho_bot"
        for line in p.stderr.splitlines():
            m = pat.search(line)
            if m:
                ts = float(m.group(1))
                nv = int(m.group(2))
                meth = m.group(4)
                if ":" in meth:
                    meth = meth.split(":", 1)[1]
                if ts <= 10.0:
                    n10 = max(n10, nv)
                if ts <= 20.0:
                    n20 = max(n20, nv)
                if nv == n_final:
                    best_t = ts
                    best_method = meth
        if n20 < n10:
            n20 = n10

        rows.append({"id": idx, "row_num": idx - 751 + 2, "row_str": make_row_str(idx, p_data, res, dt, best_method, version)})

        util_pct = res["utilization"] * 100.0
        ceil_pct = 100.0 * n_final / n_up
        tn10 += n10
        tn20 += n20
        tnf += n_final
        tup += n_up
        usum += util_pct
        tsum += dt
        n_files += 1

        print(f"set_{idx:06d}.json | {n10:5d} | {n20:5d} | {n_final:6d} | {n_up:3d} | {ceil_pct:6.2f}% | {util_pct:6.2f}% | {best_t:5.2f}s | {dt:5.2f}s | {res['min_gap']:7.4f} | {str(res['valid']):<5}", flush=True)

    with open("last_batch_rows.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("-" * 101)
    print(f"SUMMARY ({n_files} files): @10s={tn10}/{tup} ({100.0*tn10/tup:.2f}%) | @20s={tn20}/{tup} ({100.0*tn20/tup:.2f}%) | @{time_s}s={tnf}/{tup} ({100.0*tnf/tup:.2f}%) | Util TB={usum/n_files:.2f}% | Time TB={tsum/n_files:.2f}s")


if __name__ == "__main__":
    main()
