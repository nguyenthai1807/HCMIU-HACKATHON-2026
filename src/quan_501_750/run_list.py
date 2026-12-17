import os, re, sys, json, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checker

def main():
    solver_bin = sys.argv[1]
    in_dir = sys.argv[2]
    out_dir = sys.argv[3]
    list_file = sys.argv[4]
    time_s = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    csv_out = sys.argv[6] if len(sys.argv) > 6 else os.path.join(out_dir, "v29_results.csv")

    os.makedirs(out_dir, exist_ok=True)
    items = []
    with open(list_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                items.append((int(parts[0]), int(parts[1])))

    pat = re.compile(r"\[(\d+\.\d+)s\] New best: N=(\d+)/(\d+) .* via (\S+)")
    imp_cnt = 0
    green_cnt = 0

    with open(csv_out, "w", encoding="utf-8") as fout:
        fout.write("id,old_n,new_n,n_upper,wa,util_pct,min_gap,best_t,total_t,method,valid\n")
        for i, (sid, old_n) in enumerate(items, 1):
            inp = os.path.join(in_dir, f"set_{sid:06d}.json")
            out = os.path.join(out_dir, f"set_{sid:06d}.json")
            if not os.path.exists(inp):
                continue
            t0 = time.time()
            p = subprocess.run(
                [solver_bin, inp, out, f"--time={time_s}", "--angles=16", "--step=3.0"],
                capture_output=True, text=True
            )
            dt = time.time() - t0
            if not os.path.exists(out):
                print(f"[{i}/{len(items)}] set_{sid:06d} NO_OUT ({dt:.2f}s)", flush=True)
                continue
            with open(inp) as f: p_data = json.load(f)
            with open(out) as f: s_data = json.load(f)
            res = checker.check_solution(p_data, s_data)
            n_new = int(res["n_sets"])
            n_up = int(9000000.0 // res["set_area"])
            util_pct = res["utilization"] * 100.0
            best_t = dt
            best_method = "v29"
            for line in p.stderr.splitlines():
                m = pat.search(line)
                if m:
                    best_t = float(m.group(1))
                    meth = m.group(4)
                    best_method = meth.split(":", 1)[1] if ":" in meth else meth
            ok = bool(res["valid"])
            tag = "KEEP"
            if ok and n_new > old_n:
                imp_cnt += 1
                tag = "GREEN!" if util_pct > 80.0 else "IMP"
                if util_pct > 80.0:
                    green_cnt += 1
                fout.write(f"{sid},{old_n},{n_new},{n_up},{res['waste_area']:.2f},{util_pct:.2f},{res['min_gap']:.4f},{best_t:.2f},{dt:.2f},{best_method},1\n")
                fout.flush()
            print(f"[{i:3d}/{len(items)}] set_{sid:06d} | {old_n}->{n_new}/{n_up} | util={util_pct:5.2f}% | gap={res['min_gap']:.4f} | t={dt:5.2f}s (best@{best_t:.2f}s) | {tag}", flush=True)

    print(f"=== DONE: improved={imp_cnt}/{len(items)} | new_green={green_cnt} ===", flush=True)

if __name__ == "__main__":
    main()
