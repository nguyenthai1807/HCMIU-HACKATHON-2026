import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

SPREADSHEET_ID = "1C5boS-sBF6Zt97UUhdsaz7Umntxp36pqnsKjAV6jqVY"
TRAIN_DIR = r"g:\My Drive\ITHackathon_2026_Test\repo\train"

# Detailed columns matching Image 1 + numeric columns for Dashboard formulas
HEADERS = [
    "ID",
    "File dữ liệu",
    "Batch",
    "Số loại mảnh",
    "Số mảnh / bộ",
    "Kết quả n / n_upper",
    "n",
    "n_upper",
    "Vải thừa WA (mm²)",
    "Tỉ lệ dùng vải (%)",
    "Khe nhỏ nhất (mm)",
    "Thời gian chạy (s)",
    "Hợp lệ",
    "Grid / Method",
    "Solver Version",
    "Ghi chú",
]


def run_gsheets(args):
    exe = shutil.which("gsheets") or "gsheets"
    cmd = [exe] + args
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print("CMD FAILED:", " ".join(cmd), file=sys.stderr)
        print("STDOUT:", res.stdout, file=sys.stderr)
        print("STDERR:", res.stderr, file=sys.stderr)
        raise RuntimeError(f"gsheets failed: {res.stderr or res.stdout}")
    return res.stdout


def get_existing_sheets():
    out = run_gsheets(["readonly", "list-sheets", SPREADSHEET_ID, "--json"])
    data = json.loads(out)
    items = data.get("sheets", data.get("data", [])) if isinstance(data, dict) else data
    return {s["title"]: s["sheetId"] if "sheetId" in s else s.get("id", 0) for s in items}


def get_piece_meta(idx):
    p = os.path.join(TRAIN_DIR, f"set_{idx:06d}.json")
    if not os.path.exists(p):
        return 0, 0
    d = json.load(open(p, "r", encoding="utf-8"))
    ntypes = len(d["pieces"])
    npcs = sum(x["quantity"] for x in d["pieces"])
    return ntypes, npcs


def update_headers_and_dashboard():
    sheets = get_existing_sheets()
    tabs = ["Data_000_250", "Data_251_500", "Data_501_750", "Data_751_999"]

    # Column letters in new layout:
    # G = n, H = n_upper, I = WA, J = Util (%), K = min_gap, L = Runtime (s), M = Valid ("✅")
    dash_rows = [
        ["IT HACKATHON 2026 - THỐNG KÊ CHI TIẾT GIÁC SƠ ĐỒ CẮT VẢI (1,000 DATASET)", "", "", "", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "", "", "", ""],
        ["1. TỔNG HỢP THEO PHÂN CÔNG 4 CỤM (1,000 TẬP)", "", "", "", "", "", "", "", "", "", ""],
        ["Cụm dữ liệu", "Tab chi tiết", "Tổng số tập", "Đã chạy", "Hợp lệ (✅)", "Tổng n", "Tổng n_upper", "% Trần", "Tỉ lệ dùng vải TB (%)", "Tổng WA (mm²)", "Thời gian TB (s)"],
        ["000 - 250", "Data_000_250", 251, "=COUNT(Data_000_250!G2:G252)", '=COUNTIF(Data_000_250!M2:M252;"✅")', "=SUM(Data_000_250!G2:G252)", "=SUM(Data_000_250!H2:H252)", "=IF(G5=0;0;ROUND(F5/G5*100;2))", "=IFERROR(ROUND(AVERAGE(Data_000_250!J2:J252);2);0)", "=ROUND(SUM(Data_000_250!I2:I252);2)", "=IFERROR(ROUND(AVERAGE(Data_000_250!L2:L252);2);0)"],
        ["251 - 500 (Của bạn)", "Data_251_500", 250, "=COUNT(Data_251_500!G2:G251)", '=COUNTIF(Data_251_500!M2:M251;"✅")', "=SUM(Data_251_500!G2:G251)", "=SUM(Data_251_500!H2:H251)", "=IF(G6=0;0;ROUND(F6/G6*100;2))", "=IFERROR(ROUND(AVERAGE(Data_251_500!J2:J251);2);0)", "=ROUND(SUM(Data_251_500!I2:I251);2)", "=IFERROR(ROUND(AVERAGE(Data_251_500!L2:L251);2);0)"],
        ["501 - 750", "Data_501_750", 250, "=COUNT(Data_501_750!G2:G251)", '=COUNTIF(Data_501_750!M2:M251;"✅")', "=SUM(Data_501_750!G2:G251)", "=SUM(Data_501_750!H2:H251)", "=IF(G7=0;0;ROUND(F7/G7*100;2))", "=IFERROR(ROUND(AVERAGE(Data_501_750!J2:J251);2);0)", "=ROUND(SUM(Data_501_750!I2:I251);2)", "=IFERROR(ROUND(AVERAGE(Data_501_750!L2:L251);2);0)"],
        ["751 - 999", "Data_751_999", 249, "=COUNT(Data_751_999!G2:G250)", '=COUNTIF(Data_751_999!M2:M250;"✅")', "=SUM(Data_751_999!G2:G250)", "=SUM(Data_751_999!H2:H250)", "=IF(G8=0;0;ROUND(F8/G8*100;2))", "=IFERROR(ROUND(AVERAGE(Data_751_999!J2:J250);2);0)", "=ROUND(SUM(Data_751_999!I2:I250);2)", "=IFERROR(ROUND(AVERAGE(Data_751_999!L2:L250);2);0)"],
        ["TỔNG CỘNG", "Toàn bộ", "=SUM(C5:C8)", "=SUM(D5:D8)", "=SUM(E5:E8)", "=SUM(F5:F8)", "=SUM(G5:G8)", "=IF(G9=0;0;ROUND(F9/G9*100;2))", "=IF(D9=0;0;ROUND(SUMPRODUCT(D5:D8;I5:I8)/D9;2))", "=ROUND(SUM(J5:J8);2)", "=IF(D9=0;0;ROUND(SUMPRODUCT(D5:D8;K5:K8)/D9;2))"],
        ["", "", "", "", "", "", "", "", "", "", ""],
        ["2. CHI TIẾT TỪNG BATCH 50 TẬP TRONG DẢI 251 - 500", "", "", "", "", "", "", "", "", "", ""],
        ["Batch", "Dòng", "Số tập", "Đã chạy", "Hợp lệ (✅)", "Tổng n", "Tổng n_upper", "% Trần", "Util TB (%)", "Util Min (%)", "Util Max (%)"],
        ["251 - 300", "2 -> 51", 50, "=COUNT(Data_251_500!G2:G51)", '=COUNTIF(Data_251_500!M2:M51;"✅")', "=SUM(Data_251_500!G2:G51)", "=SUM(Data_251_500!H2:H51)", "=IF(G13=0;0;ROUND(F13/G13*100;2))", "=IFERROR(ROUND(AVERAGE(Data_251_500!J2:J51);2);0)", "=IFERROR(ROUND(MIN(Data_251_500!J2:J51);2);0)", "=IFERROR(ROUND(MAX(Data_251_500!J2:J51);2);0)"],
        ["301 - 350", "52 -> 101", 50, "=COUNT(Data_251_500!G52:G101)", '=COUNTIF(Data_251_500!M52:M101;"✅")', "=SUM(Data_251_500!G52:G101)", "=SUM(Data_251_500!H52:H101)", "=IF(G14=0;0;ROUND(F14/G14*100;2))", "=IFERROR(ROUND(AVERAGE(Data_251_500!J52:J101);2);0)", "=IFERROR(ROUND(MIN(Data_251_500!J52:J101);2);0)", "=IFERROR(ROUND(MAX(Data_251_500!J52:J101);2);0)"],
        ["351 - 400", "102 -> 151", 50, "=COUNT(Data_251_500!G102:G151)", '=COUNTIF(Data_251_500!M102:M151;"✅")', "=SUM(Data_251_500!G102:G151)", "=SUM(Data_251_500!H102:H151)", "=IF(G15=0;0;ROUND(F15/G15*100;2))", "=IFERROR(ROUND(AVERAGE(Data_251_500!J102:J151);2);0)", "=IFERROR(ROUND(MIN(Data_251_500!J102:J151);2);0)", "=IFERROR(ROUND(MAX(Data_251_500!J102:J151);2);0)"],
        ["401 - 450", "152 -> 201", 50, "=COUNT(Data_251_500!G152:G201)", '=COUNTIF(Data_251_500!M152:M201;"✅")', "=SUM(Data_251_500!G152:G201)", "=SUM(Data_251_500!H152:H201)", "=IF(G16=0;0;ROUND(F16/G16*100;2))", "=IFERROR(ROUND(AVERAGE(Data_251_500!J152:J201);2);0)", "=IFERROR(ROUND(MIN(Data_251_500!J152:J201);2);0)", "=IFERROR(ROUND(MAX(Data_251_500!J152:J201);2);0)"],
        ["451 - 500", "202 -> 251", 50, "=COUNT(Data_251_500!G202:G251)", '=COUNTIF(Data_251_500!M202:M251;"✅")', "=SUM(Data_251_500!G202:G251)", "=SUM(Data_251_500!H202:H251)", "=IF(G17=0;0;ROUND(F17/G17*100;2))", "=IFERROR(ROUND(AVERAGE(Data_251_500!J202:J251);2);0)", "=IFERROR(ROUND(MIN(Data_251_500!J202:J251);2);0)", "=IFERROR(ROUND(MAX(Data_251_500!J202:J251);2);0)"],
    ]

    reqs = [{"op": "write", "range": "Dashboard!A1", "data": dash_rows}]
    for t in tabs:
        reqs.append({"op": "write", "range": f"{t}!A1", "data": [HEADERS]})

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(reqs, tf, ensure_ascii=False)
        tmp_path = tf.name
    try:
        run_gsheets(["mutate", "batch", SPREADSHEET_ID, "-f", tmp_path])
    finally:
        os.remove(tmp_path)

    # Format Data_251_500 cleanly (16 cols: A..P)
    d251_id = sheets["Data_251_500"]
    dash_id = sheets["Dashboard"]
    run_gsheets(["mutate", "format", SPREADSHEET_ID, "--sheet-id", str(d251_id), "--start-row", "0", "--end-row", "1", "--start-col", "0", "--end-col", "16", "--bold", "--align", "CENTER", "--bg-color", "#1A73E8", "--fg-color", "#FFFFFF"])
    run_gsheets(["mutate", "format", SPREADSHEET_ID, "--sheet-id", str(d251_id), "--start-row", "1", "--end-row", "251", "--start-col", "2", "--end-col", "8", "--align", "CENTER"])
    run_gsheets(["mutate", "format", SPREADSHEET_ID, "--sheet-id", str(d251_id), "--start-row", "1", "--end-row", "251", "--start-col", "12", "--end-col", "15", "--align", "CENTER"])
    run_gsheets(["mutate", "autosize", SPREADSHEET_ID, "--sheet-id", str(d251_id), "--start-col", "0", "--end-col", "16"])
    run_gsheets(["mutate", "autosize", SPREADSHEET_ID, "--sheet-id", str(dash_id), "--start-col", "0", "--end-col", "11"])
    # Highlight >=80% green and <70% light red on Util (%) column (col index 9 = J)
    run_gsheets(["mutate", "conditional-format", SPREADSHEET_ID, "--sheet-id", str(d251_id), "--start-row", "1", "--end-row", "251", "--start-col", "9", "--end-col", "10", "--condition", "NUMBER_GREATER_THAN_EQ", "--value", "80", "--color", "#D9EAD3"])
    run_gsheets(["mutate", "conditional-format", SPREADSHEET_ID, "--sheet-id", str(d251_id), "--start-row", "1", "--end-row", "251", "--start-col", "9", "--end-col", "10", "--condition", "NUMBER_LESS", "--value", "70", "--color", "#F4CCCC"])
    print("Updated headers, Dashboard, and visual formatting!")


def upload_csv_list(csv_paths, version_label="v6.1", note=""):
    all_rows = {}
    for cp in csv_paths:
        with open(cp, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_rows[int(r["id"])] = r
    if not all_rows:
        return

    ids = sorted(all_rows.keys())
    reqs = []
    cur_start = None
    cur_data = []

    def flush():
        if cur_start is None:
            return
        start_row = (cur_start - 251) + 2
        reqs.append({
            "op": "write",
            "range": f"Data_251_500!A{start_row}",
            "data": cur_data.copy(),
        })

    for idx in ids:
        if idx < 251 or idx > 500:
            continue
        r = all_rows[idx]
        if cur_start is not None and idx != cur_start + len(cur_data):
            flush()
            cur_start = None
            cur_data = []
        if cur_start is None:
            cur_start = idx

        ntypes, npcs = get_piece_meta(idx)
        b_start = 251 + ((idx - 251) // 50) * 50
        b_end = b_start + 49
        n_val = int(r["n"])
        n_up = int(r["n_upper"])
        util_val = float(r["util"])
        sec_val = round(float(r["solver_ms"]) / 1000.0, 2)
        valid_icon = "✅" if r["valid"] == "True" else "❌"
        auto_note = note if note else ("Ca khó (<70%)" if util_val < 70.0 else ("Tốt (>=80%)" if util_val >= 80.0 else ""))

        cur_data.append([
            idx,
            r["file"],
            f"{b_start}-{b_end}",
            ntypes,
            npcs,
            f"{n_val} / {n_up}",
            n_val,
            n_up,
            round(float(r["wa"]), 2),
            round(util_val, 2),
            round(float(r["min_gap"]), 4),
            sec_val,
            valid_icon,
            r["grid"],
            r.get("version", version_label),
            auto_note,
        ])
    flush()

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(reqs, tf, ensure_ascii=False)
        tmp_path = tf.name
    try:
        run_gsheets(["mutate", "batch", SPREADSHEET_ID, "-f", tmp_path])
    finally:
        os.remove(tmp_path)
    print(f"Uploaded {len(ids)} detailed rows ({version_label}) to Data_251_500!")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "upgrade":
        update_headers_and_dashboard()
        csvs = sorted(glob.glob(r"g:\My Drive\ITHackathon_2026_Test\results_*_*.csv"))
        upload_csv_list(csvs, "v6.1")
    elif cmd == "upload":
        csv_p = sys.argv[2]
        ver = sys.argv[3] if len(sys.argv) > 3 else "v7"
        nt = sys.argv[4] if len(sys.argv) > 4 else ""
        upload_csv_list([csv_p], ver, nt)
