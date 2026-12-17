"""Run teammate v29 solver on a folder, verify with our checker, compare with a reference summary."""
import sys, os, json, time, subprocess, csv, re, glob
sys.path.insert(0, r'D:/UIT/IU/nesting-py-v7.1')
from src.problem import ProblemSpec
from src.checker import check
inp, out, tlim = sys.argv[1], sys.argv[2], float(sys.argv[3])
ref = sys.argv[4] if len(sys.argv) > 4 else None
exe = os.environ.get('V29_EXE', r'D:/UIT/IU/nesting-py-v7.1/exe_ab/v29.exe'); extra = os.environ.get('V29_EXTRA', '').split()
os.makedirs(out, exist_ok=True)
refd = {}
if ref:
    for r in csv.DictReader(open(ref, encoding='utf-8-sig')):
        refd[r['file'].replace('.json','')] = int(r['n'])
rows = []
pat = re.compile(r"\[(\d+\.\d+)s\] New best: N=(\d+)")
for f in sorted(glob.glob(os.path.join(inp, 'set_*.json'))):
    name = os.path.basename(f)[:-5]
    o = os.path.join(out, name + '.out.json')
    t0 = time.time()
    p = subprocess.run([exe, f, o, f'--time={tlim}', '--angles=16', '--step=3.0', '--threads=14'] + extra, capture_output=True, text=True)
    dt = time.time() - t0
    open(os.path.join(out, name + '.log'), 'w', encoding='utf-8').write(p.stderr)
    spec = ProblemSpec(json.load(open(f, encoding='utf-8')))
    sol = json.load(open(o, encoding='utf-8'))
    a = check(spec, sol, mode='safe'); b = check(spec, sol, mode='official')
    n = a['n'] if a['valid'] else 0
    tb = 0.0
    for line in p.stderr.splitlines():
        m = pat.search(line)
        if m and int(m.group(2)) == a['n']: tb = float(m.group(1)); break
    r = dict(file=name, n=n, n_upper=spec.n_upper, util=round(100*a['utilization'],2), t=round(dt,2), t_best=tb,
             safe=a['valid'], official=b['valid'], ref=refd.get(name))
    rows.append(r); print(r, flush=True)
with open(os.path.join(out, 'summary.csv'), 'w', newline='', encoding='utf-8') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
N = sum(r['n'] for r in rows); R = sum(r['ref'] or 0 for r in rows)
print('TOTAL n', N, 'ref', R, 'util %.2f' % (sum(r['util'] for r in rows)/len(rows)), 'tavg %.1f tmax %.1f' % (sum(r['t'] for r in rows)/len(rows), max(r['t'] for r in rows)),
      'valid', sum(r['safe'] and r['official'] for r in rows), 'win', sum(r['ref'] is not None and r['n']>r['ref'] for r in rows), 'lose', sum(r['ref'] is not None and r['n']<r['ref'] for r in rows))
