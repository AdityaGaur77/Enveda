"""Stock GLACIER on the hard-bench top-20 lists (CPU), chunked with resume. Scoring = glacier_bench2 --mode each
(stock ckpt, 'QTOF' slot, [M+H]+, merged-CE prediction matched to the merged-CE spectrum; entropy similarity).

work/fiora_venv/Scripts/python.exe analysis/hbglacier/score_gl.py [--limit N] [--threads 14] [--chunk 50]
   [--part i/n]  (split the molecules over n processes)
   -> work/hbglacier/scores_gl_stock[_<limit>][_p<i>].json  {mid: {smiles: score}}
"""
import argparse
import importlib.util
import json
import os
import time

ROOT = r'C:/Users/adity/Downloads/Enveda'
spec = importlib.util.spec_from_file_location('glacier_bench2', f'{ROOT}/analysis/isobench/glacier_bench2.py')
G2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(G2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=14)
    ap.add_argument('--chunk', type=int, default=50)
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    G2.torch.set_num_threads(a.threads)
    bench = json.load(open(f'{ROOT}/work/hbglacier/bench_gl.json'))
    if a.limit:
        bench = bench[:a.limit]
    pi, pn = map(int, a.part.split('/'))
    bench = bench[pi::pn]
    out_p = f'{ROOT}/work/hbglacier/scores_gl_stock' + (f'_{a.limit}' if a.limit else '') + (f'_p{pi}' if pn > 1 else '') + '.json'
    out = json.load(open(out_p)) if os.path.exists(out_p) else {}
    todo = [m for m in bench if m['mid'] not in out]
    G2.PG.log('molecules', len(bench), 'done', len(out), 'todo', len(todo), 'threads', a.threads, '->', out_p)
    ck, instr = G2.PG.CKPTS['stock']
    model = G2.PG.load(ck)
    t0, n0 = time.time(), 0
    for k in range(0, len(todo), a.chunk):
        part = todo[k:k + a.chunk]
        res = G2.score(model, instr, part, G2.plan_each)
        for m in part:
            out[m['mid']] = res.get(m['mid'], {})
        n0 += len(part)
        tmp = out_p + '.tmp'
        json.dump(out, open(tmp, 'w')); os.replace(tmp, out_p)
        el = time.time() - t0
        G2.PG.log(f'chunk done: {n0}/{len(todo)} molecules, {el:.0f}s, {el / n0:.2f} s/mol, '
                  f'ETA {(len(todo) - n0) * el / n0 / 3600:.2f} h')
    G2.PG.log('finished', len(out))


if __name__ == '__main__':
    main()
