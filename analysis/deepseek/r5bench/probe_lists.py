import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

t0 = time.time()
bench = B.load_bench()
print('bench loaded', time.time() - t0, flush=True)
t0 = time.time()
sc, gl, ftA = B.load_signals()
print('signals loaded', time.time() - t0, flush=True)
t0 = time.time()
formula, key = B.chem()
print('chem ready (cache size check)', time.time() - t0, flush=True)
import json
d = json.load(open(B._KEY_CACHE, encoding='utf-8'))
print('keys in cache file:', len(d['k']), flush=True)
t0 = time.time()
one = [bench[0]]
lists = B.baseline_lists(one, sc, gl)
print('one molecule baseline', time.time() - t0, flush=True)
L = lists[one[0]['mid']]
print('top25[:3]:', L['top25'][:3])
print('leader:', L['leader'], '| truth:', L['truth'])
t0 = time.time()
lists = B.baseline_lists(bench, sc, gl)
print('ALL baseline', time.time() - t0, flush=True)
