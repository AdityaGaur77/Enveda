"""Peek at bench_npc.json + scores to fix r14n_npc_price.py."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2]
bench = json.load(open(R / 'work/r1bench/bench_npc.json'))
print('bench entries', len(bench))
print('first entry keys', list(bench[0].keys()))
print('sample:', {k: str(v)[:80] for k, v in bench[0].items()})
lens = [len(b.get('key') or '') for b in bench]
print('key len distribution', {l: lens.count(l) for l in set(lens)})
print('missing key', sum(1 for b in bench if not b.get('key')),
      'missing truth_smiles', sum(1 for b in bench if not b.get('truth_smiles')))
mids = [b.get('mid') for b in bench]
print('dup mids', len(mids) - len(set(mids)))
scores = json.load(open(R / 'analysis/deepseek/r5bench/scores_jnliang4_bench_npc.json'))
print('scores entries', len(scores))
cl = [len(v) for v in scores.values()]
print('cand len dist', {l: cl.count(l) for l in sorted(set(cl))})
print('score keys sample', list(scores.items())[:1])
have = [b for b in bench if scores.get(str(b.get('mid')))]
print('bench entries with scores', len(have))
