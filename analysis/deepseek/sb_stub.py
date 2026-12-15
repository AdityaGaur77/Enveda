"""Throwaway: generate a stub neural.json so the harness can be dry-run before the real scores land."""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
from p514_bench2 import build  # noqa: E402

out = {}
for m in build(31):
    out[m['mid']] = {s: [0.0, 0.0, float(m['sc']['pop'].get(s) or 0.0)] for s in m['smis']}
p = ROOT / 'analysis/deepseek/work/strongbase/neural_stub.json'
p.write_text(json.dumps(out), encoding='utf-8')
print('wrote', p, len(out))
