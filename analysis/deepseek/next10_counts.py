"""Rankable counts (truth inside the 25-candidate list) per population."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
for pname, rows in (('CLEAN', [m for m in mols if not m['truth_in_msg']]),
                    ('NOT_TRAIN', [m for m in mols if not m['truth_in_msg_train']]),
                    ('ALL', mols)):
    print(pname, len(rows), 'rankable', sum(1 for m in rows if m['truth'] < len(m['smis'])))
