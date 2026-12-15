"""Check the two side-counts quoted in lam_leak.md: strict-clean size, and clean/train structure counts."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))

clean = [m for m in mols if not m['truth_in_msg']]
strict = [m for m in clean if m['n_rivals_msg'] == 0]
notrain = [m for m in mols if not m['truth_in_msg_train']]
train = [m for m in mols if m['truth_in_msg_train']]

print('all', len(mols))
print('clean truth-out', len(clean))
print('strict clean (truth+rivals out)', len(strict))
print('not_train', len(notrain), 'train', len(train))
print('clean with >=1 rival in MSG:', len(clean) - len(strict))
print('truth_in_window=False overall:', sum(1 for m in mols if not m['truth_in_window']))
print('truth_in_window=False clean  :', sum(1 for m in clean if not m['truth_in_window']))
print('rankable clean:', sum(1 for m in clean if m['truth_in_window']))
print('clean base rank1 (pop):', sum(1 for m in clean if m['truth'] == 0))
print('enveda share of train :', sum(1 for m in train if str(m['mid']).startswith('enveda')) / len(train))
print('enveda share of clean :', sum(1 for m in clean if str(m['mid']).startswith('enveda')) / len(clean))
print('rivals in MSG (clean subset):', sum(m['n_rivals_msg'] for m in clean), 'of', sum(m['n_rivals'] for m in clean))
