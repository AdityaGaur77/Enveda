"""Does the NLC cache cover exactly NOT_TRAIN, and what is the bench->board transfer ratio?"""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
D = ROOT / 'analysis/deepseek/work'
nlc = json.loads((D / 'stack/nlc_scores.json').read_text(encoding='utf-8'))
lam = json.loads((D / 'lamleak/bench.json').read_text(encoding='utf-8'))
clean = {m['mid'] for m in lam if not m['truth_in_msg']}
nottr = {m['mid'] for m in lam if not m['truth_in_msg_train']}
print('nlc', len(nlc), 'clean', len(clean), 'not_train', len(nottr))
print('nlc == not_train:', set(nlc) == nottr, '| nlc in clean:', len(set(nlc) & clean))
print()
print('transfer ratio implied by the 2-25 MRR mass: hidden 0.041 / old bench 0.1348 =',
      round(0.041 / 0.1348, 3))
print('NLC bench clean +0.0137 -> board <= +0.004 implies <=', round(0.004 / 0.0137, 3))
