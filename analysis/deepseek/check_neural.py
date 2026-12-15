"""Show the embedded neural_scores.py device wiring + the fail-closed raise in cell 11."""
import re
from pathlib import Path

c08 = Path('analysis/deepseek/work/p514vt2/c08.py').read_text(encoding='utf-8')
m = re.search(r"MODULES\['neural_scores.py'\]\s*=\s*(['\"])(.*?)\1", c08, re.S)
text = m.group(2) if m else ''
text = text.encode().decode('unicode_escape', 'ignore')
print('--- embedded neural_scores.py: %d chars' % len(text))
for i, ln in enumerate(text.splitlines(), 1):
    if re.search(r'device|cuda|argv|__main__|score\(', ln):
        print(f'{i:4}: {ln[:200]}')
print('\n--- cell 11 fail-closed block')
c11 = Path('analysis/deepseek/work/p514vt2/c11.py').read_text(encoding='utf-8')
for i, ln in enumerate(c11.splitlines(), 1):
    if re.search(r'NEURAL_OK|score_final_lists|raise|refusing', ln):
        print(f'{i:4}: {ln[:200]}')
