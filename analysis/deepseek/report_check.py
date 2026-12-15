"""Sanity check of the delivered report."""
from pathlib import Path

p = Path('analysis/deepseek/cpu_risk.md')
t = p.read_text(encoding='utf-8')
lines = t.splitlines()
print(f'{len(lines)} lines, {len(t)} chars')
print('line 3:', lines[2])
print('sections:')
for ln in lines:
    if ln.startswith('## '):
        print('  ', ln)
print('verdict token count:', t.count('LIKELY FAIL'), '| LIKELY LOWER:', t.count('LIKELY LOWER'))
print('stray placeholder:', 'TODO' in t or 'XXX' in t)
