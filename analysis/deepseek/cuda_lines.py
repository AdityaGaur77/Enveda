"""Every 'cuda' occurrence with line numbers in the stage-machinery cell and the neural module."""
from pathlib import Path
import re

for f in ('analysis/deepseek/work/p514vt2/c09.py', 'analysis/deepseek/work/p514vt2/c08.py'):
    print('=' * 20, f)
    for i, ln in enumerate(Path(f).read_text(encoding='utf-8').splitlines(), 1):
        if 'cuda' in ln.lower():
            print(f'{i:4}: {ln.strip()[:170]}')
