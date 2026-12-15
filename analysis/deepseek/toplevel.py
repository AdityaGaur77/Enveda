"""Top-level (unindented) statements of the stage-machinery and neural cells."""
from pathlib import Path

for f in ('analysis/deepseek/work/p514vt2/c09.py', 'analysis/deepseek/work/p514vt2/c11.py'):
    src = Path(f).read_text(encoding='utf-8')
    print('=' * 25, f, f'({len(src)} chars)')
    for i, ln in enumerate(src.splitlines(), 1):
        if not ln or ln[0] in ' \t#)]}':
            continue
        if ln.startswith(('def ', 'class ', 'import ', 'from ', '@')):
            continue
        print(f'{i:4}: {ln[:150]}')
