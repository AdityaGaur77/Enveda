"""Diff old (pre-fix) vs new (post-fix) decoded payloads: only the nfp block should change."""
import difflib
from pathlib import Path
OUT = Path(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\vt2_review')
old = (OUT / 'p514_vt2_decoded.py').read_text(encoding='utf-8').splitlines()
new = (OUT / 'p514_gpu_vt2_decoded.py').read_text(encoding='utf-8').splitlines()
d = list(difflib.unified_diff(old, new, 'old (pre-fix)', 'new (post-fix)', lineterm='', n=3))
print('\n'.join(d))
print('changed lines:', sum(1 for x in d if x.startswith(('+', '-')) and not x.startswith(('+++', '---'))))
