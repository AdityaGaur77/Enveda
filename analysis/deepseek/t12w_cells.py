import json, re
from pathlib import Path
nb = json.loads(next(Path('kaggle/p531r2w').glob('*.ipynb')).read_text(encoding='utf8'))
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    print(i, c['cell_type'], len(s), repr(s[:90].replace('\n', ' ')))
print('---- cell 41 lines with weights / fuse ----')
s = ''.join(nb['cells'][41]['source'])
for n, ln in enumerate(s.split('\n'), 1):
    if re.search(r'_C2_LAMS|FUSE_KEEP1|rerank_multi|_C2_E160|top_n|min_covered|fused', ln):
        print(n, ln)
