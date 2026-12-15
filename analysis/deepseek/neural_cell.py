"""Which CPU-notebook cells contain the neural-scoring call chain."""
import json
from pathlib import Path

nb = json.loads(Path('kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb').read_text(encoding='utf-8'))
cells = [''.join(c.get('source', [])) for c in nb['cells']]
for i, s in enumerate(cells):
    hits = [n for n in ('score_final_lists', 'NEURAL_OK', 'neural_scores.py', 'IS_RERUN', 'RUN_PIPELINE',
                        'shutil.copyfile', 'refusing silent 0.465') if n in s]
    if hits:
        print(f'[{i:2d}] {len(s):6d}  {hits}')
        for ln in s.splitlines():
            t = ln.strip()
            if any(n in t for n in ('NEURAL_OK', 'IS_RERUN =', 'RUN_PIPELINE', 'refusing silent',
                                    'neural_candidate_features', 'neural_scores.py')):
                print(f'        {t[:160]}')
