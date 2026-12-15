"""kaggle/p492 notebook + FRIGID cells -> casmi26-p492-frigid.ipynb (edit the cell_*.py files, then rerun).
python -I kaggle/p492-frigid/build_nb.py
Start cell goes after p492's session cell (6: ROOT, NB_T0, IS_RERUN, COMP); merge cell after the extlib overlay (25),
the last cell that writes submission.csv."""
import json, os

D = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(f'{D}/../p492/casmi26-p492.ipynb', encoding='utf8'))
c = nb['cells']
assert 'NB_T0 = time.time()' in ''.join(c[6]['source']) and '_apex_extlib_overlay()' in ''.join(c[25]['source'])
cell = lambda f: dict(cell_type='code', metadata={}, execution_count=None, outputs=[],  # noqa: E731
                      source=open(f'{D}/{f}', encoding='utf8').read().splitlines(True))
nb['cells'] = c[:7] + [cell('cell_frigid_start.py')] + c[7:26] + [cell('cell_frigid_merge.py')] + c[26:]
json.dump(nb, open(f'{D}/casmi26-p492-frigid.ipynb', 'w', encoding='utf8'), indent=1, ensure_ascii=False)
print('ok', len(c), '->', len(nb['cells']))
