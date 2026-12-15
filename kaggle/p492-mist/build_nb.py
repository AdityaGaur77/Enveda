"""kaggle/p492 + the fine-tuned MIST re-rank cell after the last cell that writes submission.csv (extlib overlay)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(f'{D}/../p492/casmi26-p492.ipynb', encoding='utf8'))
c = nb['cells']
i = next(j for j, x in enumerate(c) if '_apex_extlib_overlay()' in ''.join(x['source']))
assert not any('_apex_extlib_overlay()' in ''.join(x['source']) or 'submission.csv' in ''.join(x['source']) and 'to_csv' in ''.join(x['source'])
               for x in c[i + 1:]), 'a later cell writes submission.csv'
src = open(f'{D}/cell_mist_rerank.py', encoding='utf8').read(); compile(src, 'mist', 'exec')
c.insert(i + 1, dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.splitlines(True)))
json.dump(nb, open(f'{D}/casmi26-p492-mist.ipynb', 'w', encoding='utf8'), indent=1, ensure_ascii=False)
m = json.load(open(f'{D}/../p492/kernel-metadata.json', encoding='utf8'))
m.update(id='ditygr/casmi26-p492-mist', title='casmi26 p492 mist', code_file='casmi26-p492-mist.ipynb')
m.pop('id_no', None); m['dataset_sources'] = m['dataset_sources'] + ['ditygr/casmi26-frigid-assets']
json.dump(m, open(f'{D}/kernel-metadata.json', 'w', encoding='utf8'), indent=2)
print('ok mist cell at', i + 1, 'of', len(c))
