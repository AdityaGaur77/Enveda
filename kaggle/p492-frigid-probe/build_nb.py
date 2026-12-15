"""p492-frigid notebook + the probe cell right after the FRIGID merge cell -> casmi26-p492-frigid-probe.ipynb."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(f'{D}/../p492-frigid/casmi26-p492-frigid.ipynb', encoding='utf8'))
i = next(j for j, c in enumerate(nb['cells']) if 'FRIGID + fine-tuned MIST: merge' in ''.join(c['source']))
src = open(f'{D}/cell_frigid_probe.py', encoding='utf8').read()
compile(src, 'probe', 'exec')
nb['cells'].insert(i + 1, dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.splitlines(True)))
json.dump(nb, open(f'{D}/casmi26-p492-frigid-probe.ipynb', 'w', encoding='utf8'), indent=1, ensure_ascii=False)
m = json.load(open(f'{D}/../p492-frigid/kernel-metadata.json', encoding='utf8'))
m.update(id='ditygr/casmi26-p492-frigid-probe', title='casmi26 p492 frigid probe', code_file='casmi26-p492-frigid-probe.ipynb')
m.pop('id_no', None)
json.dump(m, open(f'{D}/kernel-metadata.json', 'w', encoding='utf8'), indent=2)
print('ok probe cell at', i + 1, 'of', len(nb['cells']))
