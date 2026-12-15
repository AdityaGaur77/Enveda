import json, os, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
d = r'C:\Users\adity\Downloads\Enveda\kaggle\vt509-nist-shuf'
nb = json.load(open(os.path.join(d, 'casmi26-vt509-nist-shuf.ipynb'), encoding='utf8'))
m = json.load(open(os.path.join(d, 'kernel-metadata.json'), encoding='utf8'))
last = ''.join(nb['cells'][-1]['source'])
print('id', m['id'], '| gpu', m.get('enable_gpu'), '| ds', len(m['dataset_sources']))
print('nb bytes', os.path.getsize(os.path.join(d, 'casmi26-vt509-nist-shuf.ipynb')), 'cells', len(nb['cells']))
print('md with text', sum(1 for c in nb['cells'] if c['cell_type'] == 'markdown' and ''.join(c['source']).strip()))
print('last cell bytes', len(last))
print('has sf_run', 'def sf_run' in last, '| has _SF_DEDUPE', '_SF_DEDUPE = True' in last)
print('head:', last[:80].replace('\n', ' '))
print('tail:', last[-160:].replace('\n', ' | '))
