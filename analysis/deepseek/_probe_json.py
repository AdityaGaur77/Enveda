import json, sys
sys.stdout.reconfigure(encoding='utf-8')
NB = r'kaggle/a511-nist-ext2/casmi26-a511-nist-ext2.ipynb'
raw = open(NB, encoding='utf-8').read()
print('file head:', repr(raw[:120]))
print('has CR anywhere:', '\r' in raw)
nb = json.loads(raw)
c27 = nb['cells'][27]
src = c27['source']
print('cell 27 source type:', type(src).__name__, 'n_lines:', len(src))
print('first 3 source elems:', [repr(s) for s in src[:3]])
print('last source elem ends with newline:', repr(src[-1][-20:]))
print('nb keys:', list(nb.keys()), '| cell27 keys:', list(c27.keys()))
print('nbformat:', nb.get('nbformat'), nb.get('nbformat_minor'))
