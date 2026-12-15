import json, os
from pathlib import Path
ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
nb = json.load(open(ROOT / 'kaggle/p514-vt2/casmi26-p514-vt2.ipynb', encoding='utf-8'))
s = nb['cells'][27]['source']; s = s if isinstance(s, str) else ''.join(s)
w = s.index('_vt2f.write(_vt2_src)')
i = s.index('    import vt_core', w)
print('write at', w, '| import vt_core at', i, '| append before import:', w < i)
print('between:', repr(s[w:i][:300]))
print('after import head:', repr(s[i:i+120]))
print('offset of vt_core import in file source:', s.count('    import vt_core'))
