"""Compare decoded p514 vt2 payload against VT2_SRC in patch_vt2.py (byte exact, then normalised)."""
import importlib.util
import os

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')

spec = importlib.util.spec_from_file_location('pv2', os.path.join(ROOT, 'analysis', 'deepseek', 'patch_vt2.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
ref = m.VT2_SRC
got = open(os.path.join(OUT, 'p514_vt2_decoded.py'), 'rb').read().decode('utf-8')

print('ref chars', len(ref), 'lines', ref.count('\n'))
print('got chars', len(got), 'lines', got.count('\n'))
print('exact equal:', ref == got)
print('ref head', repr(ref[:60]))
print('got head', repr(got[:60]))
print('ref tail', repr(ref[-60:]))
print('got tail', repr(got[-60:]))
if ref != got:
    import difflib
    a = ref.splitlines()
    b = got.splitlines()
    d = list(difflib.unified_diff(a, b, 'patch_vt2.VT2_SRC', 'p514_decoded', lineterm=''))
    print('diff lines', len(d))
    print('\n'.join(d[:80]))
