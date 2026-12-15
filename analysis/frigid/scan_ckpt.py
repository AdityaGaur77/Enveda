"""Static pickle scan of torch checkpoints (no unpickling). Lists every GLOBAL / STACK_GLOBAL the pickle would import.
python -I analysis/frigid/scan_ckpt.py <ckpt> [...]"""
import pickletools, sys, zipfile
from collections import Counter

OK_PREFIX = ('torch', 'collections.OrderedDict', 'numpy.core.multiarray._reconstruct', 'numpy.dtype', 'numpy.ndarray',
             'numpy._core.multiarray._reconstruct', 'builtins.set', 'builtins.slice', '_codecs.encode')


def globals_of(data):
    out, strs = Counter(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'BINUNICODE8'):
            strs.append(arg)
        if op.name == 'GLOBAL':
            out[arg.replace(' ', '.')] += 1
        elif op.name == 'STACK_GLOBAL':
            out[f'{strs[-2]}.{strs[-1]}'] += 1   # module, name pushed just before
    return out


for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as z:
        pk = [n for n in z.namelist() if n.endswith('.pkl')]
        for n in pk:
            g = globals_of(z.read(n))
            bad = {k: v for k, v in g.items() if not k.startswith(OK_PREFIX)}
            print(path, n, 'globals:', len(g), 'NON-TENSOR:', bad or 'none')
            for k, v in sorted(g.items()):
                print('   ', v, k)
