"""T16_PICK part 2: whole-notebook cell diffs (incl. cell 37 / c43 neon) and the wsk cell-37 decode.

Read-only on kaggle/. Writes work/t16_pick_cells2.txt.
"""
import json, os, difflib, base64, zlib, re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K = os.path.join(ROOT, 'kaggle')
OUT = os.path.join(ROOT, 'work', 't16_pick_cells2.txt')
KERNELS = ['wcap', 'wca', 'tnc', 'wcu', 'wc50n', 'wc50', 'wcn', 'wc50w', 'wsk', 'wr3',
           'wcg', 'wcg15', 'tnw', 'r2w', 'wcn50', 'px', 'hlib', 'hnf', 'wr3i', 'wski']


def load(k):
    p = os.path.join(K, 'p531' + k, 'casmi26-p531%s.ipynb' % k)
    nb = json.load(open(p, encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells']]


def main():
    L = []
    w = L.append
    cells = {k: load(k) for k in KERNELS}
    base = cells['wcap']
    w('### notebook-level: cell count and total size')
    for k in KERNELS:
        w('%-7s cells=%-3d chars=%d' % (k, len(cells[k]), sum(len(s) for s in cells[k])))
    w('\n### whole-notebook cell-level diff vs wcap (cell indices with any change)')
    for k in KERNELS:
        c = cells[k]
        n = min(len(base), len(c))
        ch = [i for i in range(n) if base[i] != c[i]]
        extra = list(range(n, len(c)))
        w('%-7s changed cells=%s  extra cells=%s' % (k, ch, extra))
    # line number of the sel line inside cell 41
    c41 = base[41].split('\n')
    for i, l in enumerate(c41, 1):
        if 'sel = fires[C2_ARM]' in l or 'C2_ARM =' in l or 'C2_CAP' in l:
            w('\nwcap c41 L%-4d %s' % (i, l[:120]))
    # decode cell 37 blob if present
    def decode37(k):
        s = cells[k][37]
        w('\n### cell 37 of %s: first 300 chars\n%s' % (k, s[:300]))
        m = re.search(r"['\"]([A-Za-z0-9+/=\n]{2000,})['\"]", s)
        if not m:
            return None, None
        blob = m.group(1)
        for fn in (lambda b: zlib.decompress(base64.b64decode(b)),
                   lambda b: zlib.decompress(base64.b64decode(b), -15)):
            try:
                src = fn(blob).decode('utf-8', 'replace')
                return src, len(src.split('\n'))
            except Exception:
                continue
        return None, None
    a, na = decode37('wcap')
    b, nb_ = decode37('wsk')
    w('\ndecoded: wcap lines=%s  wsk lines=%s' % (na, nb_))
    if a and b:
        d = [l for l in difflib.unified_diff(a.split('\n'), b.split('\n'), 'wcap-c37', 'wsk-c37', lineterm='', n=2)
             if l[:1] in '+-' and l[:3] not in ('+++', '---')]
        w('\n### decoded cell-37 diff wcap -> wsk (%d changed lines)' % len(d))
        for l in d:
            w('  ' + l)
        # locate the changed line number in wsk
        for i, (x, y) in enumerate(zip(a.split('\n'), b.split('\n')), 1):
            if x != y:
                w('\nfirst differing line: %d\n  wcap: %s\n  wsk : %s' % (i, x[:160], y[:160]))
                break
    # c43 of wcn
    if len(cells['wcn']) > 42:
        w('\n### wcn cell 42 (last) head\n%s' % cells['wcn'][-1][:800])
    open(OUT, 'w', encoding='utf-8').write('\n'.join(L))


if __name__ == '__main__':
    main()
