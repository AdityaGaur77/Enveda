"""T16_PICK cell audit: dump cell 0/37/41/43 heads and diff cell 41 vs wcap for every 0.543 kernel.

Read-only on kaggle/. Writes work/t16_pick_cells.txt only.
"""
import json, os, difflib, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K = os.path.join(ROOT, 'kaggle')
OUT = os.path.join(ROOT, 'work', 't16_pick_cells.txt')

KERNELS = ['wcap', 'wca', 'tnc', 'wcu', 'wc50n', 'wc50', 'wcn', 'wc50w', 'wsk', 'wr3',
           'wcg', 'wcg15', 'tnw', 'r2w', 'wcn50', 'px', 'hlib', 'hnf', 'wr3i', 'wski']


def load(k):
    p = os.path.join(K, 'p531' + k, 'casmi26-p531%s.ipynb' % k)
    nb = json.load(open(p, encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells']], nb['cells']


def main():
    lines = []
    w = lines.append
    cells = {}
    for k in KERNELS:
        src, raw = load(k)
        cells[k] = src
        w('== %s: %d cells ==' % (k, len(src)))
        for i, s in enumerate(src):
            first = s.split('\n')[0][:100]
            w('  c%-2d %5d %s' % (i, len(s), first))
    # locate cell 41 by marker
    w('\n### cell-41 identification (C2 cap / sel slices)')
    for k in KERNELS:
        hits = [i for i, s in enumerate(cells[k]) if 'C2_CAP' in s or ('_sel' in s and 'cap' in s)]
        w('%-7s cells with C2_CAP/sel: %s' % (k, hits))
    base = cells['wcap']
    # choose the cell index holding the 'sel' arm-b slices: search for "[:30]" occurrences
    idxs = [i for i, s in enumerate(base) if s.count('[:30]') >= 2]
    w('wcap cells containing "[:30]" >=2x: %s' % idxs)
    ci = idxs[0] if idxs else 41
    w('using cell index %d as the selection cell\n' % ci)
    w('### diff of cell %d vs wcap' % ci)
    for k in KERNELS:
        a, b = base[ci].split('\n'), cells[k][ci].split('\n')
        d = [l for l in difflib.unified_diff(a, b, 'wcap', k, lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
        w('--- %s: %d changed lines' % (k, len(d)))
        for l in d:
            w('    ' + l)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
