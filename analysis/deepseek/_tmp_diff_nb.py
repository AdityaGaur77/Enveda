import json
import difflib
import sys

out_path = sys.argv[1] if len(sys.argv) > 1 else 'analysis/deepseek/_tmp_diff_nb.out'
outf = open(out_path, 'w', encoding='utf-8')

def emit(*args):
    print(*args, file=outf)

with open('kaggle/p524/casmi26-p524.ipynb', encoding='utf-8') as f:
    p524 = json.load(f)
with open('kaggle/p531s/casmi26-p531s.ipynb', encoding='utf-8') as f:
    p531 = json.load(f)


def cells(nb):
    out = []
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', []))
        out.append((i, c.get('cell_type'), src))
    return out

a = cells(p524)
b = cells(p531)
emit('p524 cells', len(a), 'p531 cells', len(b))

sa = [x[2] for x in a]
sb = [x[2] for x in b]
sm = difflib.SequenceMatcher(a=sa, b=sb, autojunk=False)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == 'equal':
        continue
    emit('\n===', tag, 'p524', i1, i2, 'p531', j1, j2)
    emit('--- p524 excerpt')
    emit('\n'.join(sa[i1:i2])[:3000])
    emit('--- p531 excerpt')
    emit('\n'.join(sb[j1:j2])[:3000])
outf.close()
