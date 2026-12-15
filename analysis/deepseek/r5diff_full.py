import json, difflib, hashlib, os, sys
sys.stdout.reconfigure(encoding='utf-8')

BASE = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(BASE, 'analysis', 'deepseek', 'r5diff_out')
os.makedirs(OUT, exist_ok=True)

def load(p):
    nb = json.load(open(os.path.join(BASE, p), encoding='utf-8'))
    return [(c['cell_type'], ''.join(c['source'])) for c in nb['cells']]

A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
C = load(r'kaggle\p531m\casmi26-p531m.ipynb')

def sha(s): return hashlib.sha1(s.encode('utf-8')).hexdigest()[:10]

def first(s):
    s = s.strip()
    return s.splitlines()[0][:100] if s else ''

def report(X, Y, xn, yn, tag, maxdiff=None):
    print('#'*70)
    print(f'DIFF {xn} -> {yn}')
    print('#'*70)
    print('X cells:', len(X), 'Y cells:', len(Y))
    xshas = [sha(s) for t, s in X]
    yshas = [sha(s) for t, s in Y]
    print('X identical-present-in-Y cells:', len(set(xshas) & set(yshas)))
    sm = difflib.SequenceMatcher(a=xshas, b=yshas, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != 'equal']
    print('non-equal opcodes:', len(ops))
    cellnum = 0
    for tagop, i1, i2, j1, j2 in ops:
        print(f'\n### OPCODE {tagop} X[{i1}:{i2}] Y[{j1}:{j2}]')
        for i in range(i1, i2):
            t, s = X[i]
            print(f'  -X{i:3d} {t:8s} len={len(s):7d} {sha(s)}  {first(s)}')
        for j in range(j1, j2):
            t, s = Y[j]
            print(f'  +Y{j:3d} {t:8s} len={len(s):7d} {sha(s)}  {first(s)}')
        # pair changed cells by similarity
        pairs = []
        if tagop == 'replace':
            for i in range(i1, i2):
                best = None
                for j in range(j1, j2):
                    if X[i][1] == Y[j][1]:
                        best = (j, 1.0); break
                    r = difflib.SequenceMatcher(None, X[i][1], Y[j][1]).quick_ratio()
                    if best is None or r > best[1]:
                        best = (j, r)
                if best and best[1] > 0.15:
                    pairs.append((i, best[0], best[1]))
        for i, j, ratio in pairs:
            cellnum += 1
            d = list(difflib.unified_diff(X[i][1].splitlines(), Y[j][1].splitlines(),
                                          fromfile=f'{xn}_X{i}', tofile=f'{yn}_Y{j}', lineterm='', n=3))
            fn = os.path.join(OUT, f'{tag}_pair{cellnum:02d}_X{i}_Y{j}.diff')
            with open(fn, 'w', encoding='utf-8') as f:
                f.write('\n'.join(d))
            # also dump old/new full cells
            with open(os.path.join(OUT, f'{tag}_pair{cellnum:02d}_X{i}_Y{j}.old.py'), 'w', encoding='utf-8') as f:
                f.write(X[i][1])
            with open(os.path.join(OUT, f'{tag}_pair{cellnum:02d}_X{i}_Y{j}.new.py'), 'w', encoding='utf-8') as f:
                f.write(Y[j][1])
            print(f'  --- full diff saved {os.path.basename(fn)} (quick_ratio={ratio:.2f}) diff_lines={len(d)} ---')
            shown = d if maxdiff is None else d[:maxdiff]
            for line in shown:
                print('   ' + line)
        # dump pure added cells
        if tagop == 'insert':
            for j in range(j1, j2):
                t, s = Y[j]
                ext = 'md' if t == 'markdown' else 'py'
                fn = os.path.join(OUT, f'{tag}_added_Y{j}.{ext}')
                with open(fn, 'w', encoding='utf-8') as f:
                    f.write(s)
        if tagop == 'replace':
            # dump added-in-replace cells not paired
            paired_j = {j for _, j, _ in pairs}
            for j in range(j1, j2):
                if j in paired_j: continue
                t, s = Y[j]
                ext = 'md' if t == 'markdown' else 'py'
                fn = os.path.join(OUT, f'{tag}_addedreplace_Y{j}.{ext}')
                with open(fn, 'w', encoding='utf-8') as f:
                    f.write(s)
    print()
    return ops

report(A, B, 'p524', 'p531s', 's')
report(A, C, 'p524', 'p531m', 'm')
