import json, sys, difflib, hashlib, os
sys.stdout.reconfigure(encoding='utf-8')
base = r'C:\Users\adity\Downloads\Enveda'
def load(p):
    nb = json.load(open(os.path.join(base,p), encoding='utf-8'))
    out=[]
    for c in nb['cells']:
        s=''.join(c['source'])
        out.append((c['cell_type'], s))
    return out

A = load(r'kaggle\p524\casmi26-p524.ipynb')
B = load(r'kaggle\p531s\casmi26-p531s.ipynb')
C = load(r'kaggle\p531m\casmi26-p531m.ipynb')

def sha(s): return hashlib.sha1(s.encode('utf-8')).hexdigest()[:10]

def report(X, Y, xn, yn):
    print('#'*70)
    print(f'DIFF {xn} -> {yn}')
    print('#'*70)
    sx = {sha(s):i for i,(t,s) in enumerate(X)}
    sy = {sha(s):i for i,(t,s) in enumerate(Y)}
    common = set(sx)&set(sy)
    # print changed pairs: use difflib matching on order
    used_x=set(); used_y=set()
    sm = difflib.SequenceMatcher(a=[sha(s) for t,s in X], b=[sha(s) for t,s in Y], autojunk=False)
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag=='equal':
            continue
        print(f'\n### OPCODE {tag} X[{i1}:{i2}] Y[{j1}:{j2}]')
        for i in range(i1,i2):
            t,s=X[i]; print(f'  -X{i:3d} {t:8s} len={len(s):7d} {sha(s)}  {s.strip().splitlines()[0][:90] if s.strip() else ""}')
        for j in range(j1,j2):
            t,s=Y[j]; print(f'  +Y{j:3d} {t:8s} len={len(s):7d} {sha(s)}  {s.strip().splitlines()[0][:90] if s.strip() else ""}')
        # pair up changed cells by similarity for diff display
        for i in range(i1,i2):
            best=None
            for j in range(j1,j2):
                if X[i][1]==Y[j][1]:
                    best=(j,1.0); break
                r=difflib.SequenceMatcher(None, X[i][1], Y[j][1]).quick_ratio()
                if best is None or r>best[1]: best=(j,r)
            if best and best[1]>0.15:
                j=best[0]
                d=list(difflib.unified_diff(X[i][1].splitlines(), Y[j][1].splitlines(), fromfile=f'X{i}', tofile=f'Y{j}', lineterm='', n=2))
                print(f'  --- diff X{i} vs Y{j} (quick_ratio={best[1]:.2f}) ---')
                for line in d[:400]:
                    print('   '+line)
    print()

report(A,B,'p524','p531s')
report(A,C,'p524','p531m')
report(B,C,'p531s','p531m')
