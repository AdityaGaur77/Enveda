import json, re

nb = json.load(open('kaggle/p531r2b/casmi26-p531r2b.ipynb', encoding='utf-8'))
cells = nb['cells']
texts = [(i, ''.join(c['source'])) for i, c in enumerate(cells)]

pats = ['notrestpos', 'restpos', 'C2_LIB_GUARD', '0.90', '0.825', '_weak_group', 'weak', 'STRAT', 'snapshot', 'CAP =', 'not_rest']
for pat in pats:
    n = 0
    print('#'*30, pat)
    for i, src in texts:
        for m in re.finditer(re.escape(pat), src):
            n += 1
            if n > 40:
                continue
            s = max(0, m.start()-250); e = min(len(src), m.end()+250)
            ln = src[:m.start()].count('\n') + 1
            print(f"=== cell {i} line {ln}")
            print(src[s:e].replace('\n', '\n| '))
            print()
    print('total hits', n)
