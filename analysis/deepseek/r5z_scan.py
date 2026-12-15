import os, re
root = os.path.join('ref_notebooks', '1208')
pat = re.compile(r'(0\.5[0-3][0-9])')
for d in sorted(os.listdir(root)):
    dd = os.path.join(root, d)
    if not os.path.isdir(dd):
        continue
    for fn in os.listdir(dd):
        if not fn.endswith('_md.txt'):
            continue
        p = os.path.join(dd, fn)
        try:
            txt = open(p, encoding='utf-8', errors='ignore').read()
        except Exception:
            continue
        lines = txt.splitlines()
        hits = []
        for i, ln in enumerate(lines):
            low = ln.lower()
            if ('pending' in low or 'board' in low or 'public lb' in low or 'scored' in low
                    or re.search(r'\|\s*\*?\*?0\.5[0-3]', ln)
                    or re.search(r'0\.5[0-3]\s*\(', ln)):
                if len(ln) > 500:
                    ln = ln[:500]
                hits.append(f'{i+1}: {ln}')
        if hits:
            print('#####', fn)
            for h in hits[:80]:
                print(h)
            print()
