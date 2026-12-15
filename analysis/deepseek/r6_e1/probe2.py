import os

def walk(p, depth=2, max_entries=40):
    out = []
    def rec(d, level):
        if level > depth:
            return
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            return
        for i, e in enumerate(entries):
            fp = os.path.join(d, e)
            tag = 'D' if os.path.isdir(fp) else f'{os.path.getsize(fp)//1024}KB'
            out.append('  ' * level + f'{e} [{tag}]')
            if os.path.isdir(fp) and i < max_entries:
                rec(fp, level + 1)
    rec(p, 0)
    return out

root = r'C:\Users\adity\Downloads\Enveda'
for sub in (r'ext\sanpier__casmi-spectrum-model-v1',
            r'ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark',
            r'work\r1bench'):
    p = os.path.join(root, sub)
    print(f'===== {sub} =====')
    for line in walk(p, depth=2):
        print(line)
    print()
