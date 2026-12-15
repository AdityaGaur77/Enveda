import json, os

root = os.path.join('ref_notebooks', '1208')
outp = os.path.join('analysis', 'deepseek', 'work', 'r5_1208_code.txt')
with open(outp, 'w', encoding='utf-8') as f:
    for d in sorted(os.listdir(root)):
        dd = os.path.join(root, d)
        if not os.path.isdir(dd):
            continue
        nbs = [x for x in os.listdir(dd) if x.endswith('.ipynb')]
        for nb in nbs:
            p = os.path.join(dd, nb)
            try:
                j = json.load(open(p, encoding='utf-8'))
            except Exception as e:
                f.write(f"### {p} LOAD ERROR {e}\n")
                continue
            f.write(f"##### {p}\n")
            cells = [c for c in j['cells'] if c['cell_type'] == 'code']
            for i, c in enumerate(cells):
                src = ''.join(c['source'])
                if len(src) > 60000:
                    src = src[:60000] + '\n...[TRUNC]\n'
                f.write(f"=== CELL {i} ===\n{src}\n")
print('wrote', outp, os.path.getsize(outp))
