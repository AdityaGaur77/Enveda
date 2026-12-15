import json, re, sys

NB = 'kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb'
nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']
lines = []
lines.append(f'{NB}: {len(cells)} cells')
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    first = next((s for s in src.split('\n') if s.strip()), '')[:110]
    lines.append(f'[{i:3d}] {c["cell_type"]:8s} {len(src):7d} chars  {first}')

PAT = re.compile(r'BUDGET_S|NB_T0|_fw_budget|_fw_left|budget|cuda|device|run_ice|run_gl|rerank_multi|ICEBERG|GLACIER|time\.time|perf_counter', re.I)
lines.append('\n==== HITS ====')
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    hits = [(n, s.strip()[:150]) for n, s in enumerate(src.split('\n'), 1) if PAT.search(s)]
    if hits:
        lines.append(f'--- cell {i} ({c["cell_type"]}) ---')
        for n, s in hits[:40]:
            lines.append(f'  {n:4d}: {s}')

out = '\n'.join(lines)
open('analysis/deepseek/work/cpu_nb_scan.txt', 'w', encoding='utf-8').write(out + '\n')
print(out[:2000].encode('ascii', 'replace').decode('ascii'))
