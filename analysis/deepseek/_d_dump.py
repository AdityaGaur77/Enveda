import json, pathlib, sys
nb = json.loads(pathlib.Path('kaggle/p524/casmi26-p524.ipynb').read_text(encoding='utf-8', errors='replace'))
out = []
for i in [0,1,33,36,37,38,39,40,41,42,43,44]:
    c = nb['cells'][i]
    src = ''.join(c.get('source', []))
    out.append(f'\n===== CELL {i} ({c.get("cell_type")}) =====\n' + src)
pathlib.Path('analysis/deepseek/_d_p524cells.txt').write_text('\n'.join(out), encoding='utf-8')
print('wrote', sum(len(x) for x in out))
# config cell 2 key lines
src2 = ''.join(nb['cells'][2].get('source', []))
for line in src2.splitlines():
    if any(k in line for k in ['_LAM','TAU','_W','STRAT','ANALOG','ICE','GL_','AN2','LIB']):
        print(line[:200])
