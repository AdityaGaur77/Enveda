import json, pathlib
p = pathlib.Path('work/p524_out/eng_lists.json')
d = json.loads(p.read_text(encoding='utf-8', errors='replace'))
print(type(d), list(d.keys())[:10] if isinstance(d, dict) else len(d))
if isinstance(d, dict):
    for k in list(d.keys())[:5]:
        v = d[k]
        print(k, type(v), str(v)[:300])
c = pathlib.Path('work/p524_out/candidate_audit.json').read_text(encoding='utf-8', errors='replace')
print(c[:2000])
