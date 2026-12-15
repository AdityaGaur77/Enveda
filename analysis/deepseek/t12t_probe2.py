import json
from pathlib import Path
W = Path('analysis/deepseek/work')
for f in ['brsig_ice_in_r5.json', 'brsig_gl_in_r5.json', 'brsig_ice_in_all.json', 'brsig_price_final.json', 'r14n_tail.json', 'n3_screen_reorder.json']:
    p = W / f
    if not p.exists():
        print(f, 'MISSING')
        continue
    d = json.load(open(p))
    print('=' * 20, f, type(d).__name__)
    if isinstance(d, dict):
        print(list(d.keys())[:20])
        s = json.dumps(d)[:1200]
        print(s)
    else:
        print(json.dumps(d)[:1200])
