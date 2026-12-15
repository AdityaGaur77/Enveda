import json
from pathlib import Path
W = Path('analysis/deepseek/work')
for nm in ('t12w_cp.json', 't12w_arms.json', 't12w_reliability.json', 't12w_six.json'):
    p = W / nm
    d = json.loads(p.read_text())
    print('==', nm)
    if isinstance(d, dict) and 'san' in d and isinstance(d['san'], list):
        for mode in ('san', 'nnpop'):
            print(' --', mode)
            for x in d[mode]:
                print(f"   {x['name']:<24} lam {x['lam']} all {x['units']:+.3f} fit {x['fit']:+.3f} "
                      f"test {x['test']:+.3f} fix/hurt {x['fix']}/{x['hurt']} jit95 {x['jit95']:+.3f} p {x['p']:.3f}")
    else:
        print(json.dumps(d, indent=1)[:4000])
