import json, sys
p = sys.argv[1] if len(sys.argv) > 1 else 'analysis/deepseek/extprec_summary.json'
d = json.load(open(p))
for k, v in d.items():
    print('==', k)
    print({kk: vv for kk, vv in v.items() if kk != 'bands'})
