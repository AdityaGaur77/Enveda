import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
d = json.loads(Path('analysis/deepseek/work/blend_bench.json').read_text(encoding='utf-8'))
keys = ('n', 'armA_top1', 'armB_top1', 'armA_mrr', 'armB_mrr', 'oracle_union_top1',
        'oracle_gain_vs_best', 'oracle_gain_vs_A', 'rrf60_top1', 'rrf60_mrr',
        'A_wrong_B_right', 'A_right_B_wrong', 'both_right', 'both_wrong')
for k, v in d.items():
    print('==', k)
    for x in keys:
        if x in v:
            print(f'   {x:20s} {v[x]}')
    print('   zblend', json.dumps(v.get('zblend')))
    print('   fb_zblend', json.dumps(v.get('fb_zblend')))
    print('   fb_rrf60', json.dumps(v.get('fb_rrf60')))
