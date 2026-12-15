import json
d = json.load(open('work/out_gnet/c2a_real_audit.json'))
print('audit fires:', [(e['mid'], e.get('rank'), e.get('lib'), e.get('weak')) for e in d['fired']])
r = json.load(open('analysis/deepseek/brg/vis_chain.json')) if False else None
import pandas as pd
for f in ('submission.csv', 'c2_real_dryrun.csv'):
    s = pd.read_csv('analysis/deepseek/p524_kaggle_out/' + f if f == 'submission.csv' else 'work/out_gnet/' + f, dtype=str)
    print(f, len(s))
