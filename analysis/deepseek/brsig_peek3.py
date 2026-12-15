import pandas as pd, json
for f in ['r8_full.pkl', 'r8_null300.pkl', 'r5_scores_300_extra.pkl']:
    try:
        s = pd.read_pickle('analysis/deepseek/work/' + f)
        rows = s['rows'] if isinstance(s, dict) else s
        print(f, type(s), 'n rows', len(rows), 'row keys', list(rows[0].keys()) if rows else None)
        if isinstance(s, dict):
            print('  meta:', {k: str(v)[:80] for k, v in s.get('meta', {}).items() if k != 'timings'})
    except Exception as e:
        print(f, 'ERR', repr(e))
for f in ['r5_keys150.txt', 'r5_keys_extra.txt', 'r5_leak_scored.txt']:
    try:
        t = open('analysis/deepseek/work/' + f).read().split()
        print(f, 'n keys', len(t), t[:3])
    except Exception as e:
        print(f, 'ERR', repr(e))
try:
    d = pd.read_csv('analysis/deepseek/work/r8_full_ranks.csv')
    print('r8_full_ranks.csv', d.shape, list(d.columns))
    print(d.head(3).to_dict('records'))
except Exception as e:
    print('r8_full_ranks ERR', repr(e))
