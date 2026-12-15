import pickle, os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
s = pickle.load(open(os.path.join(W, 'web1208_v69_scores.pkl'), 'rb'))
print(type(s), list(s.keys()) if isinstance(s, dict) else len(s))
r = s['rows'][0] if isinstance(s, dict) else s[0]
print('row keys', list(r.keys()))
for k, v in r.items():
    print('  ', k, '=', (len(v), v[:3]) if hasattr(v, '__len__') and not isinstance(v, str) else v)
print('meta', s.get('meta'))
print('nrows', len(s['rows']))
