import pickle, os, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
for nm in ['web1208_v69_scores.pkl', 'web1208_np_scores.pkl', 'web1208_coco_scores.pkl']:
    s = pickle.load(open(os.path.join(W, nm), 'rb'))
    print('=====', nm, type(s), list(s.keys()) if isinstance(s, dict) else '')
    if isinstance(s, dict):
        for k, v in s.items():
            print('  ', k, type(v), (len(v) if hasattr(v, '__len__') else v))
        rows = s.get('rows')
        if rows:
            r = rows[0]
            print('   row keys:', list(r.keys()))
            print('   row:', {k: (v[:6] if isinstance(v, list) else v) for k, v in r.items()})
            if 'scores' in r:
                print('   scores sample:', np.array(r['scores'][:8]))
