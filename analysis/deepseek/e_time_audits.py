import json, glob, os
for f in sorted(glob.glob('work/p524_out/*audit*.json') + glob.glob('work/p524_out/*receipt*.json') + glob.glob('work/p524_out/*info*.json')):
    d = json.load(open(f))
    print('\n===', os.path.basename(f))
    if isinstance(d, dict):
        for k, v in d.items():
            sv = json.dumps(v)
            if not isinstance(v, (dict, list)) or len(sv) < 300:
                print(' ', k, '=', sv[:300])
