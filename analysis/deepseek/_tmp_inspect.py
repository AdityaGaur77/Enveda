import os, json, glob
base = r'C:\Users\adity\Downloads\Enveda'
# folds
fold_dir = os.path.join(base, r'ext\dmitriigluzdov__casmi26-identity-disjoint-validation-folds')
print('FOLD DIR:', os.listdir(fold_dir))
for fn in os.listdir(fold_dir):
    p = os.path.join(fold_dir, fn)
    if os.path.isfile(p):
        print('  file', fn, os.path.getsize(p))
# checkpoint configs
for p in glob.glob(os.path.join(base, r'ext\jnliang__casmi26-scorer-*\checkpoint_configs.json')):
    d = json.load(open(p))
    print('==', os.path.basename(os.path.dirname(p)))
    for k,v in d.items():
        if isinstance(v, dict):
            print('  ',k, 'keys=', list(v.keys())[:12])
        else:
            s = str(v)
            print('  ',k, '=', s[:200])
# r5 analysis file
w = os.path.join(base, r'analysis\deepseek\work')
for f in sorted(os.listdir(w)):
    if 'r5_analysis' in f or 'deep300' in f:
        print('WORK:', f, os.path.getsize(os.path.join(w,f)))
