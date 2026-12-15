import json, glob, os
base=r'C:\Users\adity\Downloads\Enveda'
for p in sorted(glob.glob(os.path.join(base,r'ext\jnliang__casmi26-scorer-*\checkpoint_configs.json'))):
    d=json.load(open(p))
    name=os.path.basename(os.path.dirname(p))
    print('==',name)
    print(json.dumps(d, indent=2))
    print()
# also look at training code
tc = os.path.join(base, r'ext\jnliang__casmi26-scorers-training-code')
if os.path.isdir(tc):
    for fn in sorted(os.listdir(tc)):
        print('TC:', fn)
