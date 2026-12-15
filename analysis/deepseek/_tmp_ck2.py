import json, glob, os
base=r'C:\Users\adity\Downloads\Enveda'
# training code config
p=os.path.join(base,r'ext\jnliang__casmi26-scorers-training-code\checkpoint_configs.json')
if os.path.exists(p):
    d=json.load(open(p))
    print('== training-code/checkpoint_configs.json')
    print(json.dumps(d, indent=2)[:6000])
# per scorer configs
for p in sorted(glob.glob(os.path.join(base,r'ext\jnliang__casmi26-scorer-*\*.json'))):
    print('==', p.replace(base+'\\',''))
    try:
        d=json.load(open(p))
        print(json.dumps(d, indent=2)[:2000])
    except Exception as e:
        print('ERR',e)
