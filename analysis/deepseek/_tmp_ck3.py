import json, os, glob
base=r'C:\Users\adity\Downloads\Enveda'
# check which checkpoints exist per scorer
for d in ['jnliang__casmi26-scorer-v10-fwdfrag','jnliang__casmi26-scorer-v9-fwdfrag',
          'jnliang__casmi26-scorer-v11-isomercross','jnliang__casmi26-scorer-v7-crossphys',
          'jnliang__casmi26-scorer-v7-xinst']:
    p=os.path.join(base,'ext',d)
    print('==',d)
    for fn in sorted(os.listdir(p)):
        if fn.endswith('.pt') or fn.endswith('.json') or os.path.isdir(os.path.join(p,fn)):
            pp=os.path.join(p,fn)
            if os.path.isdir(pp):
                for fn2 in sorted(os.listdir(pp)):
                    print('  ',fn+'/'+fn2, os.path.getsize(os.path.join(pp,fn2)))
            else:
                print('  ',fn, os.path.getsize(pp))
