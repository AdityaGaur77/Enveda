import os, glob
roots = [r'C:\Users\adity\Downloads\Enveda\ext\lotus',
         r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark',
         r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-open-model-and-candidate-resources',
         r'C:\Users\adity\Downloads\Enveda\ext\prvsiyan__chebi-lipidmaps-casmi26',
         r'C:\Users\adity\Downloads\Enveda\ext\yangkuangou__coconut-2026-10-casmi26-keys',
         r'C:\Users\adity\Downloads\Enveda\ext\prvsiyan__coconut-casmi26-candidates']
for r in roots:
    print('===', r)
    for dp, dn, fn in os.walk(r):
        p = dp.replace(r, '')
        for f in fn:
            fp = os.path.join(dp, f)
            print(f'{os.path.getsize(fp)/1e6:9.2f} MB  {os.path.join(p, f)}')
