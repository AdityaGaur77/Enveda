import json, os
p=r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\r5_analysis_300_deep300.json'
d=json.load(open(p))
# show structure
def show(x, depth=0, prefix=''):
    if depth>2: 
        print(prefix+'...')
        return
    if isinstance(x, dict):
        for k,v in list(x.items())[:20]:
            if isinstance(v,(dict,list)):
                print(prefix+str(k)+':', type(v).__name__, len(v) if hasattr(v,'__len__') else '')
                show(v, depth+1, prefix+'  ')
            else:
                print(prefix+str(k)+':', repr(v)[:120])
    elif isinstance(x,list):
        print(prefix+f'[{len(x)} items]')
        if x: show(x[0], depth+1, prefix+'  ')
show(d)
