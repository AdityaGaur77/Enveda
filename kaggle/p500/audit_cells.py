import io, json, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = r'C:\Users\adity\Downloads\Enveda\kaggle'
NAMES = ['vcat', 'vcatp', 'vcatw', 'vcat1', 'vcat3', 'formula', 'e180lib', 'fi', 'shuf']
for n in NAMES:
    for suf in ('', '-cpu'):
        d = os.path.join(BASE, 'vt509-nist-' + n + suf)
        if not os.path.isdir(d):
            print(f'{n + suf:14} MISSING DIR')
            continue
        nbs = [f for f in os.listdir(d) if f.endswith('.ipynb')]
        if not nbs:
            print(f'{n + suf:14} no notebook'); continue
        nb = json.load(open(os.path.join(d, nbs[0]), encoding='utf8'))
        meta = json.load(open(os.path.join(d, 'kernel-metadata.json'), encoding='utf8'))
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        last = code[-1]
        open(os.path.join(r'C:\Users\adity\AppData\Local\Temp\opencode', 'last_%s%s.py' % (n, suf)),
             'w', encoding='utf8').write(last)
        print(f'{n + suf:14} cells={len(nb["cells"]):3} gpu={meta.get("enable_gpu")} '
              f'ds={len(meta.get("dataset_sources", []))} lastB={len(last):6} '
              f'splice1={"add + cur[1:]" in last} raise={chr(10) + "            raise" in last} '
              f'PIPE_GATE={"PIPELINE_DONE" in last} ver={"2.0.0" in last}')
