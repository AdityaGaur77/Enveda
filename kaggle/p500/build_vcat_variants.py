import json, os, subprocess, sys

names = ['vcat', 'vcatp', 'vcatw', 'vcat1', 'vcat3']
for n in names:
    r = subprocess.run([sys.executable, 'make_variant.py', n, 'vt509-nist'], capture_output=True, text=True)
    print(n, 'rc', r.returncode, (r.stdout or r.stderr).strip()[:200])

base = r'C:\Users\adity\Downloads\Enveda\kaggle'
cell = open(os.path.join(base, 'p500', 'vcat_cell.py'), encoding='utf-8').read()
for n in names:
    d = os.path.join(base, 'vt509-nist-' + n)
    nbp = os.path.join(d, 'casmi26-vt509-nist-%s.ipynb' % n)
    nb = json.load(open(nbp, encoding='utf8'))
    last = ''.join(nb['cells'][-1]['source'])
    m = json.load(open(os.path.join(d, 'kernel-metadata.json'), encoding='utf8'))
    import re
    mode = re.search(r"_VC_MODE = '(\w+)'", last)
    n_mode = last.count('_VC_MODE')
    print(f'{n:6} nb={os.path.getsize(nbp):7} cells={len(nb["cells"])} mode={mode.group(1) if mode else "?"} '
          f'| md_text={sum(1 for c in nb["cells"] if c["cell_type"]=="markdown" and "".join(c["source"]).strip())} '
          f'| ds={len(m["dataset_sources"])} has_vcat_ds={"ditygr/casmi26-vendor-np-catalogs" in m["dataset_sources"]} '
          f'| cell_bytes={len(last)}')
