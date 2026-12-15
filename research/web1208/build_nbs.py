"""Builds kaggle/p531co (p531dp4 + COCONUT weak-group deep cell) and kaggle/p531nl (p531s + leader-demotion cell)."""
import json, copy
R = 'C:/Users/adity/Downloads/Enveda/'
def load(p): return json.load(open(R + p, encoding='utf8'))
def save(nb, slug, meta_from):
    json.dump(nb, open(R + f'kaggle/{slug}/casmi26-{slug}.ipynb', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    m = load(meta_from); m.pop('id_no', None)
    m.update(id=f'ditygr/casmi26-{slug}', title=f'casmi26 {slug}', code_file=f'casmi26-{slug}.ipynb')
    json.dump(m, open(R + f'kaggle/{slug}/kernel-metadata.json', 'w', encoding='utf8'), indent=2)
def src(c): return ''.join(c['source'])
def setsrc(c, s): c['source'] = s.splitlines(True); c['outputs'] = []; c['execution_count'] = None

# --- p531co ---
def build_co(slug, cell_file, title, extra_root=None):
    nb = load('kaggle/p531dp4/casmi26-p531dp4.ipynb')
    c = nb['cells'][42]; s = src(c)
    i = s.index("_DP_SRC = r'''") + len("_DP_SRC = r'''"); j = s.index("'''", i)
    new = open(R + cell_file, encoding='utf8').read()
    assert "'''" not in new
    s = s[:i] + new + s[j:]
    s = s.replace("# ===== ours (p531dp): DEEP same-formula rescoring (sanpier 500 -> CP 100 -> CP+V11), outsiders at ranks 2/4/6 =====", title, 1)
    if extra_root:
        a = "'pubchem-tier', 'pubchem-popularity-prior', 'casmi-spectrum-model')"
        assert s.count(a) == 1
        s = s.replace(a, a[:-1] + f", '{extra_root}')")
    setsrc(c, s)
    save(nb, slug, 'kaggle/p531dp4/kernel-metadata.json')
build_co('p531co2', 'research/web1208/deep_cell_coco2.py',
         "# ===== ours (p531co2): COCONUT same-formula rescoring (0.25 CP + V10), WEAK group only, outsiders at ranks 2-11 =====",
         'scorer-v10-fwdfrag')
nb = load('kaggle/p531dp4/casmi26-p531dp4.ipynb')
c = nb['cells'][42]; s = src(c)
i = s.index("_DP_SRC = r'''") + len("_DP_SRC = r'''"); j = s.index("'''", i)
new = open(R + 'research/web1208/deep_cell_coco.py', encoding='utf8').read()
assert "'''" not in new
s = s[:i] + new + s[j:]
s = s.replace("# ===== ours (p531dp): DEEP same-formula rescoring (sanpier 500 -> CP 100 -> CP+V11), outsiders at ranks 2/4/6 =====",
              "# ===== ours (p531co): COCONUT same-formula rescoring (CP+V11), WEAK group only, outsiders at ranks 2-11 =====", 1)
a = "'pubchem-tier', 'pubchem-popularity-prior', 'casmi-spectrum-model')"
assert s.count(a) == 1
# roots unchanged: the pool is found by its own /kaggle/input search (v4g assets must not shadow model files)
setsrc(c, s)
save(nb, 'p531co', 'kaggle/p531dp4/kernel-metadata.json')

# --- p531nl ---
nb = load('kaggle/p531s/casmi26-p531s.ipynb')
assert 'v66ag_proof' in src(nb['cells'][42])
cell = copy.deepcopy(nb['cells'][41]); setsrc(cell, open(R + 'research/web1208/nl_cell.py', encoding='utf8').read())
cell.pop('id', None)
nb['cells'].insert(42, cell)
save(nb, 'p531nl', 'kaggle/p531s/kernel-metadata.json')
print('built')
