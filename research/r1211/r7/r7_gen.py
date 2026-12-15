"""R7 step 1: linked-pair candidate generation on a LEAK-FREE, NON-example bench.
Queries = sanpier holdout (molecules.parquet split=validation; the 'san' scorer never saw them), natural (pool src>=2),
not enveda-np-examples, grouped into Murcko-scaffold families of 2..10 so related molecules co-occur (like one extract).
Links = N1C rule (same adduct, mcos >= .6, >= 6 peaks) with precursor shift > 0.5 Da.
For each link A<-B: candidates for A = analog_gen edits of B's TRUE structure (= a confident anchor) whose mass equals
M_A - M_B (1-2 steps, tol 3 mDa). Recall = A's truth among them (InChIKey14).
Control: anchor = a random unlinked bench molecule C with an edit path for M_A - M_C.
Out: research/r1211/r7/gen.pkl (per link: A, B, n_gen, hit, generated smiles), summary json."""
import sys, json, pickle, time, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, 'work/runlogs/p531nl/analog_src')
import analog_gen as AG
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
rng = np.random.default_rng(7)
mol = pd.read_parquet('ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
ho = mol[mol.split == 'validation']
pool = pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['key', 'src'])
nat = set(pool.loc[pool.src >= 2, 'key'])
exk = set(pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().inchikey14)
ho = ho[ho.key.isin(nat) & ~ho.key.isin(exk)].copy()
def scaf(s):
    try: return MurckoScaffold.MurckoScaffoldSmiles(smiles=s)
    except Exception: return ''
ho['scaf'] = [scaf(s) for s in ho.smiles]; ho = ho[ho.scaf.str.len() > 0]
fs = ho.groupby('scaf').key.transform('size'); ho = ho[(fs >= 2) & (fs <= 10)]
fams = ho.scaf.unique(); rng.shuffle(fams); keep = []; n = 0
for f in fams:
    g = ho[ho.scaf == f]; keep.append(g); n += len(g)
    if n >= 1500: break
B = pd.concat(keep); print('bench molecules', len(B), 'families', len(keep), flush=True)
cols = ['inchikey14', 'ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
pf = pq.ParquetFile('data/train.parquet'); rows = []; ks = set(B.key)
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=cols).to_pandas(); t = t[t.inchikey14.isin(ks)]
    if len(t): rows.append(t)
T = pd.concat(rows); T = T.groupby(['inchikey14', 'adduct']).head(4)
SP = {}
for (m, ad), g in T.groupby(['inchikey14', 'adduct']):
    pr = float(np.median(g.precursor_mz))
    mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
    it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
    k = mz < pr - 1.5; mz, it = mz[k], it[k]
    if not len(mz): continue
    u, inv = np.unique(np.round(mz, 2), return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
    SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
def mcos(a, b):
    (ma, ia, pa), (mb, ib, pb) = a, b; sh = pa - pb
    if abs(sh) > 200: return 0.0, 0
    cand = []
    for off in (0.0, sh):
        lo = np.searchsorted(mb, ma - off - 0.0101, 'left'); hi = np.searchsorted(mb, ma - off + 0.0101, 'right')
        for i in range(len(ma)):
            for j in range(lo[i], hi[i]): cand.append((ia[i] * ib[j], i, j))
    cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s += v; n += 1
    return s, n
K = sorted(SP); E = []; t0 = time.time()
for x in range(len(K)):
    for y in range(x + 1, len(K)):
        sh = set(SP[K[x]]) & set(SP[K[y]])
        if not sh or min(abs(SP[K[x]][a][2] - SP[K[y]][a][2]) for a in sh) <= 0.5: continue
        best = None
        for ad in sh:
            s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
            if n >= 6 and s >= 0.6 and (best is None or s > best): best = s
        if best is not None: E.append((K[x], K[y], best))
print('spectra', len(K), 'links', len(E), f'{time.time()-t0:.0f}s', flush=True)
info = B.set_index('key')
def ik(s):
    m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception: return None
def gen(anchor, delta):
    out = set()
    for p in AG.edit_paths(delta, 0.003, 2):
        out |= AG.generate(anchor, p)
        if len(out) > 3000: break
    return out
R = []; t0 = time.time()
for a, b, w in E:
    for A, Bk in ((a, b), (b, a)):
        d = float(info.mass[A] - info.mass[Bk]); g = gen(info.smiles[Bk], d)
        gk = {ik(s): s for s in g}; gk.pop(None, None)
        # control: random non-linked anchor with an edit path to A
        for _ in range(200):
            C = K[rng.integers(len(K))]
            if C in (A, Bk): continue
            dc = float(info.mass[A] - info.mass[C])
            if abs(dc) > 0.5 and AG.edit_paths(dc, 0.003, 2): break
        gc = {ik(s) for s in gen(info.smiles[C], dc)}
        R.append(dict(A=A, B=Bk, w=w, delta=d, same_fam=info.scaf[A] == info.scaf[Bk], n_gen=len(gk), hit=A in gk,
                      gen=list(gk.values())[:3000], ctrl_n=len(gc), ctrl_hit=A in gc))
pickle.dump(dict(R=R, E=E, bench=B[['key', 'smiles', 'formula', 'mass', 'scaf']]), open('research/r1211/r7/gen.pkl', 'wb'))
D = pd.DataFrame(R)
s = dict(bench=len(B), spectra=len(K), links=len(E), directed=len(D), with_path=int((D.n_gen > 0).sum()),
         recall_all=round(D.hit.mean(), 3), recall_given_path=round(D[D.n_gen > 0].hit.mean(), 3),
         targets_A=int(D.A.nunique()), targets_hit=int(D[D.hit].A.nunique()),
         median_gen=float(D[D.n_gen > 0].n_gen.median()), ctrl_recall=round(D.ctrl_hit.mean(), 4),
         same_family_links=int(D.same_fam.sum()), recall_same_fam=round(D[D.same_fam].hit.mean(), 3), secs=round(time.time() - t0))
json.dump(s, open('research/r1211/r7/gen_summary.json', 'w'), indent=1); print(json.dumps(s, indent=1))
