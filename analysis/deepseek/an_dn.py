"""AN_DN: does the public de novo model (aideesis/casmi26-dn-model-v1, 102M params, ckpt val_exact 0.0) ever write the
exact structure for molecules it never saw?  Set: r5 external GNPS/MassBank molecules (leak-checked vs train in r5_deep).
Metrics per molecule (samples pooled over its spectra): exact InChIKey-14 hit, right formula rate, best Tanimoto.
Output analysis/deepseek/work/an_dn.json.   usage: python analysis/deepseek/an_dn.py [n_samples]
"""
import sys, json, numpy as np, pandas as pd, torch
from collections import defaultdict
sys.path.insert(0, 'ext/aideesis_dn')   # reviewed: plain nn modules
from model_defs import PeakEmbedder, SpectrumEncoder, SmilesDecoder
from tokenizers import Tokenizer
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdMolDescriptors, AllChem
RDLogger.DisableLog('rdApp.*')
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
torch.set_num_threads(12)

ck = torch.load('ext/aideesis_dn/dnv1_best.pt', map_location='cpu', weights_only=True)
a, sd = ck['args'], ck['model']
pe = PeakEmbedder(a['dim'], 0.1); enc = SpectrumEncoder(a['dim'], a['heads'], a['layers'], a['ff'], 0.1, 'gelu')
dec = SmilesDecoder(a['dim'], ck['vocab'], a['layers'], a['heads'], a['ff'], 0.1, 'gelu')
for name, m in (('pe.', pe), ('enc.', enc), ('dec.', dec)):
    m.load_state_dict({k[len(name):]: v for k, v in sd.items() if k.startswith(name)}); m.eval()
tok = Tokenizer.from_file('ext/aideesis_dn/bpe.json'); inv = {v: k for k, v in tok.get_vocab().items()}

sp = pd.read_parquet('analysis/deepseek/work/r5_spectra.parquet')
clean = set(pd.read_parquet('analysis/deepseek/work/r5_clean150.parquet').key)
# shortcut: CPU decode has no KV cache (~20 s/spectrum); first spectrum of 64 clean molecules only. Upgrade on GPU.
sp = sp[sp.key.isin(clean)].drop_duplicates('key').head(64)


def ik(m):
    return Chem.MolToInchiKey(m)[:14]


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


gen = defaultdict(dict)
rows = list(sp.itertuples())
with torch.inference_mode():
    for s in range(0, len(rows), 8):
        ch = rows[s:s + 8]; seqs = []
        for r in ch:
            m = np.asarray(r.mzs, np.float32); it = np.asarray(r.its, np.float32)
            o = np.argsort(it)[::-1][:191]; m, it = m[o], it[o] / max(it.max(), 1e-9)
            seqs.append((np.concatenate([[r.precursor_mz], m]), np.concatenate([[2.0], it])))
        L = max(len(x[0]) for x in seqs)
        mz = torch.zeros(len(ch), L); itt = torch.zeros(len(ch), L); mk = torch.zeros(len(ch), L, dtype=torch.long)
        for i, (mm, ii) in enumerate(seqs):
            mz[i, :len(mm)] = torch.as_tensor(mm); itt[i, :len(mm)] = torch.as_tensor(ii); mk[i, :len(mm)] = 1
        h = enc(pe(mz, itt), mk)
        out, sc = dec.generate(h, mk, n_samples=NS, max_new_tokens=96)
        for b, r in enumerate(ch):
            for k in range(out.shape[1]):
                ids = [int(t) for t in out[b, k, 1:]]
                ids = ids[:ids.index(2)] if 2 in ids else ids
                smi = ''.join(inv.get(i, '') for i in ids if i not in (0, 1, 2))
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is not None:
                    key = ik(mol)
                    if float(sc[b, k]) > gen[r.key].get(key, (-1e9, None))[0]:
                        gen[r.key][key] = (float(sc[b, k]), mol)
        print(s + len(ch), 'spectra', flush=True)

res = []
for k, g in sp.groupby('key'):
    t = Chem.MolFromSmiles(g.smiles.iloc[0])
    if t is None:
        continue
    tf, tk, tfp = rdMolDescriptors.CalcMolFormula(t), ik(t), fp(t)
    c = sorted(gen.get(k, {}).values(), key=lambda x: -x[0])
    forms = [rdMolDescriptors.CalcMolFormula(m) for _, m in c]
    keys = [ik(m) for _, m in c]
    tan = [DataStructs.TanimotoSimilarity(tfp, fp(m)) for _, m in c]
    res.append(dict(key=k, clean=k in clean, n_valid=len(c), hit=tk in keys, hit_rank=keys.index(tk) + 1 if tk in keys else None,
                    form_ok=float(np.mean([f == tf for f in forms])) if forms else 0.0,
                    best_tan=max(tan) if tan else 0.0, top1_tan=tan[0] if tan else 0.0))
d = pd.DataFrame(res)
out = {}
for name, s in [('all', d), ('clean', d[d.clean])]:
    out[name] = dict(n=len(s), valid_per_mol=round(s.n_valid.mean(), 1), exact_hit=int(s.hit.sum()),
                     exact_hit_rate=round(float(s.hit.mean()), 4), formula_ok_rate=round(float(s.form_ok.mean()), 3),
                     best_tan_median=round(float(s.best_tan.median()), 3), top1_tan_median=round(float(s.top1_tan.median()), 3),
                     best_tan_ge_0_7=round(float((s.best_tan >= 0.7).mean()), 3),
                     hit_ranks=sorted(int(x) for x in s.hit_rank.dropna()))
json.dump(out, open('analysis/deepseek/work/an_dn.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
