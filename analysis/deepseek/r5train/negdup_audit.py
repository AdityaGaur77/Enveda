"""R5-TRAIN measurement A (streaming, 1.5 GB RAM safe).

Reproduces the exact fingerprint the V11 sampler uses (Morgan radius 2, 256 bits,
packed to 4 uint64) and the exact sampler logic in
  train_v11_isomer_crossphys.py :: IsomerIndex.sample_negatives
then reports how often a picked "hard" negative is the SAME 2D graph as the anchor
(Tanimoto == 1.0, i.e. identical 256-bit FP). Those pairs differ only by stereo /
charge / isotope, which the official stereo-stripped InChIKey14 metric calls the
same molecule.

Writes analysis/deepseek/r5train/negdup_stats.json
"""
from __future__ import annotations
import json, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis" / "deepseek" / "r5train" / "negdup_stats.json"
t0 = time.time()

# ---- stream unique molecules, keeping ~no big arrays alive ----
pf = pq.ParquetFile(ROOT / "data" / "train.parquet")
seen: dict[str, tuple[str, str]] = {}
rows = 0
for batch in pf.iter_batches(batch_size=100_000,
                             columns=["inchikey14", "normalized_smiles", "molecular_formula"]):
    ik = batch.column("inchikey14").to_pylist()
    sm = batch.column("normalized_smiles").to_pylist()
    fo = batch.column("molecular_formula").to_pylist()
    for a, b, c in zip(ik, sm, fo):
        if a not in seen:
            seen[a] = (b, c)
    rows += len(ik)
    del ik, sm, fo, batch
    print("  rows", rows, "unique", len(seen), round(time.time() - t0, 1), "s", flush=True)

iks = list(seen.keys())
n = len(iks)
forms = np.empty(n, dtype=object)
smiles = np.empty(n, dtype=object)
for i, k in enumerate(iks):
    smiles[i], forms[i] = seen[k]
del seen
print("unique", n, flush=True)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
fp = np.zeros((n, 4), dtype=np.uint64)
ok = np.zeros(n, dtype=bool)
for i in range(n):
    m = Chem.MolFromSmiles(str(smiles[i]))
    if m is None:
        continue
    a = np.zeros((256,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a)
    fp[i] = np.packbits(a).view(np.uint64)
    ok[i] = True
    if (i + 1) % 50000 == 0:
        print("  fp", i + 1, round(time.time() - t0, 1), "s", flush=True)

by_form: dict[str, list[int]] = defaultdict(list)
for i in np.flatnonzero(ok):
    by_form[str(forms[i])].append(int(i))
form_u = np.array([str(f) for f in forms], dtype=object)

# duplicate-FP members inside a formula
dup_siblings = np.zeros(n, dtype=np.int32)
groups_with_dup = 0
for f, g in by_form.items():
    if len(g) < 2:
        continue
    packed = fp[g].tobytes()
    h: dict[bytes, list[int]] = {}
    for j, m in enumerate(g):
        h.setdefault(packed[j * 32:(j + 1) * 32], []).append(m)
    if any(len(v) > 1 for v in h.values()):
        groups_with_dup += 1
    for v in h.values():
        if len(v) > 1:
            for m in v:
                dup_siblings[m] = len(v) - 1

n_groups = sum(1 for g in by_form.values() if len(g) > 1)
anchors_with_dup = int((dup_siblings > 0).sum())
tail = {"n_molecules": int(n), "n_formulas": len(by_form), "n_formulas_ge2": int(n_groups),
        "formulas_with_identical_fp_pair": int(groups_with_dup),
        "molecules_with_2d_identical_sibling": int(anchors_with_dup),
        "share_molecules_with_2d_identical_sibling": round(anchors_with_dup / n, 5)}
print(json.dumps(tail, indent=2), flush=True)

# formula group sizes
gs = np.array([len(g) for g in by_form.values()])
for k in (2, 3, 6, 16, 25):
    print(f"molecules in formula groups >= {k}:", int(gs[gs >= k].sum()), flush=True)

fp_of = {int(m): fp[m] for m in np.flatnonzero(ok)}
pos_in = {int(m): int(m) for m in np.flatnonzero(ok)}
lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def tanimoto(q, idx):
    cands = fp[idx]
    inter = np.bitwise_and(cands, q[None, :]).view(np.uint8)
    union = np.bitwise_or(cands, q[None, :]).view(np.uint8)
    return lut[inter].sum(1) / np.maximum(lut[union].sum(1), 1.0)

# anchor pool weighted as V11 does (no tims/np flags here: richness only)
pool, wts = [], []
for f, g in by_form.items():
    if len(g) < 2:
        continue
    w = 1.5 if len(g) >= 3 else 1.0
    for m in g:
        pool.append(m); wts.append(w)
pool = np.array(pool, dtype=np.int64); wts = np.array(wts); wts /= wts.sum()
print("anchor pool", len(pool), flush=True)

rng = np.random.default_rng(20261203)
N_ANCH, K_NEG = 20000, 5
picked = ident = slates_id = 0
hist = Counter()
for _ in range(N_ANCH):
    a = int(rng.choice(pool, p=wts))
    grp = np.array(by_form[str(form_u[a])], dtype=np.int64)
    others = grp[grp != a]
    if len(others) <= K_NEG:
        negs = [int(x) for x in others]
    else:
        n_hard = max(1, (K_NEG * 3) // 5)
        n_rand = K_NEG - n_hard
        p2 = others if len(others) <= 128 else rng.choice(others, size=128, replace=False)
        q = fp[a]
        tans = tanimoto(q, np.array([pos_in[int(x)] for x in p2], dtype=np.int64))
        top_k = min(len(p2), max(n_hard * 4, 16))
        top_ix = np.argsort(-tans)[:top_k]
        chosen_hard = rng.choice(p2[top_ix], size=min(n_hard, len(top_ix)), replace=False)
        negs = [int(x) for x in chosen_hard]
        used = set(negs)
        rem = np.array([int(x) for x in others if int(x) not in used], dtype=np.int64)
        if len(rem) and n_rand:
            negs.extend(int(x) for x in rng.choice(rem, size=min(n_rand, len(rem)), replace=False))
    idn = int(sum(np.array_equal(fp_of[int(x)], fp[a]) for x in negs))
    picked += len(negs); ident += idn
    if idn:
        slates_id += 1
    hist[idn] += 1

res = dict(tail)
res.update({
    "anchor_pool": int(len(pool)),
    "slates_simulated": N_ANCH,
    "picked_negatives": picked,
    "picked_identical_negatives": ident,
    "share_picked_neg_identical": round(ident / max(1, picked), 5),
    "slates_with_identical_negative": slates_id,
    "share_slates_with_identical_negative": round(slates_id / N_ANCH, 5),
    "identical_per_slate_hist": dict(sorted(hist.items())),
})
OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2), flush=True)
print("total", round(time.time() - t0, 1), "s")
