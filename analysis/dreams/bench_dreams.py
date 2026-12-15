"""DreaMS analog propagation on the isomer bench (2026-10-24).

DreaMS (pretrained spectrum transformer, hengck23 minimal port; weights loaded weights_only) embeds each positive-mode
bench spectrum; neighbours = the K most similar MassSpecGym spectra (precomputed DreaMS embeddings, 231k) AFTER removing
every library spectrum of the molecule's own structure (InChIKey first block): the class-2 situation, no reference
spectrum of the answer. Candidate score = similarity-weighted Tanimoto (Morgan r2 2048) to the neighbours' structures:
  dreams_max : max over neighbours of cos(q, n) * Tanimoto(c, s_n)
  dreams_soft: sum over neighbours of softmax(cos / 0.02) * Tanimoto(c, s_n)
Sanity check first: re-embedding 200 MassSpecGym spectra must reproduce the stored embeddings (cosine ~ 1).

work/fiora_venv/Scripts/python.exe analysis/dreams/bench_dreams.py [--k 20]  -> work/isobench/scores_dreams.json
"""
import argparse
import importlib.util
import json
import pickle
import time

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
ROOT = r'C:/Users/adity/Downloads/Enveda'
DL = f'{ROOT}/work/dreams/dl'
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


class SafeUnpickler(pickle.Unpickler):
    OK = {('numpy._core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype')}

    def find_class(self, mod, name):
        if (mod, name) in self.OK:
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=20); a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('dreams_minimal_model', f'{DL}/dreams_minimal_model.py')
    DM = importlib.util.module_from_spec(spec); spec.loader.exec_module(DM)
    torch.set_num_threads(4)
    model = DM.load_model(f'{DL}/embedding_model_state_dict.pt', device='cpu')
    meta = SafeUnpickler(open(f'{DL}/MassSpecGym_DreaMS_meta.pkl', 'rb')).load()
    E = np.load(f'{DL}/MassSpecGym_DreaMS_embeddings.npy').astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    keys, smis = np.asarray(meta['INCHIKEY']), np.asarray(meta['smiles'])
    log('library', E.shape)
    rng = np.random.default_rng(0); chk = []                       # sanity: our preprocessing == theirs
    for i in rng.choice(len(E), 200, replace=False):
        sp = meta['spectrum'][i]; k = sp[0] > 0
        e = DM.embed_spectrum(model, sp[0][k], sp[1][k], float(meta['precursor_mz'][i]))
        chk.append(float(e @ E[i] / (np.linalg.norm(e) + 1e-12)))
    log('re-embed check cosine: median', round(float(np.median(chk)), 4), 'min', round(float(np.min(chk)), 4))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ukeys, first = np.unique(keys, return_index=True)
    ufp = {}
    for k, i in zip(ukeys, first):
        m = Chem.MolFromSmiles(str(smis[i]))
        ufp[k] = gen.GetFingerprint(m) if m is not None else None
    log('library structures', len(ufp))
    bench = json.load(open(f'{ROOT}/work/isobench/bench.json'))
    out = {'dreams_max': {}, 'dreams_soft': {}}
    nq = 0
    for mol in bench:
        q = []
        for s in mol['spectra']:
            if s['mode'] != 'positive':
                continue
            e = DM.embed_spectrum(model, np.asarray(s['mz'], float), np.asarray(s['it'], float), float(s['prec']))
            q.append(e / (np.linalg.norm(e) + 1e-12))
        if not q:
            continue
        sims = np.max(E @ np.stack(q).T, axis=1)                   # best match over the molecule's spectra
        sims[keys == mol['key']] = -1                              # leave-structure-out
        order = np.argsort(-sims)
        nb, seen = [], set()                                       # top-K neighbour STRUCTURES (best spectrum each)
        for i in order:
            if keys[i] in seen or ufp.get(keys[i]) is None:
                continue
            seen.add(keys[i]); nb.append((float(sims[i]), ufp[keys[i]]))
            if len(nb) >= a.k:
                break
        s_nb = np.array([x[0] for x in nb]); w = np.exp((s_nb - s_nb.max()) / 0.02); w /= w.sum()
        dmax, dsoft = {}, {}
        for c in mol['cands']:
            m = Chem.MolFromSmiles(c['smiles'])
            if m is None:
                continue
            fp = gen.GetFingerprint(m)
            t = np.array(DataStructs.BulkTanimotoSimilarity(fp, [x[1] for x in nb]))
            dmax[c['smiles']] = float(np.max(s_nb * t)); dsoft[c['smiles']] = float(w @ t)
        out['dreams_max'][mol['mid']] = dmax; out['dreams_soft'][mol['mid']] = dsoft
        nq += 1
        if nq % 200 == 0:
            log('molecules', nq)
    json.dump(out, open(f'{ROOT}/work/isobench/scores_dreams.json', 'w'))
    log('done; molecules scored', nq)


if __name__ == '__main__':
    main()
