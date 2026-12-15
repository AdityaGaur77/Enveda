"""Score the frozen BR_TOP dehydration pools with sanpier best_validation only.

No final/refit checkpoint is loaded. Every query is in sanpier's validation manifest and
is absent from enveda-np-examples. Resumable pickle output under analysis/deepseek/work.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
SAN = R / "ext/sanpier__casmi-spectrum-model-v1"
_S = {}


def init_worker(threads):
    sys.path.insert(0, str(SAN))
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    import features as sanf
    from model import SpectrumCandidateModel
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    RDLogger.DisableLog("rdApp.*")
    cfg = json.loads((SAN / "config.json").read_text())
    model = SpectrumCandidateModel(cfg)
    obj = torch.load(SAN / "best_validation_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    _S.update(torch=torch, Chem=Chem, model=model, cfg=cfg, sanf=sanf,
              gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))


def score_one(task):
    qk, keys, smis, spectra = task
    torch, Chem, model, cfg, sanf = _S["torch"], _S["Chem"], _S["model"], _S["cfg"], _S["sanf"]
    t0 = time.time()
    recs = []
    for row in spectra:
        mz = np.asarray(row["mzs"], float)
        it = np.asarray(row["its"], float)
        if len(mz) < 2 or len(mz) != len(it):
            continue
        p, nn = sanf.peaks(mz, it, float(row["precursor_mz"]), cfg["max_peaks"])
        mm, aa = sanf.metadata(float(row["precursor_mz"]), row.get("adduct", ""),
                               row.get("pol", ""), row.get("collision_energy_ev"))
        recs.append((p, nn, mm, aa))
    san = np.full(len(smis), np.nan, dtype=np.float32)
    if recs:
        with torch.inference_mode():
            tt = [torch.as_tensor(np.array([r[j] for r in recs])) for j in range(4)]
            z, p = model.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long())
            zq, pq = z.mean(0), p.mean(0)
        E = np.zeros((len(smis), cfg["fp_bits"]), np.float32)
        ok = np.zeros(len(smis), bool)
        for i, smi in enumerate(smis):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            E[i] = _S["gen"].GetFingerprintAsNumPy(mol)
            ok[i] = True
        with torch.inference_mode():
            for st in range(0, len(smis), 512):
                ix = np.where(ok[st:st + 512])[0] + st
                if not len(ix):
                    continue
                fp = torch.as_tensor(E[ix], dtype=torch.float32)
                val = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
                val = val + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
                san[ix] = val.cpu().numpy()
    return dict(qk=qk, keys=keys, smiles=smis, san=san.tolist(),
                seconds=round(time.time() - t0, 3), n_spectra=len(recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--depth", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="br_top_h2o_scores")
    a = ap.parse_args()
    q = pd.read_parquet(W / "br_top_h2o_queries.parquet")
    cand = pd.read_parquet(W / "r5_pool_cands_br_top_h2o.parquet")
    sp = pd.read_parquet(W / "br_top_h2o_spectra.parquet")
    by_sp = {str(k): g.to_dict("records") for k, g in sp.groupby("key")}
    by_c = {str(k): g for k, g in cand.groupby("qk")}
    out_path = W / (a.out + ".pkl")
    old = pd.read_pickle(out_path) if out_path.exists() else {"rows": []}
    rows_out = list(old.get("rows", []))
    done = {str(r["qk"]) for r in rows_out}
    tasks = []
    for qr in q.itertuples(index=False):
        qk = str(qr.key)
        if qk in done or qk not in by_c or qk not in by_sp:
            continue
        g = by_c[qk]
        n = min(a.depth, len(g))
        tasks.append((qk, g.ck.astype(str).tolist()[:n], g.smiles.astype(str).tolist()[:n], by_sp[qk]))
    if a.limit:
        tasks = tasks[:a.limit]
    print("sanpier best_validation: remaining", len(tasks), "already", len(done),
          "depth", a.depth, "workers", a.workers, "threads", a.threads, flush=True)
    t0 = time.time()

    def save(final=False):
        pd.to_pickle(dict(rows=rows_out,
                          meta=dict(model="sanpier best_validation_model.pt", split="validation",
                                    depth=a.depth, wall=time.time() - t0, n_done=len(rows_out),
                                    workers=a.workers, threads=a.threads)), out_path)
        print("saved", len(rows_out), "queries", round(time.time() - t0, 1), "s", flush=True)

    if tasks:
        with Pool(a.workers, initializer=init_worker, initargs=(a.threads,)) as pool:
            for i, result in enumerate(pool.imap_unordered(score_one, tasks, chunksize=1), 1):
                rows_out.append(result)
                if i % 10 == 0 or i == len(tasks):
                    save()
    else:
        save(final=True)
    secs = np.asarray([r["seconds"] for r in rows_out], float)
    print("done", len(rows_out), "median s/query", float(np.median(secs)) if len(secs) else None,
          "total wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
