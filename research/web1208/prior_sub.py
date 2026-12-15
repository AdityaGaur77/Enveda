"""Spectrum-blind prior subtraction (arXiv 2610.37979 Eq.3: score = prior + PMI). For each NP query, score its COCONUT
pool against spectra of M OTHER train molecules with the SAME formula (real isomer spectra, not in the pool), take the
mean as each candidate's blind prior, and test z(s) - a*z(prior) for CP and V11 (best_validation ckpts)."""
import os, sys, pickle, hashlib
os.environ["NP_FAST"] = "1"
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(__file__))
import np_score_fast as S
W = "analysis/deepseek/work/"
M = 3

def main():
    q = pd.read_parquet(W + "web1208_np_q.parquet"); cand = pd.read_parquet(W + "web1208_np_cands.parquet")
    forms = set(q.formula)
    t = pq.read_table("data/train.parquet", columns=["ingest_lib", "inchikey14", "molecular_formula", "adduct", "ionization_mode",
                      "instrument_type", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
                      filters=[("molecular_formula", "in", list(forms))]).to_pandas()
    t = t[t.ingest_lib != "enveda-np-examples"]
    t["tims"] = (t.instrument_type == "timsTOF").astype(int)
    tasks = []
    for r in q.itertuples():
        g = cand[cand.qk == r.key]
        if len(g) < 5: continue
        pool = set(g.skey)
        d = t[(t.molecular_formula == r.formula) & ~t.inchikey14.isin(pool)]
        if d.empty: continue
        mols = sorted(d.inchikey14.unique(), key=lambda k: hashlib.md5((r.key + k).encode()).hexdigest())[:M]
        for j, mk in enumerate(mols):
            dd = d[d.inchikey14 == mk].sort_values("tims", ascending=False).head(3)
            rows = [dict(precursor_mz=x.precursor_mz, mzs=x.ms2_mzs, its=x.ms2_normalized_intensities, adduct=x.adduct,
                         pol=x.ionization_mode, collision_energy_ev=x.collision_energy_ev) for x in dd.itertuples()]
            tasks.append((r.key + f"#{j}", g.skey.tolist(), g.smiles.tolist(), rows))
    print("decoy tasks", len(tasks), flush=True)
    from multiprocessing import Pool
    with Pool(3, initializer=S._init, initargs=(2, 0)) as P:
        res = list(P.imap_unordered(S.score_query, tasks, chunksize=1))
    out = [dict(qk=r["out"]["qk"], keys=r["keys"], cp=r["cp"], v11=r["v11"], san=r["san"]) for r in res]
    pd.to_pickle(out, W + "web1208_np_prior.pkl"); print("saved", len(out))

if __name__ == "__main__":
    main()
