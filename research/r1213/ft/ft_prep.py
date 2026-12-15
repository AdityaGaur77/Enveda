"""V11-TNP fine-tune, step 1 (CPU): flags, held-out eval slates, cleavage cache.

Runs after the jnliang prep scripts (prep_scorer_v2_data.py, prep_mol_graphs.py, build_timnp_cv500.py)
have written --data. Writes into --out:
  flags.npz   per-mid uint8: is_enp (enveda-np-examples), is_nplib (NP_LIBS spectra), hold (r5 clean + r8 keys)
  slates.npz  TimNP-CV val mids (timsTOF spectra) x [truth + up to 31 same-formula decoys from all 715k mols]
  enum.pkl    (frag_map, fp_map) for every train mid + every slate candidate (V11 cleavage + 256b Morgan)
"""
import argparse, hashlib, multiprocessing as mp, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

NP_LIBS = {"riken", "gnps", "massbank", "mona", "msdial", "enveda-np-examples", "masaryk", "spectraverse"}
N_DECOY = 31


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--hold", type=Path, required=True, help="text file, whitespace-separated ik14 keys")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N train mids")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.code))
    import train_v11_isomer_crossphys as T

    t0 = time.time()
    mm = pd.read_parquet(a.data / "mol_meta.parquet", columns=["ik14", "formula", "in_train"])
    ik = mm["ik14"].astype(str).to_numpy()
    tr = pq.read_table(a.train, columns=["inchikey14", "ingest_lib"]).to_pandas().drop_duplicates()
    enp = set(tr.loc[tr.ingest_lib == "enveda-np-examples", "inchikey14"])
    nplib = set(tr.loc[tr.ingest_lib.isin(NP_LIBS), "inchikey14"])
    hold = set(a.hold.read_text().split())
    iks = pd.Series(ik)  # hash isin: np.isin on 715k strings took ~19 min
    flags = dict(is_enp=iks.isin(enp).to_numpy(np.uint8), is_nplib=iks.isin(nplib).to_numpy(np.uint8),
                 hold=iks.isin(hold).to_numpy(np.uint8))
    np.savez(a.out / "flags.npz", **flags)
    print(f"[ft_prep] flags: enp={flags['is_enp'].sum()} nplib={flags['is_nplib'].sum()} hold_in_meta={flags['hold'].sum()}"
          f" hold_in_train={(flags['hold'] & (mm.in_train.to_numpy() == 1)).sum()} ({time.time()-t0:.0f}s)", flush=True)

    # held-out eval slates: TimNP-CV val mids with timsTOF spectra (same set V11's own CV eval uses)
    data = T.LightV11Data(a.data)
    val = np.array(sorted(data.by_mol_tims.keys()), dtype=np.int64)
    by_f = mm.groupby("formula").indices
    S = np.full((len(val), 1 + N_DECOY), -1, dtype=np.int64)
    for i, m in enumerate(val):
        others = [int(x) for x in by_f[mm.formula.iat[m]] if x != m]
        others.sort(key=lambda x: h(ik[m] + ik[x]))  # deterministic per-query decoy order
        row = [int(m)] + others[:N_DECOY]
        S[i, :len(row)] = row
    half = np.array([h(ik[m]) % 2 for m in val], dtype=np.uint8)  # 0 = select half, 1 = report half
    np.savez(a.out / "slates.npz", val_mids=val, cids=S, half=half, is_enp=flags["is_enp"][val])
    print(f"[ft_prep] slates: {len(val)} val mids (enp {int(flags['is_enp'][val].sum())}), "
          f"mean slate {(S >= 0).sum(1).mean():.1f}, select/report {int((half == 0).sum())}/{int((half == 1).sum())}", flush=True)

    tr_mids = data.all_tr_mids if not a.limit else data.all_tr_mids[:a.limit]
    need = sorted(set(int(x) for x in tr_mids) | set(int(x) for x in S[S >= 0]))
    t1 = time.time()
    frag_map, fp_map = {}, {}
    with mp.Pool(a.workers) as pool:
        for mid, (rec, fp) in pool.imap_unordered(T._enum_worker_v11, [(m, str(data.smiles[m]), 192) for m in need], chunksize=256):
            frag_map[mid] = rec
            fp_map[mid] = fp
    with open(a.out / "enum.pkl", "wb") as f:
        pickle.dump((frag_map, fp_map), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[ft_prep] enumerated {len(frag_map):,} mols in {time.time()-t1:.0f}s; total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
