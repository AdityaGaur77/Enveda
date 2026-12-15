"""Score the deployed neighbour lists through the frozen bench (analog_bench.job).

--nb   neighbour parquet (default work/analog_deployed_neighbors.parquet)
--pow  weight exponent applied to the modified cosine (1 = linear as benched, 4 = notebook's cos**4)
--out  json

Everything else (tier window, v66 SIM scores, 5-slot mrr5, fusion ladders, bootstrap) is the frozen
analog_bench path, so numbers are directly comparable to analog_bench.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
import analog_bench as ab

WORK = ab.WORK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_deployed_neighbors.parquet")
    ap.add_argument("--pow", type=float, default=1.0)
    ap.add_argument("--out", default="analog_deployed.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            "ms2_mzs", "ms2_normalized_intensities"]
    sp = sp[cols].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))

    nb = pd.read_parquet(WORK / a.nb)
    ana = {}
    for r in nb.itertuples(index=False):
        ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos) ** a.pow))

    tasks = [(str(r.key), str(r.key), float(r.mass), by[str(r.key)], ana.get(str(r.key), []))
             for r in pop.itertuples(index=False) if str(r.key) in by]
    print("tasks", len(tasks), "with analogs", sum(1 for t in tasks if t[4]), "pow", a.pow,
          "workers", a.workers, flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(a.workers, initializer=ab._init) as P:
        res = P.map(ab.job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    sec = time.time() - t0
    print("wall", round(sec, 1), flush=True)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())

    base, mrr5m = ab.metrics(df)
    print(json.dumps(base, indent=2))
    print("5-slot merge mrr5 / gain")
    for c, v in sorted(mrr5m.items(), key=lambda kv: -kv[1]):
        print(f"  {c:24s} {v:.5f}  gain {0.4 * ab.Q * v:+.5f}")

    cis = {}
    for name in ("amax", "amax_k1", "amax_k5", "amax_k10"):
        arm = f"rank_m5_{name}"
        if arm in df:
            cis[arm] = ab.boot(df, arm, "rank_model")
        cis["rank_" + name] = ab.boot(df, "rank_" + name, "rank_model")
    print("\npaired bootstrap vs rank_model (5-slot mrr delta, 4000 draws)")
    for k, v in cis.items():
        print(f"  {k:22s} mean {v['mean']:+.5f} 95% [{v['lo95']:+.5f},{v['hi95']:+.5f}] p<=0 {v['p_le0']:.3f}")

    out = dict(n_tasks=len(df), wall_secs=sec, workers=a.workers, nb=a.nb, pow=a.pow,
               metrics=base, mrr5_merge=mrr5m, boot=cis, rows=df.to_dict("records"))
    (WORK / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / a.out)


if __name__ == "__main__":
    main()
