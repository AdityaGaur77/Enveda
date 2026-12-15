"""Two-step reach for the VT-missed molecules + final summary (reuses reach_audit.csv)."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vt_lib as L  # noqa: E402

T0 = time.time()


def main():
    import multiprocessing as mp
    import run_reach as R

    R.POOL = L.build_canon_sets(L.load_pool())
    print(f"pool loaded ({time.time()-T0:.0f}s)", flush=True)
    bench = L.load_bench()
    truth_of = {m["mid"]: m["truth_smiles"] for m in bench}
    popnan = {m["mid"] for m in bench
              if not np.isfinite(next((c["pop"] for c in m["cands"] if c["truth"]), float("nan")))}
    df1 = pd.read_csv(os.path.join(L.OUT, "reach_audit.csv"))
    missed = df1[((df1.npar_vt_new == 0) & (df1.mid.isin(popnan))) |
                 ((df1.npar_vt_new == 0) & (df1.lib == "enveda-np-examples"))]
    print(f"VT-missed: {len(missed)}", flush=True)
    two = []
    for _, r in missed.iterrows():
        a = R.reach_one(truth_of[r.mid], use_extra=True)
        parents = [p for p in a["e1"] if p not in R.POOL][:300]
        if not parents:
            two.append(dict(mid=r.mid, two_hit=0, n_e2=0))
            continue
        with mp.Pool(min(8, os.cpu_count() or 4)) as p:
            chunks = [parents[k::8] for k in range(8)]
            res = p.map(R.two_step_worker, [(truth_of[r.mid], ch, 8) for ch in chunks])
        e2 = set().union(*[set(x) for x in res]) if res else set()
        hits = {q: R.POOL[q] for q in e2 if q in R.POOL}
        two.append(dict(mid=r.mid, two_hit=len(hits), n_e2=len(e2)))
        print(f"two-step {r.mid}: E2 {len(e2)}, pool hits {len(hits)}", flush=True)
    pd.DataFrame(two).to_csv(os.path.join(L.OUT, "reach_twostep.csv"), index=False)

    df1["popnan"] = df1.mid.isin(popnan)
    summ = {}
    for arm, col in [("vt_one_step", "npar_vt"), ("vt_plus_new_rules", "npar_vt_new")]:
        for pop, sel in [("popnan88", df1.popnan), ("enveda", df1.lib == "enveda-np-examples"),
                         ("all", df1.popnan | (df1.lib == "enveda-np-examples"))]:
            d = df1[sel]
            summ[f"{arm}_{pop}"] = round(float((d[col] > 0).mean()), 4)
            dconf = d[d.val_ok > 0]
            summ[f"{arm}_confirmed_{pop}"] = round(float((dconf[col] > 0).mean()), 4)
    t2 = pd.read_csv(os.path.join(L.OUT, "reach_twostep.csv"))
    summ["two_step_on_missed"] = dict(n=len(t2), hits=int((t2.two_hit > 0).sum()))
    vr = df1[df1.val_n > 0]
    summ["forward_validation_rate"] = round(float(vr.val_ok.sum() / max(vr.val_n.sum(), 1)), 4)
    summ["n_forward_checks"] = int(vr.val_n.sum())
    en = df1[(df1.lib == "enveda-np-examples") & (df1.npar_vt > 0)]
    summ["npar_median_reached_enveda"] = float(en.npar_vt.median())
    summ["npar_p25_enveda"] = float(en.npar_vt.quantile(0.25))
    json.dump(summ, open(os.path.join(L.OUT, "reach_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print(f"done {time.time()-T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
