"""AN-SLOTS step 1: analogue neighbours for the v66 SIM molecules that have a saved test parquet.

The SIM bench (work/out_v66-sim{0,1,2}) is the only leak-free instrument that has BOTH a real shipped
final-25 list (rank_rows.final_rank) and the query spectra the pipeline saw (work/msgpt/sim{0,1,2}_test.parquet),
so the PubChem tier overlay can be scored on the same molecules.  The analogue retrieval is the notebook's
own path (cell 17: build_spectra / load_library / library_raw_edges) with the deployed choices, and the
query's own compound is excluded by the competition metric key (analysis/formulainj/_frozen/cells/f47.py).

--scen warm   library = data/train.parquet
--scen cold   library = work/an_cold/train_no_enveda.parquet          (no enveda-180 rows at all)
--scen colder library = work/an_cold/train_no_enveda_pluskal.parquet  (no enveda-180, no pluskal_ms2)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
KEEP = 5

sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

LIBS = {
    "warm": ROOT / "data/train.parquet",
    "cold": W / "an_cold/train_no_enveda.parquet",
    "colder": W / "an_cold/train_no_enveda_pluskal.parquet",
}


def notebook_nnet():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    head = cell.split("\ndef run(")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<nnet-cell>", "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default="warm", choices=list(LIBS))
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    st["metric"] = st.smiles.map(canonicalize_smiles_to_ik14)
    st = st.drop_duplicates("mid").set_index("mid")
    truth_metric = {m: v for m, v in st.metric.items() if isinstance(v, str)}

    sp = pd.concat([pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet") for k in range(3)],
                   ignore_index=True)
    sp["molecule_id"] = sp.molecule_id.astype(str)
    allowed = set(truth_metric) & set(sp.molecule_id)
    if a.limit:
        allowed = set(sorted(allowed)[:a.limit])
    print("molecules", len(allowed), "spectra rows", int(sp.molecule_id.isin(allowed).sum()),
          "adducts", sp[sp.molecule_id.isin(allowed)].adduct.value_counts().head(6).to_dict(), flush=True)

    ns = notebook_nnet()
    ns["_NNET_MIN_FREE_GB"] = 0.05
    ns["_NNET_LIB_BATCH"] = 16384
    print("loading library", LIBS[a.scen], flush=True)
    library, structures = ns["load_library"](LIBS[a.scen])
    print("library", {x: int(len(library[x]["prec"])) for x in library}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    spectra = ns["build_spectra"](sp, allowed)
    print("query spectra", len(spectra), "/", len(allowed), round(time.time() - t0, 1), "s", flush=True)
    raw = ns["library_raw_edges"](spectra, library)
    print("raw edges", len(raw), round(time.time() - t0, 1), "s", flush=True)

    # best cosine per (query, structure), then drop the query's own compound by the competition metric key
    best = {}
    for e in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
        q, ik, adduct, cosine, matches, qprec, lprec = e[:7]
        old = best.get((q, ik))
        if old is None or cosine > old[0]:
            best[(q, ik)] = (cosine, adduct, qprec, lprec)
    per = {}
    for (q, ik), (cosine, adduct, qprec, lprec) in best.items():
        smi = structures.get(ik)
        if not smi:
            continue
        if q in st.index and ik == st.loc[q, "ik"]:
            continue
        if canonicalize_smiles_to_ik14(smi) == truth_metric.get(q):
            continue
        per.setdefault(q, []).append((ik, cosine, adduct, qprec, lprec, smi))
    rows = []
    for q, items in per.items():
        items.sort(key=lambda x: (-x[1], x[0]))
        for j, (ik, cosine, adduct, qprec, lprec, smi) in enumerate(items[:KEEP]):
            rows.append(dict(key=q, truth_metric=truth_metric.get(q, ""), prank=j + 1, libkey=ik,
                             modcos=float(cosine), qadduct=adduct, qprec=float(qprec), lprec=float(lprec),
                             delta=float(abs(qprec - lprec)), smiles=smi))
    df = pd.DataFrame(rows)
    out = a.out or f"an_slots_nb_{a.scen}.parquet"
    df.to_parquet(W / out, index=False)
    print("\nrows", len(df), "molecules with anchors", df.key.nunique(), "/", len(allowed))
    if len(df):
        print("top-1 modcos q", df[df.prank == 1].modcos.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
        print("prank counts", df.prank.value_counts().sort_index().to_dict())
        print("qadduct top1", df[df.prank == 1].qadduct.value_counts().to_dict())
    print("wall", round(time.time() - t0, 1), "s ->", W / out, flush=True)


if __name__ == "__main__":
    main()
