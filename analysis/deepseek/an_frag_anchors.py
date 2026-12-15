"""AN-FRAG step 1: the *spectra* of the deployed neighbours, for shared-peak fragment work.

The neighbour parquets carry only (key, libkey, modcos, delta, smiles) — no spectrum. The deployed retrieval
scored each neighbour against the library consensus spectrum built by the notebook's `load_library`, so this
script rebuilds that library once, pulls the entry for every neighbour row, and writes it out as
`work/an_frag_anchors_*.parquet`:

    key, libkey, adduct, lprec, modcos, mz (list, 0.01 Da bins / 100), amp (list, sqrt-intensity, L2)

Adduct recovery: the deployed edges are same-adduct but the parquet does not store the adduct, so for each
(key, libkey) the adduct whose |qprec - lprec| reproduces the stored `delta` wins.

Run: py -3.14 -X utf8 analysis/deepseek/an_frag_anchors.py --train data/train.parquet \
        --nb analog_deployed_neighbors.parquet --out an_frag_anchors_warm.parquet
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"


def nnet_ns():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    ns = {"__name__": "nnet"}
    exec(compile(cell.split("\ndef run(")[0], "<nnet-cell>", "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--nb", default="analog_deployed_neighbors.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ns = nnet_ns()
    ns["_NNET_MIN_FREE_GB"] = 0.3
    t0 = time.time()
    library, structures = ns["load_library"](Path(args.train))
    print("library", {a: int(len(library[a]["prec"])) for a in library}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    nb = pd.read_parquet(WORK / args.nb)
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet", columns=["inchikey14", "adduct", "precursor_mz"])
    qprec = sp.groupby([sp.inchikey14.astype(str), sp.adduct.astype(str)]).precursor_mz.median().to_dict()
    pos = {a: {str(k): i for i, k in enumerate(library[a]["ik"])} for a in library}

    rows, miss = [], 0
    for r in nb.itertuples(index=False):
        best = None
        for a in library:
            j = pos[a].get(str(r.libkey))
            if j is None:
                continue
            lo, hi = int(library[a]["ptr"][j]), int(library[a]["ptr"][j + 1])
            lprec = float(library[a]["prec"][j])
            qp = qprec.get((str(r.key), a))
            gap = abs(abs(qp - lprec) - float(r.delta)) if qp is not None else 1e9
            if best is None or gap < best[0]:
                best = (gap, a, lo, hi, lprec)
        if best is None:
            miss += 1
            continue
        _, a, lo, hi, lprec = best
        rows.append(dict(key=str(r.key), libkey=str(r.libkey), adduct=a, lprec=lprec, modcos=float(r.modcos),
                         smiles=str(r.smiles),
                         mzs=(library[a]["bins"][lo:hi] / 100.0).tolist(),
                         amps=library[a]["amp"][lo:hi].tolist()))
    df = pd.DataFrame(rows)
    df.to_parquet(WORK / args.out, index=False)
    print("rows", len(df), "keys", df.key.nunique(), "adh", df.adduct.value_counts().to_dict(),
          "missing", miss, "wall", round(time.time() - t0, 1), "s ->", WORK / args.out)
    print("peak counts", df.mzs.map(len).describe().round(1).to_dict())


if __name__ == "__main__":
    main()
