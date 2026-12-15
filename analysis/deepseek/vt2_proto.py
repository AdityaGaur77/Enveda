"""Prototype v2 of the VT2 generator: self-enumerated max_steps=2, no derive() truncation."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
POOL = ROOT / "ext/ahmedberatozer__casmi26-v2-pool"
sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))

from casmi import chem, derive as D  # noqa: E402

MAX_PAR = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MAX_REACT = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
MAX_S = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0

MIDS = ["gnps:CAITUXPUHRQZLS", "gnps:SAOARDGIWWNRBU", "gnps:UOWJHJJPAKVBJE",
        "gnps:LAHMNEFRNHEKME", "gnps:LVDNCZLSNFMREW", "gnps:ZKDZVJKADBVJBW",
        "riken:MPDVSGSUYGUBLA", "enveda-np-examples:RMMXLENWKUUMAY",
        "enveda-np-examples:XUFQPHANEAPEMJ", "enveda-np-examples:AQCHWTWZEMGIFD",
        "enveda-np-examples:ZFXYFBGIUFBOJW", "enveda-np-examples:OZWKMVRBQXNZKK"]

bench = {m["mid"]: m for m in json.loads((ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))}
pm = pd.read_parquet(POOL / "pool_meta.parquet", columns=["mass", "smiles"])
MASS = pm.mass.values.astype(np.float64)
SMI = pm.smiles.values
O = np.argsort(MASS, kind="stable")
MASS, SMI = MASS[O], SMI[O]

BY = {}
for combo, m in D._combos(2):
    if len(combo) == 2:
        BY.setdefault(round(float(m), 5), []).append(combo)
# smallest net atom change first: a zero-delta pair (e.g. methyl_N then demethyl_N) is the single
# most common way a pool structure shares the truth's exact mass, and it is also the cheapest to
# enumerate, so the deadline never starves it.
GROUPS = sorted(BY.items(), key=lambda kv: (abs(kv[0]), len(kv[1]), kv[0]))
TD = {n: D._delta_mass(v[1]) for n, v in D._TRANSFORMS.items()}


def parents(target, lo, hi):
    out, seen = [], set()
    for d, _c in GROUPS:
        a = int(np.searchsorted(MASS, lo - d - 0.002, "left"))
        b = int(np.searchsorted(MASS, hi - d + 0.002, "right"))
        if b <= a:
            continue
        if b - a > MAX_PAR:
            k = (a + b) // 2
            a = max(a, k - MAX_PAR // 2)
            b = min(b, a + MAX_PAR)
        for i in range(a, b):
            s = SMI[i]
            if isinstance(s, str) and s and s not in seen:
                seen.add(s)
                out.append((float(MASS[i]), s))
    return out


def products(target, deadline):
    lo = target / (1.0 + 4.6e-6)
    hi = target / (1.0 - 3.0e-6)
    tol = max(0.003, target * 1.0e-5)
    rows, seen, nreact = [], set(), 0
    plist = parents(target, lo, hi)
    for m0, s0 in plist:
        if time.time() > deadline or nreact >= MAX_REACT:
            break
        mol0 = Chem.MolFromSmiles(s0)
        if mol0 is None:
            continue
        combos = D.matching_transforms(target - m0, tol, 2)
        combos.sort(key=lambda cmb: (abs(sum(TD.get(n, 0.0) for n in cmb)), cmb))
        for combo in combos:
            mols = [mol0]
            for name in combo:
                nxt = []
                for m in mols[:24]:
                    nxt.extend(D.apply_transform(m, name, max_products=24))
                    nreact += 1
                    if nreact >= MAX_REACT:
                        break
                mols = nxt
                if not mols or nreact >= MAX_REACT:
                    break
            for m in mols:
                try:
                    s = Chem.MolToSmiles(m)
                except Exception:
                    continue
                if s in seen:
                    continue
                seen.add(s)
                mp = chem.mol_props(s)
                if mp is None or not (lo - 1e-6 <= mp[1] <= hi + 1e-6):
                    continue
                rows.append(s)
    return rows, len(plist), nreact


def main():
    print(f"MAX_PAR={MAX_PAR} MAX_REACT={MAX_REACT} MAX_S={MAX_S}", flush=True)
    res = []
    t_all = time.time()
    for mid in MIDS:
        rec = bench[mid]
        precs = np.array([s["prec"] for s in rec["spectra"]], float)
        nm = chem.neutral_mass(precs, [s["adduct"] for s in rec["spectra"]])
        target = float(np.median(nm))
        t0 = time.time()
        rows, npar, nreact = products(target, t0 + MAX_S)
        secs = time.time() - t0
        tf = rec["formula"]
        tk = chem.raw_key(rec["truth_smiles"])
        hit_raw = 0
        for p in rows:
            mp = chem.mol_props(p)
            if mp is None or mp[0] != tf:
                continue
            if chem.raw_key(p) == tk:
                hit_raw = 1
                break
        res.append(dict(mid=mid, n_rows=len(rows), secs=round(secs, 2), n_parents=npar,
                        n_react=nreact, truth=hit_raw))
        print(f"{mid:44s} rows={len(rows):5d} {secs:6.2f}s par={npar:4d} react={nreact:6d} truth={hit_raw}",
              flush=True)
    df = pd.DataFrame(res)
    print(df.to_string(index=False))
    print("total", round(time.time() - t_all, 1), "s | truth", int(df.truth.sum()), "/", len(df),
          "| rows mean", int(df.n_rows.mean()), "max", int(df.n_rows.max()),
          "| secs mean", round(df.secs.mean(), 2), "max", round(df.secs.max(), 2))
    df.to_csv(ROOT / f"analysis/deepseek/work/vt2_proto_par{MAX_PAR}.csv", index=False)


if __name__ == "__main__":
    main()
