"""TASK_AN_TIME: time the analog overlay's parts on the visible test set.

Runs the shipped analog cell's own functions:
  build_spectra -> load_library(train.parquet) -> library_raw_edges -> anchor build ->
  _analog_score_one per molecule (the per-window Morgan fingerprint + Tanimoto vote) -> merge-parse cost.

Timed for 50 and 100 visible test molecules, then scaled to the hidden run's ~400 molecules.
The library is built once (it does not depend on the molecule subset).

Run: py -3.14 -X utf8 analysis/deepseek/an_time_parts.py [--n 100] [--profile 8]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
ANB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
VEND = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"


def nb_cells(path, marker):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in nb["cells"] if marker in "".join(c["source"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--profile", type=int, default=8)
    ap.add_argument("--out", default="an_time_parts.json")
    a = ap.parse_args()

    t_start = time.perf_counter()
    ns = {"__name__": "an_time"}
    exec(compile(nb_cells(NB, "def build_spectra"), "<nnet>", "exec"), ns)
    exec(compile(nb_cells(ANB, "# ===== ANALOG: library-analogue voting"), "<analog>", "exec"), ns)
    ns["_NNET_MIN_FREE_GB"] = 0.5
    timings = {}

    te = pd.read_parquet(ROOT / "data/test.parquet")
    ids = sorted(te.molecule_id.astype(str).unique())
    rng = np.random.default_rng(0)
    sample = list(rng.permutation(ids))
    sel = sample[:a.n]
    print("test molecules", len(ids), "sample", len(sel), flush=True)

    t = time.perf_counter()
    spectra_all = ns["build_spectra"](te, set(sel), None)
    timings["build_spectra"] = dict(secs=time.perf_counter() - t, molecules=len(spectra_all))
    print("build_spectra", round(timings["build_spectra"]["secs"], 2), "s groups", len(spectra_all), flush=True)

    t = time.perf_counter()
    library, structures = ns["load_library"](ROOT / "data/train.parquet", None)
    timings["load_library"] = dict(secs=time.perf_counter() - t,
                                   entries={k: int(len(library[k]["prec"])) for k in library},
                                   structures=len(structures))
    print("load_library", round(timings["load_library"]["secs"], 2), "s", timings["load_library"]["entries"], flush=True)

    t = time.perf_counter()
    ns["_analog_init"](str(VEND / "pc_mass.npy"), str(VEND / "pc_off.npy"), str(VEND / "pc_smiles.npy"))
    ns["_AN_STATE"]["deadline"] = float("inf")
    ns["_AN_STATE"]["ppm"] = 10.0
    timings["analog_init"] = dict(secs=time.perf_counter() - t)

    per_n = {}
    for n in (50, 100):
        if n > len(sel):
            continue
        sub = set(sel[:n])
        spectra = {m: v for m, v in spectra_all.items() if m in sub}
        t = time.perf_counter()
        raw = ns["library_raw_edges"](spectra, library, None)
        te_s = time.perf_counter() - t
        best = {}
        for q, ik, adduct, cosine, matches, qprec, lprec, *_ in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
            old = best.get((q, ik))
            if old is None or cosine > old[0]:
                best[(q, ik)] = (float(cosine), adduct, float(qprec))
        per = {}
        for (q, ik), (cosine, adduct, qprec) in best.items():
            if ik not in structures:
                continue
            per.setdefault(q, []).append((cosine, ik, adduct, qprec))
        anchors = {}
        for q, items in per.items():
            items.sort(key=lambda x: (-x[0], x[1]))
            anchors[q] = ([(max(0.0, c) ** 4, structures[ik]) for c, ik, _, _ in items[:5]], items[0][2], items[0][3])
        tasks = []
        for mid, (anc, adduct, qprec) in anchors.items():
            sign = -1.00728 if str(adduct).endswith("+") else 1.00728
            tasks.append((mid, float(qprec) + sign, anc))
        per_n[n] = dict(spectra=len(spectra), raw_edges=len(raw), tasks=len(tasks),
                        edges_secs=te_s, anchors=anchors, tasks_list=tasks)
        print(f"n={n} groups {len(spectra)} raw {len(raw)} tasks {len(tasks)} edges {te_s:.1f}s", flush=True)

    for n in (50, 100):
        if n not in per_n:
            continue
        tasks = per_n[n]["tasks_list"][:n]
        t = time.perf_counter()
        rows = 0
        got = 0
        for task in tasks:
            mid, cands, nrows = ns["_analog_score_one"](task)
            rows += nrows
            got += len(cands)
        secs = time.perf_counter() - t
        timings[f"score_{n}"] = dict(secs=secs, tasks=len(tasks), rows=rows, candidates=got,
                                     secs_per_task=secs / max(len(tasks), 1))
        print(f"score n={n} {secs:.1f}s tasks {len(tasks)} rows {rows} -> {secs / max(len(tasks),1):.2f}s/task", flush=True)

    # ---- profile the per-row work on a few tasks + window overlap
    prof = dict(tasks=0, rows=0, parse=0.0, canon=0.0, fp=0.0, tani=0.0, window=0.0,
                raw_unique=0, canon_unique=0, dup_raw=0, dup_canon=0)
    Chem, gen = ns["_AN_STATE"]["Chem"], ns["_AN_STATE"]["gen"]
    from rdkit import DataStructs
    seen_raw, seen_canon = set(), set()
    for task in per_n[100]["tasks_list"][:a.profile]:
        mid, neutral, anchors = task
        t = time.perf_counter()
        rows = ns["_analog_window"](neutral)
        prof["window"] += time.perf_counter() - t
        prof["tasks"] += 1
        prof["rows"] += len(rows)
        fps = []
        for w, s in anchors:
            am = Chem.MolFromSmiles(str(s))
            if am is not None:
                Chem.RemoveStereochemistry(am)
                fps.append((float(w), gen.GetFingerprint(am)))
        row_seen = set()
        for s in rows:
            t = time.perf_counter()
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            prof["parse"] += time.perf_counter() - t
            t = time.perf_counter()
            Chem.RemoveStereochemistry(m)
            canon = Chem.MolToSmiles(m)
            prof["canon"] += time.perf_counter() - t
            if s in seen_raw:
                prof["dup_raw"] += 1
            else:
                seen_raw.add(s)
            if canon in seen_canon:
                prof["dup_canon"] += 1
            else:
                seen_canon.add(canon)
            if canon in row_seen:
                continue
            row_seen.add(canon)
            t = time.perf_counter()
            fp = gen.GetFingerprint(m)
            prof["fp"] += time.perf_counter() - t
            t = time.perf_counter()
            for w, afp in fps:
                DataStructs.TanimotoSimilarity(fp, afp)
            prof["tani"] += time.perf_counter() - t
    prof["raw_unique"] = len(seen_raw)
    prof["canon_unique"] = len(seen_canon)
    prof["rows_per_task"] = prof["rows"] / max(prof["tasks"], 1)
    timings["profile"] = prof
    print("profile", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in prof.items()}, flush=True)

    # ---- merge-loop parse cost: 25 base candidates + up to 5 new, per molecule
    t = time.perf_counter()
    n_merge = 100
    parsed = 0
    for i in range(n_merge):
        mid, neutral, anchors = per_n[100]["tasks_list"][i % len(per_n[100]["tasks_list"])]
        rows = ns["_analog_window"](neutral)
        cand = rows[:30]
        for s in cand:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                Chem.MolToSmiles(m)
                parsed += 1
    timings["merge_parse"] = dict(secs=time.perf_counter() - t, molecules=n_merge, parsed=parsed,
                                  secs_per_molecule=(time.perf_counter() - t) / n_merge)

    timings["wall_total"] = round(time.perf_counter() - t_start, 1)
    out = dict(n=a.n, timings=timings,
               n_spectra_test=int(len(te)), n_molecules_test=int(len(ids)))
    (WORK / a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("saved", WORK / a.out, "wall", timings["wall_total"], flush=True)


if __name__ == "__main__":
    main()
