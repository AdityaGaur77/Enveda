"""AN-TIME: time the shipped analog cell's parts on the visible test.

Stages (all with the notebook's own code):
  build_spectra(400 visible molecules)
  load_library(train.parquet)                       (same for every molecule count)
  library_raw_edges(50 / 100 molecules)             (linear scaling check)
  _analog_score_one(tasks)                           (serial, plus a 4-process wall check)
The 400-molecule estimate uses the 100-molecule per-molecule costs and the measured task fraction.

Run: py -3.14 -X utf8 analysis/deepseek/an_time.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
OUT = WORK / "an_time.json"
KMAX = 5


def load_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    nnet = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    analog = next("".join(c["source"]) for c in nb["cells"] if "_ANALOG_NOTEBOOK = True" in "".join(c["source"]))
    g = {"__name__": "an_time_ns"}
    exec(compile(nnet.split("\ndef run(")[0], "<nnet>", "exec"), g)
    exec(compile(analog, "<analog>", "exec"), g)
    return g


def anchors_from_raw(g, raw, structures, allowed):
    best = {}
    for q, ik, adduct, cosine, matches, qprec, lprec, *_ in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
        if q not in allowed:
            continue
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
        anchors[q] = ([(max(0.0, c) ** 4, structures[ik]) for c, ik, _, _ in items[:KMAX]],
                      items[0][2], items[0][3])
    return anchors, per


def main():
    t_all = time.perf_counter()
    g = load_cells()
    g["_NNET_MIN_FREE_GB"] = 0.5   # local box has 5.8 GB free; Kaggle default is 2.0 with 13 GB free
    test = pd.read_parquet(ROOT / "data/test.parquet")
    ids = sorted(set(test.molecule_id.astype(str)))
    rng = np.random.default_rng(0)
    order = [ids[i] for i in rng.permutation(len(ids))]
    print("test", test.shape, "molecules", len(ids), flush=True)

    t = time.perf_counter()
    spectra = g["build_spectra"](test, set(ids), None)
    t_bs_all = time.perf_counter() - t
    print("build_spectra all", round(t_bs_all, 1), "s spectra", len(spectra), flush=True)

    t = time.perf_counter()
    library, structures = g["load_library"](ROOT / "data/train.parquet")
    t_lib = time.perf_counter() - t
    print("load_library", round(t_lib, 1), "s groups",
          {a: int(len(library[a]["prec"])) for a in library}, flush=True)

    g["_analog_init"](str(PC / "pc_mass.npy"), str(PC / "pc_off.npy"), str(PC / "pc_smiles.npy"))
    g["_AN_STATE"]["deadline"] = float("inf")
    g["_AN_STATE"]["ppm"] = 10.0

    res = dict(t_build_spectra_all=t_bs_all, t_load_library=t_lib, n_test_rows=int(len(test)),
               n_molecules=len(ids), n_spectra_groups=len(spectra),
               library_groups={a: int(len(library[a]["prec"])) for a in library}, stages={})
    for n in (50, 100):
        sub_ids = set(order[:n])
        spectra_n = {m: v for m, v in spectra.items() if m in sub_ids}
        t = time.perf_counter()
        raw = g["library_raw_edges"](spectra_n, library)
        t_edges = time.perf_counter() - t
        anchors, per = anchors_from_raw(g, raw, structures, sub_ids)
        tasks = []
        for mid, (anc, adduct, qprec) in anchors.items():
            sign = -1.00728 if str(adduct).endswith("+") else 1.00728
            tasks.append((mid, float(qprec) + sign, anc))
        print(f"n={n} spectra {len(spectra_n)} raw {len(raw)} anchors {len(anchors)} tasks {len(tasks)} "
              f"edges {round(t_edges, 1)} s", flush=True)
        t = time.perf_counter()
        per_task = []
        rows = 0
        for task in tasks:
            t1 = time.perf_counter()
            mid, cands, n_rows = g["_analog_score_one"](task)
            per_task.append(dict(mid=mid, secs=time.perf_counter() - t1, rows=n_rows, cands=len(cands)))
            rows += n_rows
        t_score = time.perf_counter() - t
        print(f"n={n} score serial {round(t_score, 1)} s rows {rows} median/task "
              f"{np.median([x['secs'] for x in per_task]):.2f} s", flush=True)
        res["stages"][str(n)] = dict(
            n_spectra=len(spectra_n), n_edge_queries=len({e[0] for e in raw}), n_raw_edges=len(raw),
            n_anchors=len(anchors), n_tasks=len(tasks), t_edges=t_edges, t_score_serial=t_score,
            rows_total=rows, rows_median=float(np.median([x["rows"] for x in per_task])) if per_task else 0,
            per_task=per_task)
        (WORK / f"an_time_tasks_{n}.pkl").write_bytes(pickle.dumps(tasks))

    # ---- profile the per-row work on 10 tasks (parse / canon / fp / tanimoto)
    prof = []
    for task in pickle.loads((WORK / "an_time_tasks_50.pkl").read_bytes())[:10]:
        mid, neutral, anchors = task
        Chem, gen = g["_AN_STATE"]["Chem"], g["_AN_STATE"]["gen"]
        from rdkit import DataStructs
        t = time.perf_counter()
        rows = g["_analog_window"](neutral)
        t_win = time.perf_counter() - t
        t_parse = t_canon = t_fp = t_tan = 0.0
        nfp = 0
        fps = []
        for w, smi in anchors:
            m = Chem.MolFromSmiles(str(smi))
            if m is not None:
                Chem.RemoveStereochemistry(m)
                fps.append((float(w), gen.GetFingerprint(m)))
        seen = set()
        for smi in rows:
            t1 = time.perf_counter()
            m = Chem.MolFromSmiles(smi)
            t_parse += time.perf_counter() - t1
            if m is None:
                continue
            t1 = time.perf_counter()
            canon = g["_analog_canon"](m)
            t_canon += time.perf_counter() - t1
            if canon in seen:
                continue
            seen.add(canon)
            t1 = time.perf_counter()
            fp = gen.GetFingerprint(m)
            t_fp += time.perf_counter() - t1
            nfp += 1
            t1 = time.perf_counter()
            for w, afp in fps:
                DataStructs.TanimotoSimilarity(fp, afp)
            t_tan += time.perf_counter() - t1
        prof.append(dict(rows=len(rows), unique=nfp, t_window=t_win, t_parse=t_parse, t_canon=t_canon,
                         t_fp=t_fp, t_tanimoto=t_tan))
    res["profile"] = dict(tasks=len(prof), windows=[p["rows"] for p in prof],
                          unique=[p["unique"] for p in prof],
                          sums={k: round(sum(p[k] for p in prof), 3) for k in
                                ("t_window", "t_parse", "t_canon", "t_fp", "t_tanimoto")},
                          per_row={k: round(sum(p[k] for p in prof) / max(sum(p["rows"] for p in prof), 1) * 1e6, 2)
                                   for k in ("t_parse", "t_canon", "t_fp", "t_tanimoto")})
    print("profile", json.dumps(res["profile"], indent=2), flush=True)

    # ---- cache simulation: same 50 tasks with a per-process dict keyed by raw tier SMILES
    cache = {}
    hits = 0
    rows_seen = 0
    t = time.perf_counter()
    for mid, neutral, anchors in pickle.loads((WORK / "an_time_tasks_50.pkl").read_bytes()):
        fp_list = []
        for w, smi in anchors:
            m = g["_AN_STATE"]["Chem"].MolFromSmiles(str(smi))
            if m is not None:
                g["_AN_STATE"]["Chem"].RemoveStereochemistry(m)
                fp_list.append((float(w), g["_AN_STATE"]["gen"].GetFingerprint(m)))
        best = {}
        for smi in g["_analog_window"](neutral):
            rows_seen += 1
            got = cache.get(smi)
            if got is None:
                m = g["_AN_STATE"]["Chem"].MolFromSmiles(smi)
                if m is None:
                    cache[smi] = None
                    continue
                got = (g["_analog_canon"](m), g["_AN_STATE"]["gen"].GetFingerprint(m))
                cache[smi] = got
            else:
                hits += 1
            if got is None:
                continue
            canon, fp = got
            score = 0.0
            for w, afp in fp_list:
                from rdkit import DataStructs
                v = w * DataStructs.TanimotoSimilarity(fp, afp)
                if v > score:
                    score = v
            if canon not in best or score > best[canon][0]:
                best[canon] = (score, smi)
    t_cache = time.perf_counter() - t
    res["cache"] = dict(rows=rows_seen, unique=len(cache), hits=hits, t_cache=t_cache,
                        t_uncached_50=res["stages"]["50"]["t_score_serial"])
    print("cache", json.dumps(res["cache"], indent=2), flush=True)

    # ---- merge cost: 25 base candidates parsed + canon per molecule (new candidates already parsed)
    from rdkit import Chem
    tier_smiles = g["_analog_window"](float(pd.read_parquet(WORK / "big_depth_population.parquet").mass.iloc[0]))
    sample = tier_smiles[:25]
    t = time.perf_counter()
    for _ in range(100):
        for smi in sample:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                g["_analog_canon"](m)
    t_merge100 = time.perf_counter() - t
    res["merge"] = dict(per_25_candidates=t_merge100 / 100, est_400=4 * t_merge100)
    print("merge per molecule", round(t_merge100 / 100, 4), "s", flush=True)

    res["wall"] = time.perf_counter() - t_all
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("saved", OUT, "wall", round(res["wall"], 1), flush=True)


if __name__ == "__main__":
    main()
