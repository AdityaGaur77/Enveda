"""SIM premise probe: pool the three locally available SIM shards (348 labelled molecules),
build the N-1c cell-14 graph, and check the quantity that decides TASK_SERIES:

  does a modified-cosine neighbour's *pipeline top-1* scaffold equal the query's truth scaffold?
  (and, for reference, do two neighbours' truths share a scaffold at all)

Labelled: work/budget/sim_truth.parquet (truth SMILES). Pipeline top-1: work/budget/sim_rank_rows.parquet
final_rank == 1. Writes work/series_sim_graph.json.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
_SRC = (WORK / "series_cells" / "c14.py").read_text(encoding="utf-8").split("# ---- notebook entry")[0]
c14 = {}
exec(compile(_SRC, "c14_prefix", "exec"), c14)
build_spectra = c14["build_spectra"]
build_graph = c14["build_graph"]


def scaffolds(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None, None
    try:
        m = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        m = None
    try:
        base = MurckoScaffold.GetScaffoldForMol(mol)
        g = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(base))
    except Exception:
        g = None
    return m, g


def main():
    t0 = time.time()
    frames = []
    for k in range(3):
        d = pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet")
        d["molecule_id"] = d.molecule_id.astype(str)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["_n035_id"] = df.molecule_id
    print("pooled rows", len(df), "molecules", df.molecule_id.nunique(), flush=True)
    spec = build_spectra(df, set(df.molecule_id))
    print("with spectra", len(spec), flush=True)
    g = build_graph(spec)
    nodes = sorted(spec)
    deg = [len(g.get(m, [])) for m in nodes]
    edges = [[a, b, float(w)] for a in g for b, w in g[a] if a < b]
    print(f"molecules={len(nodes)} with_edge={sum(d > 0 for d in deg)} edges={len(edges)} "
          f"max_deg={max(deg) if deg else 0} wall={round(time.time() - t0, 1)}s", flush=True)

    truth = pd.read_parquet(WORK / "budget/sim_truth.parquet")
    truth["mid"] = truth.mid.astype(str)
    tsmi = dict(zip(truth.mid, truth.smiles))
    tscaf = {m: scaffolds(s) for m, s in tsmi.items()}

    rows = pd.read_parquet(WORK / "budget/sim_rank_rows.parquet")
    rows["mid"] = rows.mid.astype(str)
    top1 = rows[rows.final_rank == 1].drop_duplicates("mid")
    t1smi = dict(zip(top1.mid, top1.smiles))
    t1scaf = {m: scaffolds(s) for m, s in t1smi.items()}
    t1score = dict(zip(top1.mid, top1.fused_score))

    er = []
    for a, b, w in edges:
        sa, sb = tscaf.get(a), tscaf.get(b)
        na = t1scaf.get(a)
        if not sa or not sb or not na:
            continue
        er.append(dict(a=a, b=b, cos=w,
                       same_m=bool(sa[0] and sa[0] == sb[0]),
                       same_g=bool(sa[1] and sa[1] == sb[1]),
                       nbr_top1_m_hits_b=bool(na[0] and na[0] == sb[0]),
                       nbr_top1_g_hits_b=bool(na[1] and na[1] == sb[1])))
    ed = pd.DataFrame(er)
    print("edges with labels", len(ed))
    stats = {}
    if len(ed):
        stats = dict(edges=len(ed), same_murcko=float(ed.same_m.mean()),
                     same_generic=float(ed.same_g.mean()),
                     nbr_top1_murcko_hits=float(ed.nbr_top1_m_hits_b.mean()),
                     nbr_top1_generic_hits=float(ed.nbr_top1_g_hits_b.mean()))
        print(stats)

    lab = [m for m in nodes if m in tscaf and tscaf[m][0]]
    own_m = [t1scaf[m][0] == tscaf[m][0] for m in lab if t1scaf.get(m, (None, None))[0]]
    own_g = [t1scaf[m][1] == tscaf[m][1] for m in lab if t1scaf.get(m, (None, None))[1]]
    out = dict(molecules=len(nodes), with_edge=sum(d > 0 for d in deg), edges=len(edges),
               max_deg=max(deg) if deg else 0,
               degree_hist={str(k): int(v) for k, v in sorted(Counter(deg).items())},
               labelled_edges=stats,
               own_top1_murcko_acc=float(np.mean(own_m)) if own_m else None,
               own_top1_generic_acc=float(np.mean(own_g)) if own_g else None,
               n_labelled=int(len(lab)),
               edges_detail=ed.to_dict("records"),
               wall_secs=round(time.time() - t0, 1))
    print("own top-1 scaffold accuracy on the pooled SIM:", out["own_top1_murcko_acc"],
          out["own_top1_generic_acc"], "n", out["n_labelled"])
    (WORK / "series_sim_graph.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / "series_sim_graph.json")


if __name__ == "__main__":
    main()
