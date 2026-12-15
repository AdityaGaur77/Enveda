import glob, json, re, os
import pandas as pd
import numpy as np

# 1. Search docs for keywords
kws = ["fiora", "dreams", "msgpt", "in-source", "insource", "frigid", "ms-bart", "molforge", "test-time", "mrr"]
for p in ["HANDOFF.md", "EXPERIMENTS.md", "RESEARCH_MASTER_BRIEF_2026-11-08.md"]:
    if not os.path.exists(p): continue
    txt = open(p, encoding="utf-8", errors="ignore").read().splitlines()
    hits = [(i+1, l[:120]) for i, l in enumerate(txt) if any(k in l.lower() for k in kws[:8])]
    print(f"=== {p}: {len(hits)} hits ===")
    for ln, s in hits[:20]:
        print(f"  L{ln}: {s}")

for d in ["analysis/dreams", "analysis/fiora", "analysis/class3", "analysis/cooccur"]:
    if os.path.exists(d):
        print(f"=== dir {d} ===", os.listdir(d)[:20])

# 2. Check kozykappa beyond-0-524 and mizeroluckygall diffs vs p524
def cell_heads(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]

p524 = cell_heads("kaggle/p524/casmi26-p524.ipynb")
koz = cell_heads("ref_notebooks/1205/kozykappa_casmi26-beyond-0-524-late-stage-rerank-tuning/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb")
miz = cell_heads("ref_notebooks/1205/mizeroluckygall_casmi26-group-aware-late-reranking-on-v66ag/casmi26-group-aware-late-reranking-on-v66ag.ipynb")
print("\n--- kozykappa beyond-0-524 cell 0 ---")
print(koz[0][:1500])
print("\n--- mizeroluckygall cell 0 ---")
print(miz[0][:1500])

# 3. Check v69-fair0..2 contents
for s in [0, 1, 2]:
    df = pd.read_parquet(f"work/out_v69-fair{s}/rank_rows.parquet")
    tr = df[df.is_truth == 1]
    print(f"\n=== v69-fair{s}: mols={df.mid.nunique()}, rows={len(df)}, truth_rows={len(tr)} ===")
    print("  final_rank==1:", (tr.final_rank == 1).sum(), "mrr@25:", (tr[tr.final_rank <= 25].final_rank.rdiv(1.0).sum() / df.mid.nunique()))
    # Check formula of truth vs rank 1
    r1 = df[df.final_rank == 1][["mid", "formula", "key", "is_truth", "fused_score", "gl", "ice", "lib_max"]]
    m = r1.merge(tr[["mid", "formula", "key", "final_rank", "fused_score", "gl", "ice"]], on="mid", suffixes=("_r1", "_tr"))
    errs = m[m.is_truth == 0]
    print(f"  r1 errors: {len(errs)}/{len(m)}, same_formula: {(errs.formula_r1 == errs.formula_tr).sum()}")
