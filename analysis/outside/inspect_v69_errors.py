import json, pandas as pd, numpy as np

# Check if mizeroluckygall is uncompressed V66AG
miz = json.load(open("ref_notebooks/1205/mizeroluckygall_casmi26-group-aware-late-reranking-on-v66ag/casmi26-group-aware-late-reranking-on-v66ag.ipynb", encoding="utf-8"))
print("mizeroluckygall cells:", len(miz["cells"]))
for i, c in enumerate(miz["cells"]):
    s = "".join(c["source"])
    head = [l for l in s.splitlines() if l.strip()][:1]
    print(f"  {i:2d} [{c['cell_type']:4s}] ({len(s):6d}c): {head[0][:90] if head else ''}")

# Inspect v69-fair0..2 detailed error anatomy
dfs = [pd.read_parquet(f"work/out_v69-fair{s}/rank_rows.parquet") for s in [0,1,2]]
df = pd.concat(dfs, ignore_index=True)
print("\n=== v69-fair0..2 combined ===")
print("total mols:", df.mid.nunique(), "total rows:", len(df))
tr = df[df.is_truth == 1]
print("truth final_rank dist:\n", tr.final_rank.value_counts().sort_index().head(15))
print("truth final_rank > 25:", (tr.final_rank > 25).sum(), "truth <= 5:", (tr.final_rank <= 5).sum())

r1 = df[df.final_rank == 1].set_index("mid")
tr_i = tr.set_index("mid")
joined = r1.join(tr_i, lsuffix="_r1", rsuffix="_tr")
errs = joined[joined.is_truth_r1 == 0]
print(f"Rank-1 errors: {len(errs)}/{len(joined)}")
print("  Truth final_rank when wrong:\n", errs.final_rank_tr.value_counts().sort_index().head(10))
print("  Same formula on error:", (errs.formula_r1 == errs.formula_tr).sum(), "/", len(errs))
print("  Where v_rank_tr < v_rank_r1 on error:", (errs.v_rank_tr < errs.v_rank_r1).sum())
print("  Where e_rank_tr < e_rank_r1 on error:", (errs.e_rank_tr < errs.e_rank_r1).sum())
print("  Where gl_tr > gl_r1 on error (non-null):", ((errs.gl_tr > errs.gl_r1) & errs.gl_tr.notna() & errs.gl_r1.notna()).sum(), "/", (errs.gl_tr.notna() & errs.gl_r1.notna()).sum())
print("  Where gl_r1 > gl_tr on error (non-null):", ((errs.gl_r1 > errs.gl_tr) & errs.gl_tr.notna() & errs.gl_r1.notna()).sum())
print("  Where ice_tr > ice_r1 on error (non-null):", ((errs.ice_tr > errs.ice_r1) & errs.ice_tr.notna() & errs.ice_r1.notna()).sum(), "/", (errs.ice_tr.notna() & errs.ice_r1.notna()).sum())

# Check duplicate keys in v69-fair rank_rows
dups = df.groupby(["mid", "key"]).size()
print("Duplicate (mid, key) pairs in v69-fair:", (dups > 1).sum())
