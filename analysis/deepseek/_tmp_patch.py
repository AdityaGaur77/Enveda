p='analysis/deepseek/r8_score_tims.py'
s=open(p).read()
old='''    _W["v10"] = [V10D / "final_v10_fwdfrag.pt", V10D / "best_validation_v10_fwdfrag.pt"]
    _W["v9"] = V9D / "final_v9_fwdfrag.pt"
    _W["v11"] = [(V11D / "best_validation_v11_isomercross.pt", 0.60),
                 (V11D / "final_v11_isomercross.pt", 0.40)]
    _W["cp"] = V7D / "final_crossphys.pt"
    _W["v7g"] = V7G / "v7_g_xinst_final/final_model.pt"'''
new='''    # BEST-VALIDATION ONLY (final checkpoints were refit on all train mols -> leakage on held-out val)
    _W["v10"] = [V10D / "best_validation_v10_fwdfrag.pt"]
    _W["v9"] = V9D / "best_validation_v9_fwdfrag.pt"
    _W["v11"] = [(V11D / "best_validation_v11_isomercross.pt", 1.00)]
    _W["cp"] = V7D / "best_validation_crossphys.pt"
    _W["v7g"] = V7G / "v7_g_xinst_best/final_model.pt"'''
assert old in s, 'not found'
s=s.replace(old,new)
# make spectra configurable
s=s.replace(
'''    sp = pd.read_parquet(WORK / "r5_spectra.parquet")''',
'''    sp = pd.read_parquet(WORK / a.spectra)''')
s=s.replace(
'''    ap.add_argument("--out", default="r5_scores")''',
'''    ap.add_argument("--spectra", default="r5_spectra.parquet")
    ap.add_argument("--out", default="r5_scores")''')
open(p,'w').write(s)
print('ok')
