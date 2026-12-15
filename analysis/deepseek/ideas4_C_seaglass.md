IDEA

## Defaults rejected
1. **Add a new scorer for every no-positive / negative-only molecule.** p524 already has `FRAG_GAP` MetFrag-lite when no forward model has scores; `frag_rescore` accepts negative `mode=-1` and `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`; test-only counts cannot prove what remains unscored.
2. **Add cheap bond-cut or diagnostic-ion fragmentation.** `FRAG_GAP` already uses ≤2-bond MetFrag-lite; both shortcuts are dead here.
3. **Switch to H1N1, relabel arbitrary negative spectra, or grow the pool.** H1N1 would add the same proxies but discard spectra; arbitrary relabelling is invalid; pool/library growth is dead. Narrow **N1** instead.

## Idea
Change **kaggle/p524/casmi26-p524.ipynb cell 40, source line 4** (decoded `cell_40.py` line 3): `ICEGL_GL_POLICY = 'AS355'` → `ICEGL_GL_POLICY = 'N1'`. No new scorer. `_fw_gl_items` uses existing `_fw_proxy` on `[M+NH4]+` / `[M-H2O+H]+` to make `[M+H]+` proxies, only when no `[M+H]+` / `[M+Na]+` spectrum exists. ICEBERG input, candidates and λ=.5/.5 stay fixed.

**Evidence measured on data/test.parquet + shipped p524:** 400 molecules / 1,213 spectra; 959 `[M+H]+`, 22 `[M+Na]+`, 4 `[M+NH4]+`, 2 `[M+K]+`, 193 `[M-H]-`, 31 `[M+CH2O2-H]-`, 2 `[M+Cl]-`; 371 molecules already have `[M+H]+`/`[M+Na]+`. **29 lack it: 27 no-positive + 2 `[M+NH4]+`-only; 27 negative-only; no `[M-H2O+H]+`.** `_fw_gl_items`: AS355 has 981 spectra; N1 984, `proxy_mols=2`, `proxy_spectra=3`; H1N1 total would be 962 spectra, not N1's 984; printed `na_dropped=14`, `h_only=11`; no extra proxies here. `_fw_selftest` = `ok`. Smoke `experiment_audit_factorial`: 11 `glacier` + 1 `frag_gap`, processed only. No-positive does **not** imply no other scorer; `library_max`, full `ICE_SCORES`, `GL_SCORES`, `_cands_by_mid`, `FRAG_GAP`, truths are not in test.parquet / smoke outputs.

**Checks.** Not transferable: it names p524 `_fw_proxy`, `_fw_gl_items`, actual `[M+NH4]+`, same-formula `_cands_by_mid`. Not the first generic move: N1 is additive (981→984 measured), unlike add-all / H1N1. Fits here because exactly 2 measured no-HNA `[M+NH4]+`-only molecules (m_8e45f7, m_db2018) can reach `_fw_proxy`; not a claim to cover the residual 27.

**Upper bound.** `A=2/400=.005` is coverage share, not gain. Cell 40 only reorders `_top25`; truths absent from top-25 cannot appear, and ~.39 truths-absent does not enlarge a no-adduct scorer. Conditional full-test ceiling **+.005**: both truths are in top-25 but not rank-1; both molecules enter `_cands_by_mid`; `min_covered=2`; proxies yield finite scores; reorder puts both at rank-1. Conditional ~125-public ceiling **+.004** per one actual public rank-1. **Expected +.0005…+.004; actual can be zero; hidden tighter bound impossible from test.parquet + smoke.**

**Cheap kill + control.** Conversion checks above already passed. Unrun accuracy test: paired p524 AS355 vs N1, identical lists; require `_FW['gl_input']['proxy_mols']` increase (shipped test 0→2; `proxy_spectra` 0→3), then tie-averaged MRR@25 N1 > AS355. Required control: **100 random-jitter draws, same λ grid, fit-selected**; on tie-averaged MRR@25, N1 must beat jitter-selected and AS355.
