NOTHING

## Defaults rejected

1. **Metric-key dedup/refill of the final 25.** p524 already does this; the exact p524 output has 12 real lists / 300 ranked candidates and **0 official-key duplicate groups**, so there is no wasted metric slot.
2. **Canonicalize every late-stage raw InChIKey.** Nine raw/official mismatches on five lists exist, but replacing the identity changes no consequential late-stage decision.
3. **Treat jitter as an arm.** It is only the mandatory control; no non-jitter arm survived the kill test.

## Measured evidence

Official identity is `MolFromSmiles → RemoveStereochemistry → TautomerEnumerator.Canonicalize → MolToInchiKey[:14]` (RDKit 2026.03.3), as pinned in `analysis/outside/p524_decoded/frozen/fcell_47.py`.

- **NPX:** exact local reproduction matched the observed stage on all **400/400 submission rows** (12 real lists) and **400/400 rank-1s** (the stage changes 9 lists, 1 rank-1). Replacing raw candidate membership with official key/scorer-table membership changed **0 lists, 0 rows, 0 rank-1s**. The sole membership-sensitive top-five case, `m_01e922` rank 5, changes raw `YVFGGOUYIUZARZ` (absent) to official `NXZRPNXVVNELEU` (present), but leader `p_np=0.00648<0.02` and candidate `p_np=0.10948<0.60`; the safety gate cannot fire, and both variants rank it 11.
- **NPF:** **0** family changes on all nine mismatches (`m_06e13d` resolves to `Polyketides` by both raw and scorer key); the stage changes 3 lists, 0 rank-1.
- **E180X:** official versus raw keying, including canonicalized train sets, changed **0 lists, 0 rows, 0 rank-1s, and 0 tier decisions**. Reconstructed sets exactly match the run: 182,941 E180; 95,157 other; 483,364 natural; 182,895 tier A; 66,525 tier B.

## Verdict and change point

The canonicalization arm is a **no-op on every audited consequential decision**, so expected board gain is **0.000** and no arm is retained; consequently the required ≥100-draw, fit-selected, same-grid jitter control is not applicable (and 0.000 is below the known ~+0.003 jitter floor). **No p524 production line should change.** The rejected would-be points are notebook JSON cell 23 (`cell_23.py:92,205,258`, NPX), cell 24 (`cell_24.py:140,147-148`, NPF), and cell 25 (`cell_25.py:62,122-125`, E180X).

Cheap kill test, executed: replay each stage from its exact pre-stage snapshot under raw and official identities and compare full outputs; every identity-sensitive output was equivalent.
