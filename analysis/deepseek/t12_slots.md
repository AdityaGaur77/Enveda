NO-GO

## Defaults rejected

1. **Add raw-InChIKey dedup to the existing Stage 5/6 cell.** Rejected: that cell already dedups, raw IK14 is not quite the scorer identity, and later ExtLib/VT writes would bypass the fix.
2. **Collapse every similar SMILES or stereoisomer pair.** Rejected: only a repeated official `(IK14, heavy-atom composition)` identity is a provably dead slot. A similarity cutoff would delete distinct answers.
3. **Pad short lists with arbitrary LOTUS/neural candidates and call it free recall.** Rejected: r5 has neither the production fill chain nor those outsiders. That would be an unpriced tail-fill probe, not the requested bookkeeping audit.

Checks: the retained final-cell choice is specific to p531r2w's last-writer path, not a generic reranker. The obvious Stage 5/6 edit is too early; cell 42 is the only point after STRAT and the r2w swaps. The full scored-pool arm fits this bench because its 1000-deep row replaces its 300-deep row exactly as in `n1_leakfree.md`.

## Count on the 116 r5-clean lists

Universe and order are the N1 primary proxy: `r5_clean150.parquet ∩ research/r1213/ft/hold_keys.txt`, stable descending `z(san)`, with the 1000-deep score row replacing the 300-deep row. These are explicit top-25 lists, not tie-averaged score ranks. Identity was recomputed under RDKit 2026.03.3 with the frozen scorer's parse → `RemoveStereochemistry` → tautomer canonicalization → IK14 rule.

| defect | lists | groups | excess/missing slots |
|---|---:|---:|---:|
| fewer than 25 candidates | **21 / 116** | — | **275 missing** |
| invalid SMILES | **0** | 0 | **0** |
| exact repeated SMILES | 0 | 0 | 0 |
| duplicate raw InChIKey-14 | 0 | 0 | 0 |
| duplicate stored r5 `skey` | 0 | 0 | 0 |
| duplicate official metric IK14 | **0** | **0** | **0** |
| tautomer/stereo/alternate-string twins sharing official IK14 | **0** | **0** | **0** |
| rank 1 participating in a metric duplicate | 0 | 0 | 0 |

There are 2,625 listed candidates: 95 full lists and 21 short lists. Short-list sizes range from 2 to 24. Their full scored pools contain no additional valid official identity, so the measured fill arm leaves all 21 short and all 275 slots unfilled. There are no duplicate/invalid slots to reclaim.

Two qualifications matter:

- **The zero invalid/stored-duplicate counts are partly built into r5.** `r5_rebuild.py:28-32` and `r5_rebuild2.py:45-46` drop duplicate `(qk, skey)` rows and require a 14-character key before neural scoring. Thus r5 cannot expose the production fallback's reintroduced raw duplicates or malformed strings. Official-key collisions were still possible and were independently checked: none occurred.
- **The 21 short lists are proxy-pool exhaustion, not observed p531r2w output failures.** Shipped post-STRAT lists, sibling snapshots, LOTUS fills, and the 20-neural-outsider table are absent. The data cannot say whether production would fill these slots.

As a key-parity check, official IK14 differed from the legacy stored `skey` on 25/2,625 top-25 rows and 92/38,722 full-pool rows; 5/116 query truth keys also differed. None of those mismatches produced a within-list identity collision. The measured fix is zero under official full identity, official IK14-only matching, and the legacy stored-key convention.

## Price of final dedup + fill

The arm streams each full sanpier-ordered pool, keeps the first valid instance of each official metric identity, discards invalid rows, and stops at 25. It never reranks surviving distinct candidates. On this data it is an **exact no-op**, not merely a neutral MRR change.

| measure | result |
|---|---:|
| baseline official MRR@25 | 0.077446354 |
| fixed official MRR@25 | 0.077446354 |
| delta MRR@25 | **0.000000000** |
| delta units over 116 lists | **0.000000** |
| 20,000-draw paired bootstrap 95% CI | **[0, 0]** |
| improve / hurt / neutral | **0 / 0 / 116** |
| md5 fit / test sizes | 56 / 60 |
| fit / test delta units | **0.000000 / 0.000000** |
| legacy-stored-key delta units | **0.000000** |

The required random-score-jitter control used 300 draws and lambda grid `{0, .05, .1, .2, .5, 1}`. Each draw generated one standardized noise vector per list, selected lambda on the md5-fit half, and evaluated explicit top-25 MRR on the held-out test half without hygiene. Test-half delta was mean **−0.005166**, p95 **+0.008638**, maximum **+0.028192**. The fix's test delta is zero, so it does **not** beat the control. The stored-key baseline MRR is 0.068825664 and its complete truth-rank distribution matches `n1_leakfree_san.json`; this reconciles the proxy without changing the zero result.

## Notebook audit: real holes, no measured reach

The static code explains why a final guard would be reasonable hygiene but does not supply evidence for a board probe:

- Cell 14 (`Stage 5/6`, decoded source lines 271-335) already performs K14 dedup and fill. Its first two loops append when `not k`, so invalid SMILES can survive; its final leftover loop at lines 326-334 appends strings without checking identity and can reintroduce duplicates.
- Cell 18's ExtLib `_to_k14` (decoded lines 168-177) canonicalizes a tautomer **without first removing stereochemistry**. VT's merge in `ref_notebooks/dec_vt_core.py:202,221,284` similarly uses `casmi.chem.score_key`, which omits that step. Both run after cell 14 and can therefore insert a scorer-equivalent twin.
- Cell 41 only permutes the existing multiset. Cell 42 checks molecule IDs and `<=25`; it never checks SMILES validity or metric uniqueness.

This is **not** a claim that the hidden p531r2w output is clean. It is a measurement that the sanctioned leak-free proxy has no reclaimable duplicate/invalid slot and no deeper candidate for its short pools.

## One exact change priced and rejected for this round

**Change:** prepend `analysis/deepseek/t12_slots_cell42_patch.py` verbatim to notebook **cell 42**, before the existing proof block. It performs final official-identity compaction, then fills from `submission_CUSTOM.csv`, `submission_V2.csv`, and score-sorted `outsider_neural_features.parquet`; it never uses the duplicate-reintroducing leftover fallback. The operative code is:

```python
# Complete runnable snippet: analysis/deepseek/t12_slots_cell42_patch.py
# After _t12_identity() and the three fill sources have been loaded:
_t12_new = []
for _m, _text in zip(_t12_sub.molecule_id, _t12_sub.smiles):
    _m = str(_m)
    _current = [s for s in str(_text).split(';') if s]
    _streams = [_current, _t12_custom.get(_m, []),
                _t12_v2.get(_m, []), _t12_outsiders.get(_m, [])]
    _out, _seen = [], set()
    for _stream in _streams:
        for _s in _stream:
            _ident = _t12_identity(_s)  # frozen (IK14, heavy-atom composition)
            if _ident is None or _ident in _seen:
                continue
            _seen.add(_ident)
            _out.append(_s)
            if len(_out) == 25:
                break
        if len(_out) == 25:
            break
    assert _out and len(_seen) == len(_out)
    _t12_new.append(';'.join(_out))
if _t12_new != _t12_sub.smiles.tolist():
    _t12_tmp = ROOT / 'submission.t12slots.tmp'
    _t12_sub.assign(smiles=_t12_new).to_csv(_t12_tmp, index=False)
    _t12_os.replace(_t12_tmp, _t12_path)
```

The referenced snippet also contains all imports, the exact frozen identity function, fill-file loading, validity assertions, and atomic replacement; its syntax was checked. No notebook file was edited.

**Price:** 0.000000 MRR, 0 units, both halves zero, no control pass. Sibling/LOTUS/production-outsider sources outside the r5 pool remain unpriced, so no positive hidden-set gain can be claimed.

**Risk:** implementation and runtime risk near the 9-hour limit, plus false reassurance from a structurally prefiltered bench. Correct official-identity compaction plus append-only fill cannot demote an existing truth, but that safety does not create upside. Do not spend a board slot on it; treat it only as optional hygiene if the notebook is opened for another reason.

## Reproduction

```text
python -B -X utf8 analysis/deepseek/t12_slots_audit.py --draws 300 --bootstrap 20000
python -B -X utf8 analysis/deepseek/t12_slots_validate.py
```

Raw outputs: `analysis/deepseek/work/t12_slots_audit.json`, `t12_slots_audit.txt`, and `t12_slots_validation.json`. Notebook extraction/decoding helpers are `t12_slots_inspect.py` and `t12_slots_decode.py`. No push, submission, Kaggle write, or file outside `analysis/deepseek/` was made.
