# audits1130 — three public audit notebooks, the tautomer question, and what a511-nist still misses

Sources read in full (markdown + code + outputs):
`ref_notebooks/new1130/pablodiegoo_casmi26-mrr-rank1-asymmetry-and-tautomer-audit/casmi26-mrr-rank1-asymmetry-and-tautomer-audit.ipynb`,
`ref_notebooks/new1130/orel1986_mrr25-recall-ceiling-rank-cliff-slots/mrr25-recall-ceiling-rank-cliff-slots.ipynb`,
`ref_notebooks/new1130/bytetraveller_casmi-2026-where-the-mrr-actually-comes-from/casmi-2026-where-the-mrr-actually-comes-from.ipynb`.
Cross-checked against `ref_notebooks/metric_now/casmi-mean-reciprocal-rank.ipynb` (the scoring module) and
`kaggle/a511-nist/casmi26-a511-nist.ipynb`. Local RDKit is 2026.03.3 — the pinned metric version — so the
canonicalisation experiments below run on the exact scorer build.

## 1. Five-line summaries

**pablodiegoo — MRR rank-1 asymmetry & tautomer audit (Wave 3, CPU).**
1. Sweeps a secondary-signal blend (alpha 0→2.5, signals `neural_score`/`ice`/`gl`) over 120 real labelled
   queries / 3,000 scored candidates (`labelled_candidate_scores.parquet`), each with and without a rank-1 lock;
   reports MRR, top-1 rate, rank-1 demotions/promotions and their net MRR delta.
2. Tie audit per channel (`score_main_only`, `score_prefusion_only`, `score_engine2_only`, `score_pubchem_only`,
   `ice`, `gl`, `score_neural_only`): optimistic-vs-pessimistic MRR under ties, missing-row shares.
3. Tautomer audit: per-library SMILES multiplicity per InChIKey14 in train.parquet, and raw `ik14` vs
   RDKit `TautomerEnumerator` `scorer_key` mismatch across 153,964 natural products (`candidate_joins.parquet`).
4. Pool saturation: formula pools (PubChem tier 105.9M, NP knowledge 154k, LOTUS 150k) and the 400 test
   molecules' LOTUS mass-window hit counts (3/5/10 ppm) bucketed 0 / 1-25 / 26-100 / 101-1000 / >1000.
5. **Notebook was saved with no cell outputs** — every table above is computed but no numbers are shown;
   we reproduce the one number that matters in §2.

**orel1986 — recall ceiling, rank cliff, slots (metric arithmetic, no competition data).**
1. `MRR = r · q` with `r` = recall@25: r is a hard ceiling; measure `r` before tuning rankers; levers swap at `q = r`.
2. Rank cliff: rank 1 pays 3× rank 3 and 25× rank 25; ranks 5-25 span only 0.16 — less than the 2→1 step.
3. Duplicates: matching is by InChIKey14, so `d` copies push the k-th distinct guess to rank `d(k-1)+1`;
   a 5× duplicated list loses ~30-40% of expected MRR in their model (5x5 vs 25 distinct at p=0.35).
4. Their fix: dedupe by InChIKey14 before ranking, always fill 25 slots (a wrong guess is free, an empty
   slot is not), never spend slots on stereoisomers — with a runnable submission linter.
5. Caveat they flag: RDKit default tautomer handling need not match the pinned 2026.03.3 scorer build —
   which is exactly the thing our pipeline has to get right (see §2/§4).

**bytetraveller — where the MRR actually comes from (data-first audit + retrospective, LB 0.510).**
1. Data: 2,539,608 labelled spectra / 11 libraries / 275,810 structures (by InChIKey14); enveda-180 is 45% of
   spectra and 66% of structures; enveda-np-examples (1,184 spectra, 250 structures) is the only
   timsTOF-acquired library like the hidden test.
2. Noise floor: 92% of peaks sit below 1% of the base peak — a 230-peak spectrum is a 14-peak spectrum after
   a 1% floor (medians: 138 raw peaks train / 230 visible test → 14 after floor).
3. Class taxonomy on structure-level CV: class 1 (public spectrum exists) 0.874, community pure-library
   retrieval 0.907; class 2 (structure known, spectrum not) 0.547 — "rank the isomers"; class 3 (novel
   structure) 0.000 by construction — a recall problem no ranker can touch.
4. The 0.231 gap: same pipeline scored 0.490 local CV vs 0.259 public LB — CV guaranteed the truth was in the
   pool, the LB does not; their whole improvement line was candidate-recall work, not ranking.
5. Their LB line 0.259 → 0.480 (public stack) → 0.492 (transductive rerank on the test batch) → 0.509 →
   0.510 (family prior); one rank-1 move ≈ 0.004 on ~125 public molecules; board now 6,255 teams, top 0.569.

## 2. The tautomer audit (the question that matters)

**What the scorer actually does** (`ref_notebooks/metric_now/casmi-mean-reciprocal-rank.ipynb`, read in full):
both the answer and every guess go through the *same* function — parse, `Chem.RemoveStereochemistry`, then
`rdMolStandardize.TautomerEnumerator().Canonicalize` (pinned RDKit 2026.03.3), then `MolToInchiKey(...)[:14]`.
The answer may itself be a comma-separated *set* of accepted SMILES; a guess matches iff its canonical key is
in that set (a heavy-atom-composition gate short-circuits first, and the gate ignores charge so protomers pass).

**Therefore the feared case does not exist.** A candidate list that holds the truth only as a different
tautomer, protomer or stereo form does *not* lose: both sides canonicalise to the same key by construction.
Verified locally on the pinned build:
- protomers: acid/acetate `QTBSBXVTEAMEQO`, amine/ammonium `DZGWFCGJZKJUFP`, glycine/zwitterion
  `DHMQDGOQFOQNFH`, phenol/phenoxide `ISWSIDIOOBJBQZ` — all pairs share the canonical first block;
- in-scope tautomers: keto/enol `YRKCREAYFQTBPV`, amide/imidic acid `DLFVBJFMPXGRIB`,
  2-hydroxypyridine/2-pyridone `UBQKCCHYAOITMY`, nitro/aci-nitro `ZPTVNYMJQHSSEA` — all merged;
- the stereo×tautomer trap: `C=C(C)C1CCC2CCC(=O)C=C2C1` vs the same with one `[C@@H]` canonicalise to
  **different** keys if stereo is *not* stripped first (`UMCVTKGFWFSNGJ` vs `PUSIBJUZNMNGHT`) but to the same
  key after stripping — which is why the scorer strips before canonicalising (it ships a regression test for
  exactly this pair).

**How often does a form's first block differ at all (the raw-vs-canonical rate)?** On 40,000 unique
`normalized_smiles` sampled from `data/train.parquet` (RDKit 2026.03.3, scorer-identical procedure):
- raw InChIKey14 ≠ tautomer-canonical InChIKey14: **381 / 40,000 = 0.95%**;
- canonical keys holding >1 distinct raw key (tautomers the enumerator merges across raw keys):
  **5 / 39,994 = 0.0125%** (~1 in 8,000 structures);
- stored train `inchikey14` == recomputed raw key: 0 mismatches — train's key column is the **raw** key.
This is precisely the quantity pablodiegoo's notebook sets up (`ik14` vs `scorer_key` over 153,964 NPs); their
notebook shipped no outputs, so ~1% is our measured value of their missing table. Implication: standard InChI
already merges most tautomers, so a raw-key pipeline is ~99% aligned with the scorer — but the residual ~1%
is where all tautomer-class damage lives, and it is pipeline-internal, not metric-level:
1. **Stage 7's key disagrees with the scorer.** `_apex_extlib_overlay`'s `_to_k14` (cell 27, L168-177)
   canonicalises **without `RemoveStereochemistry`**. On the stereo-pinned class its key equals the
   scorer's *pre-fix* key (`PUSIBJUZNMNGHT` ≠ `UMCVTKGFWFSNGJ`). Stage 7 runs **after** the Stage 5/6
   metric-exact dedup and its insertion checks (`curr_k14s[0] == match_k14`, `match_k14 in curr_k14s[...]`,
   L469-493) use this key, so a library hit that the scorer considers identical to an existing entry can be
   inserted as a new slot (Tier-2 hedge, L492: `[smis[0], match_smi] + smis[1:]`), pushing every distinct
   candidate below it down one rank.
2. **No metric-identity check after Stage 5/6.** The post-dedup adders are Stage 7 (above), the P5 tail
   (scorer-exact identity, self-asserted `ks.count(k) == 1` — clean), and the VT tier (cell 53, finding 4 —
   its key is not scorer-exact). E180X/NPX/APRIOR/UNIQ/FR only permute.
   HANDOFF's 2026-11-08 audit measured 0 metric-identity duplicates in 300 slots of the *older* nn480 output;
   a511-nist grew new insertion layers since (extlib overlay, VT tier), and nothing re-checks.
3. **The Stage 5/6 top-up fills by string, not by identity** (cell 20, L326-334: `if s and s not in res`).
   When the fill chain runs dry it re-appends leftovers that were skipped *because* their canonical key was
   already listed — a slot with exactly 0 additional scoring value (the scorer breaks at the first matching
   key, so a repeat of a listed key can never be the first hit). orel1986's arithmetic applies: any distinct
   key is weakly better.
4. **The shipped `casmi.chem.score_key` has the same omission — and it is the last writer's key.** The VT tier
   (cell 53, the *final* mutation of `submission.csv`, after E180X) merges single-step derivative candidates
   via `ref_notebooks/dec_vt_core.py`: `tower_keys = [chem.score_key(x) for x in tower]` (L221), channel keys
   `chem.score_key(smis[o])` (L202), and the merge only inserts candidates whose key is not in the tower's
   (L284-285, docstring L279: "Candidates whose metric key is already in the pipeline list are never inserted
   twice"). But `ext/ahmedberatozer__casmi26-v4b-models/code/casmi/chem.py` L203-214 implements `score_key` as
   `MolFromSmiles → TautomerEnumerator.Canonicalize → MolToInchiKey[:14]` **without `RemoveStereochemistry`**,
   although its own docstring claims "exactly like the metric notebook". On the stereo-pinned tautomer class
   its key is the scorer's *pre-fix* key, so the VT tier can insert a derivative the scorer considers already
   listed — a dead slot in the very last write. UNIQ (cell 35 L100) uses the same `chem.score_key` for its
   identity decisions. The team's own checkup (`kaggle/tools/test_final_cells.py` L34-48) was written to count
   exactly this discrepancy (`old score_key differs on N`) against the official canonicalisation on 3,000
   train SMILES, including the regression pair; no saved run output with the count was found in the repo.
5. The task's suggested fix "add the tautomer's key to the list at the next rank" is **pointless under this
   scorer**: the tautomer's canonical key *equals* the already-listed entry's key, so adding it only buys a
   dead slot. The scorer made tautomers free; the remaining work is keeping every pipeline key scorer-exact.

## 3. Does a511-nist already do the fix?

Yes for the classic version, no for the residual:
- **In it:** Stage 6 "Metric-Exact Tautomer InChIKey-14 Dedup" (`ENABLE_K14_DEDUP=True`): `_to_k14` (cell 20,
  L188-200) = scorer-exact (stereo strip → `TautomerEnumerator.Canonicalize` → ik14), seeded by `identity_map()`
  from the frozen pipeline's `metric_key` column; dedupes each 25-list keeping one representative per canonical
  key, refills from sibling frames, neural-ranked outsiders, 15 ppm LOTUS, then leftovers. P5 tail uses the same
  identity (composition + canonical ik14, cell 29 L28-48) and asserts no duplicate identity among inserts.
  The `shuf` measurement cell (HANDOFF L2149) also dedupes by the scorer's canonical key. E180X/NPX/APRIOR use
  **raw** keys, but only raw-vs-raw against train's `inchikey14` (verified identical to recomputed raw keys),
  so they are internally consistent; they feed retrieval/prior tables, not scoring.
  UNIQ mixes raw keys and `casmi.chem.score_key` (finding 4).
- **Not in it:** any metric-identity check *after* the later mutation layers. The true last mutation is the
  VT tier (cell 53), which runs after E180X and everything else; its merge dedupes channel-vs-tower with
  `casmi.chem.score_key`, which is not scorer-exact (finding 4). Stage 7's own key also lacks the stereo
  strip (finding 1). `tautomer_aggregated_planar_voting` (cell 27 L117) — the pooled-voting helper — is
  defined but never called (dead code), so it is not a live risk.

## 4. Ranked changes to `kaggle/a511-nist` (none already present)

### Change 1 — make Stage 7's key scorer-exact (one line; weakly dominant)
**What:** add `Chem.RemoveStereochemistry(mol)` inside `_apex_extlib_overlay`'s `_to_k14` (cell 27, L172-176).
**Why:** stops the extlib overlay from inserting a candidate the scorer considers already listed (stereo-pinned
tautomer class, verified above), and stops it from missing `curr_k14s[0] == match_k14` equalities. Suppressed
insertions were metric-duplicates by construction, and a freed slot can only be refilled by a distinct key —
per-slot the change is weakly dominant; both rank-1 candidates in the affected branch share one scorer key, so
no correct promotion is lost.
**Expected effect:** 0 to +0.004 (most likely 0.000; the stereo-pinned class is rare but real — the scorer
author needed a regression test for it). Risk: ~none. The same one-line omission exists in the shipped
`casmi/chem.py` `score_key` (used by the VT tier and UNIQ); that file is a read-only Kaggle dataset input, so
inside this notebook the fix for those sites is Change 2's end-state dedup (or patch
`casmi.chem.score_key` in cell 53 before `import vt_core` if building a private-dataset variant).

```python
# cell 27, inside _apex_extlib_overlay, replace lines 172-176 (the try block of _to_k14):
      try:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
          Chem.RemoveStereochemistry(mol)                       # <-- added: match the scorer
          _k14_cache[smi] = Chem.MolToInchiKey(_taut_enum.Canonicalize(mol))[:14]
        else:
          _k14_cache[smi] = ''
      except Exception:
        _k14_cache[smi] = ''
```

### Change 2 — final metric-identity dedup + distinct-key refill, appended after the VT cell (cell 53)
**What:** a new truly-last cell (after the VT tier, before the reporting cells): re-dedupe every 25-list by the
scorer identity, keep the earliest occurrence, refill freed slots from the same neural-ranked outsider source
Stage 5/6 uses. Removals shift later candidates up (never demote); refills add distinct keys at the tail only.
**Why:** closes findings 1-4 at the end state regardless of which upstream key was wrong — Stage 7's insertions
(1), the Stage 5/6 string top-up (3), and the VT tier's `score_key` merges (4). orel1986: a repeat of a listed
key is a slot bought for 0; any distinct key is ≥ that.
**Expected effect:** 0 to +0.004. The 11-08 audit found 0/300 duplicates on the older stack, so the honest
point estimate is ≈ 0.000-0.001, but it is an invariant the final file should satisfy by construction — and the
VT tier (added since that audit) is a new post-dedup insertion path whose key is provably not the metric key.
**Risk:** ~none (removal is weakly dominant; refills never touch ranks above the first freed slot).

```python
# ── Stage 9: final metric-identity dedup + distinct-key refill (never reorders rank 1) ──
import os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
_S9_TAUT = rdMolStandardize.TautomerEnumerator()

def _s9_ident(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        k = Chem.MolToInchiKey(_S9_TAUT.Canonicalize(m))[:14]
        return k or None
    except Exception:
        return None

_s9_path = ROOT / 'submission.csv'
_s9 = pd.read_csv(_s9_path, dtype=str, keep_default_na=False)
_s9_path.with_name('submission_pre_s9dedup.csv').write_bytes(_s9_path.read_bytes())
_s9_fill_map = {}
try:
    _s9_of = pd.read_parquet(ROOT / 'outsider_neural_features.parquet')
    _s9_sc = pd.to_numeric(_s9_of.neural_score, errors='coerce')
    _s9_of = _s9_of[_s9_of.neural_ok.astype(bool) & np.isfinite(_s9_sc)].assign(_s=_s9_sc)
    for _m, _g in _s9_of.groupby('molecule_id', sort=False):
        _s9_fill_map[str(_m)] = _g.sort_values('_s', ascending=False, kind='stable').smiles.astype(str).tolist()
except Exception as _e:
    print('[s9dedup] no refill source:', _e)

_s9_out, _s9_dups, _s9_refs = [], 0, 0
for _mid, _smi in zip(_s9.molecule_id.astype(str), _s9.smiles.astype(str)):
    seen, keep = set(), []
    for t in [t for t in _smi.split(';') if t]:
        k = _s9_ident(t)
        if k and k in seen:
            _s9_dups += 1
            continue
        if k:
            seen.add(k)
        keep.append(t)
    for t in _s9_fill_map.get(_mid, []):
        if len(keep) >= 25:
            break
        k = _s9_ident(t)
        if t in keep or k is None or k in seen:
            continue
        seen.add(k)
        keep.append(t)
        _s9_refs += 1
    _s9_out.append(';'.join(keep[:25]))
_s9_df = pd.DataFrame({'molecule_id': _s9.molecule_id, 'smiles': _s9_out})
assert _s9_df.molecule_id.tolist() == _s9.molecule_id.tolist()
assert _s9_df.smiles.str.split(';').map(len).between(1, 25).all()
_tmp = _s9_path.with_name('submission.s9.tmp')
_s9_df.to_csv(_tmp, index=False)
os.replace(_tmp, _s9_path)
print(f'[s9dedup] metric-identity duplicates removed: {_s9_dups}, distinct-key refills: {_s9_refs}')
```

### Change 3 — 1% intensity floor in the Stage 7 extlib cosine (test offline first)
**What:** bytetraveller's measurement (92% of peaks below 1% of base; 230 → 14 peaks) applied to the overlay's
cosine inputs: floor query and reference peaks at 1% of the spectrum's own base-peak intensity before
`calc_cosine`. Today both sides keep everything above 0 (`mask = (m > 0) & (it > 0)`), so the cosine is diluted
by the noise skirt on both sides.
**Why:** the overlay is one of only two rank-1-capable layers (Tier-2 hedge inserts at rank 2; TAU branch at
rank 1); a cosine that keeps 92% noise weights the noise skirt, not the fragment ladder.
**Expected effect:** genuinely uncertain — **±0.004-0.008**, because flooring also shifts the meaning of the
tuned `EXTLIB_TAU=0.80` / `EXTLIB_TIER2_TAU=0.72` thresholds (floored cosines run higher for true matches but
the false-match distribution moves too). Ship only after comparing `apex_extlib_audit.json` hit/promotion
counts and rank-1 changes against the unfloored run on the visible smoke lists; if hit counts inflate at the
same TAU, raise TAU accordingly. This is preprocessing, not a re-ranker, so it is outside the closed list —
but it is the only one of the three that can lose score, hence ranked last.

```python
# cell 27 — query build (L227-228), currently:
    ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
# append after it:
    if ok.any() and it[ok].max() > 0:
        ok &= it >= 0.01 * float(it[ok].max())          # 1% of base peak (bytetraveller floor)
# cell 27 — each reference mask (L287, L321, L368), currently `mask = (mz_p > 0) & (it_p > 0)`;
# append after it, before mz_p/it_p are filtered by mask:
        if mask.any() and it_p[mask].max() > 0:
            mask &= it_p >= 0.01 * float(it_p[mask].max())
```

### Not proposed (already present or closed)
Canonical-tautomer dedupe itself (Stage 6 does it); adding a tautomer's key at the next rank (dead slot under
the scorer, §2.4); rank-1 locking (P5/FR/APRIOR/NPX/E180X all pin rank 1; pablodiegoo's rank1_locked sweep
confirms the design); transductive test-batch rerank (closed: neighbour hook); tautomer-multiplicity voting
correction (the voting helper is dead code; if it is ever revived, fit `lam` per the cell-44 caveat).
