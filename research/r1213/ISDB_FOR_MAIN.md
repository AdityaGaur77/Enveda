# ISDB_FOR_MAIN (round 8, 2026-12-11): one ISDB-LOTUS board probe = ISV, a capped rank-1 vote. Candidate source = dead.

## Decision
**Rank-1 swap vote (r2b gate style). NOT a new candidate source.**

- **Candidate source is dead by reach.** ISDB-LOTUS v5 has 150,455 structures. 99.5% are already in our pools: v2 pool 131,097, COCONUT-26 132,104, LOTUS counts 145,439, in none of them only 765. The ±10 ppm ISDB window on test masses holds a median of 3 structures. So ISDB can only re-order what we already have. A "deep insert at rank 2" rule (INS2) is flat on the bench: at most +0.8 units, with many breaks at loose gates.
- **Rank-1 vote: the honest mechanism.** The pure-spectrum version is flat: leader AND challenger both in ISDB, best CFM-ID cosine wins (VOTE). Every gate gives -0.6..+1.6 units at ≤ 24 fires, inside the null. The version that fires lets a leader with NO ISDB spectrum lose to a covered same-formula challenger with cosine ≥ 0.3 (VOTEU). That version is a LOTUS-membership flip: the same rule with no cosine at all (MEMB) gives as much gain. The cosine only raises precision per fire.

| rule (195 leak-free timsTOF NP lists, base = neural z-sum, top-1 89) | fires | fix / hurt | MRR units | halves |
|---|---|---|---|---|
| VOTE C.5 D.05 (both covered, pure spectrum) | 6 | 3 / 1 | +1.55 | +1.05 / +0.5 (null p95 0.59, 1 cell of 9) |
| VOTEU C.3 D.1 | 36 | 18 / 5 | +9.1 | +5.1 / +4.0 |
| MEMB (no cosine, same lists) | 62 | 25 / 11 | +9.0 | |
| **ISV = VOTEU + near-tie DZ 1.0 (the cell)** | 32 | 16 / 3 | +8.95 | +4.5 / +4.5 |
| MEMB + DZ 1.0 | 48 | 21 / 2 | +11.2 | |
| **ISV, cap 15 by cosine** | 15 | 5 / 0 (rank-1 net +5) | | |

**Why it is still worth one slot:**
- The bench (np-examples, "deliberately common") makes membership look good: truth in ISDB 80% vs candidates 41%.
- The board punished membership before (LOTUS/NPAtlas flags -0.010, popularity -0.064). Those were GLOBAL priors on every list.
- ISV is different. It swaps rank 1 only on ≤ 15 lists, only for a same-formula rank 2-5 challenger, only when that challenger is a neural near-tie AND has a real in-silico spectrum match (cos ≥ 0.3). Lists that r2b changed and library-matched lists are skipped.
- That is the cleanest board test of the one thing DragonDu added (0.546 = public stack + ISDB + small rerankers).

**Expected board delta:** bounded. Public share ~1/3, so ~5 public fires; one flip ≈ ±0.004.
- Bench precision (cap 15: 5 fix / 0 hurt, rest neutral): about +0.004..+0.008.
- If the hidden set punishes membership as before: about -0.004..-0.008.
- Both directions are readable on the board.

## The cell
- **File:** `research/r1213/isdb_cell.py` (13 KB). It is generated from `isdb_core.py` (pack, cosine, window) + `isdb_rule.py` (rule). Edit those two, then rebuild with the 6-line snippet in this log's history, or just edit isdb_cell.py.
- **Where:** a NEW cell in a copy of `kaggle/p531r2b` (main does this; I did not touch kaggle/). Put it right AFTER cell 41 (neural rank-1 swap) and BEFORE cell 42 (v66ag proof).
- **Inputs, all already in the session:**
  - `/kaggle/working/submission.csv` (final lists after r2b).
  - `COMP/test.parquet` (hidden spectra in the rerun).
  - `_C2_E160_STATE` (V10/V9/CP/V11 per list).
  - The r2b helpers `_c2_chem`, `_c2_z`, `_c2_libmax`, `_c2_lists`, `_C2_NEURAL`, `_C2_BAD`, and the globals `IS_RERUN`, `NB_T0`.
  - `submission_pre_c2probe.csv`, used to skip lists that r2b changed.
- **Knobs:** ISV_K 5, ISV_C 0.30, ISV_DZ 1.0, ISV_CAP 15, ISV_LIB_GUARD 0.825, ISV_START_MAX_H 8.85. Set ISV_ON False to turn it off.
- **Kaggle dataset it needs:** a NEW private dataset, suggested name `ditygr/casmi26-isdb-lotus-pack`.
  - Upload the 3 files in `research/r1213/pack/`: isdb_meta.parquet 8.2 MB, isdb_spec_pos.npz 18.4 MB, isdb_spec_neg.npz 18.2 MB. Total 45 MB, flat, no zip inside.
  - Build them with `python research/r1213/isdb_pack.py`. It reads the 1.6 GB MGFs. It keeps the top 40 peaks per spectrum and drops the precursor peak.
  - Add it to `dataset_sources`. The cell finds the files at ISV_PACK or by glob `/kaggle/input/**/isdb_meta.parquet`, so the mount path does not matter.
  - Licence CC BY 4.0 (Zenodo 14887271). Add ISDB-LOTUS v5 to the team disclosure post (765398) before the final pick.
- **Runtime:** CPU only. No GPU and no model. Pack load ~3 s, ~400 lists × ≤5 cosines + RDKit keys < 1 min. Local test: 199 lists in seconds.
- **Fail-safe (rerun):** submission.csv stays byte-identical if any of these happens:
  - ISV_ON is False.
  - Session > 8.85 h.
  - The pack is missing.
  - The e160 state is missing.
  - Any exception.
  - No fire.
  - On a write it saves `submission_pre_isv.csv` and checks the multiset of every row. It writes through a temp file + os.replace.
- **Commit-run check** (placeholder lists, so a dry run):
  - The log must show `[isv] commit dry run ok (submission.csv unchanged): would fire 0 | no molecule fired | {...} | pack {'structures': 150455, 'pos': 149141, 'neg': 148802}`.
  - A missing dataset RAISES in the commit, so a bad attach fails before you submit.
  - Files to look at: `isdb_audit.json`, `isdb_dryrun.csv`.
  - In the rerun, read `[isv] swap written: fires N` and one `[isv] {...}` line per fire (mid, lead, chal, rank, cos, dz).
- **Local test (passed):** `python research/r1213/isdb_cell_test.py`.
  - It runs the real cell with p531r2b cell 41's helpers on the 195 bench lists.
  - Rerun: 32 fires / 16 fix / 3 hurt / +8.95, which equals the bench.
  - Commit: dry run, byte-identical.
  - Missing pack in a rerun: byte-identical.

## Files (all research/r1213/)
- isdb_pack.py, pack/ (the 45 MB dataset).
- isdb_core.py, isdb_rule.py, isdb_cell.py (the cell), isdb_cell_test.py (+ isdb_cell_test.json).
- isdb_bench.py / .json (VOTE / VOTEU / INS2 with permutation null + halves), isdb_memb.py / .json (membership control), isdb_gate.py / .json (near-tie gate).
- isdb_reach.py / .json: visible-test reach. Not usable: commit lists are the "CO;CCO" placeholder, so fires = 0 there by design.

## Caveats
- No offline set prices membership on the hidden set. Only the board can. That is why this is a capped probe and not a stack change.
- Main decides; it must not be read as a GO.
- No upload, push or submit. kaggle/ untouched.
