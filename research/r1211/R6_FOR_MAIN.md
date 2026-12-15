# R6_FOR_MAIN — Graphify chat, round 6 (12-10 ~19Z)

Two tasks from main: (1) a related-molecule bench and 1-2 rank-1 rules that use links; (2) forum + new notebooks.
Result: ONE GO for a board probe, **NETSWAP** (cell ready). Forum: nothing new above 0.535.

## 1. The bench (non-example, with real links)

- Lists: the 1,236 NON-example isobench queries (gnps, riken, mona, msdial, massbank). Same-formula candidates incl.
  truth, ordered by z(glacier_ft2)+z(metfrag)+0.25 z(pop) (stand-in order; rank 1 right 668, rank 2 right 141).
- Links: the N1C edge rule exactly as cell_15 (same adduct, modified cosine >= TAU, >= 6 matched peaks, spectra
  prepared like N1C) on the queries' own train spectra. 1,058 links >= 0.5; 385 >= 0.6; 275 lists have a neighbour
  with a mass shift > 0.5 Da. Script: research/r1211/r6/net_iso.py.
- Then the N1C soft rerank itself (LAM .35, TAU .6) is applied, so every rule below is priced ON TOP of N1C.
  (N1C alone on this bench: +3.0 units, 9 rank-1 changes. That agrees with the board's -0.010 for n1.)
- Controls: shuffled links (each linked list gets random partners with a shared adduct and the same > 0.5 Da
  condition, 200 draws) and jitter (same fire count, random lists, 2000 draws). Halves = md5(mid) mod 2.

## 2. Rules priced (research/r1211/r6/der.py, der2.py; json in research/r1211/r6/)

Molecule A, linked molecule B, b1 = B's current rank 1. Only links with a precursor shift > 0.5 Da (an edit, not an
isomer).

- **DER (new):** swap A's ranks 1<->2 if b1 and A's rank 2 differ by an additive edit (the lighter one is an exact
  substructure of the heavier one: +O, +CH2, +sugar, +acyl ...) and A's rank 1 does not. This uses chemistry,
  not similarity: a glycoside and its aglycone often have Tanimoto < 0.5.
- **SIM:** swap if Tanimoto(rank 2, b1) >= 0.6 and > Tanimoto(rank 1, b1) + 0.2. This is SIB-T's test. Main parked
  SIB-T because on the example bench 4 of its 6 fires were SIB fires. Here, on non-example lists with no example
  references, it stands on its own.
- **DER-J (joint pair decoding):** NO-GO, 5 fixes / 4 breaks.

After N1C, TAU 0.6:

| rule | fires | rescues / breaks | gain units | shuffled-link p95 | jitter p95 | halves |
|---|---|---|---|---|---|---|
| DER | 5 | 3 / 0 | +1.5 | +0.5 | +0.5 | 0.0 / +1.5 |
| SIM | 11 | 6 / 1 | +2.5 | 0.0 | -0.5 | +1.5 / +1.0 |
| **NETSWAP = DER or SIM** | **14** | **8 / 1** | **+3.5** | **+0.5** | **-1.0** | **+1.5 / +2.0** |

TAU 0.7: NETSWAP 8 fires 6/1, +2.5 (shuffled p95 +0.5), halves +1.0 / +1.5. Before N1C (TAU .6): DER 8 fires 5/0,
SIM 14 fires 8/1.

Reading: the base rate here is 668 right leaders to 141 right rank 2s (about 5 to 1). Among NETSWAP fires it is 1 to 8.
The links carry real signal that N1C's soft blend (LAM .35) leaves on the table at ranks 1/2.

## 3. The probe: p531net = p531r2b + research/r1211/net_cell.py as the LAST cell

- One change: add the cell after cell 41. Knobs: NET_TAU .60, NET_CAP 30, NET_LIB .825.
- It skips lists with library_max >= .825, and lists whose rank 1 cell 41 already changed (read from
  submission_pre_c2probe.csv), so it never undoes r2b. It decides from the lists as they stand before the cell.
- Inputs: COMP/test.parquet and frozen_candidate_evidence.parquet only. No new dataset. CPU. The pair loop is the
  N1C loop (~O(n^2) on 400 molecules), plus a substructure check per fire candidate.
- Error: submission.csv is left unchanged (it raises in a commit run).
- Parity: on the bench, in a temp work dir with a fake test.parquet built from the same spectra, the cell fired on
  exactly the 17 lists der.py's union picks (pre-N1C order). Commit lists (12 enveda-180 molecules) will likely show
  0-2 links: that says nothing about the hidden run.
- Hidden fire estimate: on the bench 5% of linked lists fire. Molecules from one extract are linked more often
  than random library molecules, so expect roughly 5-20 hidden fires, about 2-6 of them public.
- Stacks with r2d/r2w/sib: they decide on neural votes or example twins; NETSWAP decides on links and runs after them.

Risk: the bench order is a stand-in, not the pipeline. On the real lists, N1C, VT and e160 KEEP1 already ran, so part
of this signal may already be used. The post-N1C pricing covers the N1C part only.

## 4. Forum and new notebooks (12-08 .. 12-10), scraped to research/scrape/web/1211/

- Nothing public above 0.532 (cosmorin). The kernel list has no notebook created after 12-10 06Z except
  abhirupdas10 "LB 0.531 Score Notebook" (a copy).
- New topics: cosmorin "Running Kaggle with AI agents" (workflow only), cosmorin 0.532 recipe (known: neon17 ranks
  2-25), Mohammed "Your CV is lying to you" (a leakage warning, the same lesson as our TC/SIB findings), Edwin
  "Alphafill" dataset develuse/casmi26-alphafill-2d (3 MB of ion hypotheses / "seven frames" from a rank-1165 user;
  not downloaded), disclosure posts (no method content), and Shehab (rank 2) on the disclosure posts.
- Nothing to act on.

## 5. Do not redo

DER-J (joint decoding) NO-GO. Formula-ledger idea dropped: leaders' formula is right in 190/195 v69 lists, so the
formula is not where the errors are.

## 6. Added checks (~19:30Z)

Order robustness (the real pipeline order is unknown, so NETSWAP is re-priced under 3 stand-in orders, after N1C, TAU .6):

| order | rank 1 / rank 2 right | NETSWAP fires | rescues / breaks | gain | shuffled p95 | halves |
|---|---|---|---|---|---|---|
| glacier+metfrag+pop (main) | 672 / 142 | 14 | 8 / 1 | +3.5 | +0.5 | +1.5 / +2.0 |
| glacier_ft2 only | 626 / 163 | 14 | 6 / 2 | +2.0 | +0.5 | +2.0 / 0.0 |
| metfrag only | 392 / 158 | 15 | 9 / 1 | +4.0 | +0.5 | +2.0 / +2.0 |

Positive and above the shuffled-link control under every order. The weakest order (GLACIER) still nets +2.0.

DER-deep (research/r1211/r6/der3.py): promote the only edit partner from ranks 3-10. To rank 1: 2 fixes / 8 breaks
(-0.72). To rank 2: +0.28, at the shuffled p95 (+0.19). NO-GO, same lesson as the rank-3 neural swap.
