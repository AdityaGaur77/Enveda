# Outside Research Report: CASMI26 (0.524 to 0.535+)

## Defaults rejected

1. **Late rerankers or weight tweaks on top-25.** Saturated (`217` LB arms maxed at `+0.006`). In `p524`, `STRAT` gained `+0.003` by undoing `formula_consensus`, `AN2`, and `ICE+GL` on the `270/400` `weak` molecules (`library_max < 0.825`, positive-only, external library kept rank 1).
2. **One-shot de novo decoding (`DiffMS`, `MADGEN`, `p492-frigid`).** `DiffMS` needs ~15 h (`2.3%` MSG); `MADGEN` gets `1.3%`. `p492-frigid-probe` scored `0.000` because it drew one 64-sample batch from `mist_ft_best.pt` (`0.594` FP Tanimoto on `enveda-np-examples`) and ranked by noisy FP similarity instead of forward-spectrum match.
3. **CE intensity decay, cross-molecule in-source pairs, or `an_key` duplicates.** Measured locally: `log10(BPI60/BPI20)` across `6,000` same-formula `enveda-180` isomers gave `48.1%` pairwise accuracy; `71` `H2O`-delta (`+18.0106 Da`) `[M+H]+` pairs in `test.parquet` had `0/71` with cosine/shifted-cosine `>= 0.40`; `an_key` (`stereo_first != taut_first`) was `0/251` on `enveda-np-examples` and `0/400` duplicate slots in `p487_out`.

## What `p524` ignores

Inside `p524`, `VT` (`strat='notrestpos'`) and the late stages (`STRAT` reverts `AN2` and `ICE+GL`) are **off on all 270 `weak` molecules**, and no public cell ever promotes a generated candidate to **rank 1** (`0.440 / 0.478 = 92%` of score mass). Meanwhile `ICEBERG` and `GLACIER` ignore `[M-H]-` (`124/400` test molecules: `27` neg-only, `97` dual-mode), and `V66AG`'s `analog_ranker3.txt` was trained on only `853` rows.

CASMI 2016/2017/2022 winners (`CSI:IOKR`, `MS-FINDER`, `SIRIUS`/`CANOPUS`, `MIST-CF`) used fragmentation-tree / forward verification and substructure retrieval; Kaggle `0.535–0.573` teams combine `DreaMS` + graph embeddings + `lambdarank` over COCONUT/PubChem rather than permuting frozen `V66AG` top-25 lists.

## Ranked ideas (differ in kind, rank-1 capable)

| Rank | Idea | Mechanism & Evidence | Assets / Compute | Risk |
|---:|---|---|---|---|
| **1** | **Retrained 2-step Analog+VT + Forward Rank-1 Gate on `weak`** | Retrain `analog_ranker3` (`853`→`100k+` leak-free timsTOF/NP pairs) + 2-step edits (`100%` reach on `enveda-225` vs `96%`) and unlock `VT` on `weak`. Promote to rank 1 when `ICE+GL` and `v80` beat rank 1 (`v69-fair` `n=234`: `gl_2>gl_1 & v_rank_2<v_rank_1` `36W/2L`, `+0.0726`; `32` MSG-free: `v_rank_2==1 & gl_2>gl_1` `6W/1L`, `+0.0781`). | `train.parquet` + `p524` `ICE+GL`/`v80`. **T4** (~25m). **2–3d**. | `GLACIER` false swaps on unseen NPs. |
| **2** | **Closed-Loop NP De Novo (`FRIGID`/`MS-BART` + `ICE+GL`)** | Run on `~80–120` `weak` molecules with `max(ice,gl)<0.35`. Seed `FRIGID` (`DLM_plain.pt`, `26.7%` top-1 on `enveda-np`) / `MS-BART` (`47.6%` from clean FP) with consensus FP (`FPNet+v80+analog`), enforce NP-likeness & top-3 formulas, then run **2–3 `ICE+GL`-guided SAFE/BRICS rounds** (skipped by `p492-frigid`; lifts FRIGID `6%→14%` NPLIB1). | `coleygroup/FRIGID` (Zenodo `23543494`), `OpenDFM/MS-BART` (Figshare `30393544`), `ICE+GL`. **T4** (~1.5–2h). **4d**. | Formula errors `>500 Da` (`51%`); T4 cap. |
| **3** | **Contrastive `DreaMS ↔ GNN` Tier Retriever** | `big_depth` showed PubChem truths sit at median rank `622/14,034` under `V66AG`. Train a bi-encoder (`DreaMS` ↔ `DMPNN`/multi-FP) on `train.parquet` + `MassSpecGym` to re-score `±10 ppm` PubChem/COCONUT/VT windows in ms. | `pluskal-lab/DreaMS`, `train.parquet`, `ext/` pools. **Off-Kaggle GPU** train, T4 infer. **6d+**. | 9-day deadline; `nn2`-style overfitting. |
| **4** | **`FIORA` Fine-Tuned on `185k` timsTOF `[M-H]-`** | Zero-shot `FIORA` lifted neg-only `FP` `0.505→0.523`. Fine-tune `BAMeScience/fiora` (MIT) on `train.parquet` timsTOF `[M-H]-` + `[M+H]+` for forward MS/MS scoring on `27` neg-only and `97` dual-mode molecules. | `BAMeScience/fiora`, `train.parquet`. **Off-Kaggle GPU** train, fast T4 infer. **2–3d**. | Ceiling (`31%` neg; `97` dual-mode run pos `ICE+GL`). |

## Likelihood of +0.011

**Reaching +0.011 (0.535) from one patch on `p524` by 2026-12-14 is unlikely (<25%).** On ~125 public molecules, `+0.011` needs ~3 net rank-2→1 flips or ~1.5 net absent→rank-1 recoveries. `p524` defends rank 1 well on DB-present molecules; the `0.573` leader likely uses a stronger upstream retriever/ranker (Idea 3). Ideas 1 and 2 have the best odds because they target the **270 `weak` molecules** where `p524` blocks all generated structures and forward scoring.

## Do Idea 1 first: 5-step plan

1. **Build a leak-free `weak` bench (Day 1).** Combine MSG-free `v69-fair` (`n=32`), `enveda-np-examples` (`n=250`, truth deleted), and `big_depth` (`n=100`) in `analysis/outside/`.
2. **Retrain `analog_ranker` (Days 1–2).** Mine `100k+` `(neighbor, 1/2-step NP edit)` pairs from `train.parquet` (holdout scaffolds excluded) using `FPNet`, MetFrag, and route features to replace `analog_ranker3.txt`.
3. **Unlock `VT` + retrained analogs on `weak` (Day 2).** Keep `k<=10` candidates per molecule; drop `AN2`'s blind rank-2 insert.
4. **Calibrate the rank-1 gate (Day 3).** Score `{rank-1, top-3 analog/VT}` with `ICEBERG + GLACIER + v80`; fit margins (`Δice, Δgl, Δv80`) on Step 1's bench requiring `>=0.75` precision (`3:1` win:loss).
5. **Ship and chain Idea 2 (Days 4–5).** Submit Idea 1 on `p524`; for remaining `weak` rows with `max(ice,gl)<0.35`, run Idea 2's closed-loop `FRIGID`/`MS-BART` search behind the same gate.
