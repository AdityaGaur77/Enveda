# FT_FOR_MAIN (round 8, chat 2): timsTOF/NP fine-tune of ONE scorer = V11-TNP

Status: steps 1-4 written. Nothing pushed, submitted or uploaded. Main pushes `research/r1213/ft` after the user's OK.

## 1. Inventory: what fine-tunes we ran and what they scored

| what | where | offline | board |
|---|---|---|---|
| GLACIER fine-tune v1 / v2 (contrastive, Enveda timsTOF + NP slot) | kaggle/glacier_ft, glacier_ft2, analysis/glacier_ft | val 0.756 -> 0.875; panel fused 0.540 -> 0.549 | ens with stock: 0.452 flat; ft v1 partner 0.447 |
| GLACIER ftA (ft2_clean) | kaggle/glacier_ft2_clean | r1bench top-1 +0.026 | midx479-glA 0.467 (-0.012), nn480-glA 0.467, p482-glA 0.452 (-0.009) |
| GLACIER ft2b / ft3 (MAGMa fragment decoder) / ft4-ft8 | kaggle/glacier_ft2b..ft8 | none beat stock + ft2 | 0.445-0.453, never above Q |
| FPNet fine-tunes (A, NP, full1np) | kaggle/train_ft, train_ft_np, train_ft_full1np | panel 0.614 -> 0.572 / 0.597 (worse) | dropped |
| MIST fingerprint fine-tune (11-17) | kaggle/mist_ft | timsTOF fp Tanimoto 0.36 -> 0.67; FRIGID top-1 on 25 enveda-180 4% -> 48% | p492-frigid 0.490 vs 0.492 (-0.002) |
| kaggle/p531ft | not a fine-tune (dpt slots 20-25) | - | 0.531 tie |
| zhenruiweng s531ft (public GLACIER timsTOF ckpt) | public, not tested by us | - | unknown |
| jnliang V7/V9/V10/V11 | ext/jnliang__* + training code (CC0) | never fine-tuned by us; mini CPU bench K6 vs K25 (analysis/deepseek/r5train/compare.json): no clear gain | they ARE the 0.531-0.535 stack |

HANDOFF lesson (11-03): "local gains from GLACIER fine-tunes and extra retrained nn seeds do NOT transfer to the public LB". Every
row above with an offline gain lost or tied on the board. This is the main risk of this round too (see 5).

Two facts found now:
- **The SpectraAI recipe is mostly what the public V-models already are.** jnliang trained V7-V11 only on train.parquet
  (2.44M spectra, 1.15M timsTOF). MassSpecGym adds almost nothing: 28,929 MSG molecules, only **232 not in train.parquet**
  (1,013 spectra). So "MSG pretrain -> train.parquet" gives no new data to us.
- **The domain gap is the is_tims flag.** V11 is told "this is timsTOF" at inference (flag = 1 for every hidden spectrum). In
  training, flag = 1 only comes with timsTOF spectra, and timsTOF in train = enveda-180 (synthetic, drug-like) + 250 examples.
  So the flag = 1 path learned NP chemistry from almost nothing; NP chemistry was learned under flag = 0 (GNPS/MoNA/...).
  Published numbers agree: V11 CV MRR 0.750 on TimNP-CV-500, but 0.504 on the 206 enveda-np-examples in it.

## 2. Which scorer, and the fine-tune design

**V11 (IsomerCross).** Why V11 and not V10:
- On r5 misses (truth at 2-25) V11 prefers the truth 57%; V10 20%, V9 22%; V10 and V9 fail together (A_FOR_MAIN). V11 has the
  right signal but the smallest say (fusion weight .08-.14, 1 of 4 swap voters). A stronger V11 can move rank 1 in two places:
  the e160 fusion and the r2b 4/4 vote.
- Public training code + both checkpoints (best_validation = TimNP-CV-500 held out, final = all) -> a clean cv arm for a
  leak-free price, and a 2-seed slot in e160 (0.60 cv + 0.40 final) to drop the pair into.
- Cheapest: 12.3M params, eval 19 s. V10 is 21M and retraining the leader-picking voter moves many rank 1s with no proof.

**V11-TNP fine-tune** (research/r1213/ft/v11_tnp_ft.py; reuses jnliang's data class, sampler, negatives, loss):
- Init from the published checkpoint, LR 5e-5 (peak was 3.2e-4), 300-step warmup, cosine to 10%, 8 epochs x 36k anchors
  (~22% of one original training run), bs 24, K 6, fp16 + GradScaler (T4 has no bf16).
- Anchor weights: timsTOF x4 (same), NP by clean library membership (NP_LIBS) x4 (old: noisy pool-source is_np x2),
  enveda-np-examples another x4 (full arm only), formula group >= 3 x1.5 (same). No is_tims dropout on timsTOF spectra.
- Recipe A = the weights above. Recipe B = A + **flag-up**: NP-library anchors with no timsTOF spectrum are shown with
  is_tims = 1 half of the time (the fix for the gap in 1).
- Negatives stay train-only isomers (jnliang's rule). Pool/PubChem decoys as negatives were rejected: positives are always
  train molecules, so the model could learn "pool-style = wrong", and the hidden truths are non-train pool-style molecules.
- Data split. cv arm: init best_validation_v11; train mids = jnliang cv_train_mids (TimNP-CV-500 + Murcko scaffold mates
  out) minus all enveda-np-examples minus the 220 r5 clean / r8 keys (research/r1213/ft/hold_keys.txt); assert no overlap
  with the eval slates. full arm: init final_v11, all train mids, same schedule, stops at the epoch the cv arm picked.
- Epoch/recipe pick inside the notebook: TimNP-CV val slates (each val molecule with timsTOF spectra + 31 same-formula
  decoys from all 715k molecules), md5 halves: pick on the SELECT half, GO only if +0.005 there and the REPORT half paired
  gain > 0 with 5% bootstrap quantile > -0.01 (research/r1213/ft/ft_pick.py).
- T4 time: phase 0 = jnliang prep (data, graphs, TimNP split) + cleavage cache; phase 1 = cv A on GPU 0 and cv B on GPU 1
  in parallel, deadline = half of what is left; phase 2 = full arm of the picked recipe. Hard budget 8.6 h, every phase
  has a deadline guard. Local measure: cleavage ~5.3 ms/molecule/worker (290k mols on 4 CPUs ~ 7-25 min); full prep timing
  is running locally now (analysis/deepseek/work/ft1213/prep_local.log); T4 step time is not measured (no local GPU).

## 3. Files (all under research/r1213/ft/)

| file | what |
|---|---|
| casmi26-ft-v11tnp.ipynb (34 KB) + kernel-metadata.json | Kaggle notebook, id ditygr/casmi26-ft-v11tnp, no id_no, GPU T4x2, byod image 37c6 (py3.12, cuda), internet off |
| build_nb.py | rebuilds the notebook from the 3 scripts + hold_keys.txt |
| ft_prep.py, v11_tnp_ft.py, ft_pick.py, hold_keys.txt | phase scripts (embedded in the notebook) |
| eval_v11tnp.py | local leak-free price on r5 clean + r8 lists |
| patch_r2b_v11tnp.py -> p531tnp/ | the board probe (step 4) |

Inputs (all checked with `kaggle datasets files`): jnliang/casmi26-scorers-training-code, jnliang/casmi26-scorer-v11-isomercross,
ahmedberatozer/casmi26-v2-pool (pool_meta, same file as the local test), sanpier/casmi-spectrum-model-v1 (v80 split manifest,
same md5 as popwenman v80), metric/rdkit-2026-3-3-wheel (cp312, installed only if rdkit is missing), competition data.

Checks done: ft_prep + cv arm B (eval each epoch) + full arm A ran end-to-end on CPU on the r5train mini data
(analysis/deepseek/work/ft1213/smoke); ft_pick ran on the smoke output; notebook code compiles; 34 KB < 1 MB.
eval_v11tnp.py ran on 8 lists with the smoke checkpoints: **parity 1.0** (my V11 rescoring of the published blend equals the
stored r5 V11 scores).

Output of the kernel: /kaggle/working/v11tnp/{best_validation_v11tnp.pt, final_v11tnp.pt, pick.json, cv*_eval_ep*.npz, slates.npz}
and logs log_prep1-4.txt, log_cvA.txt, log_cvB.txt, log_full.txt. Read `[PICK]` at the end of the main log.

### Commands for main (after the user's OK)
```
kaggle kernels push -p research/r1213/ft
kaggle kernels output ditygr/casmi26-ft-v11tnp -p work/out_ft_v11tnp --file-pattern "(v11tnp\.pt|pick\.json|log_.*\.txt)$"
python -X utf8 research/r1213/ft/eval_v11tnp.py --cv work/out_ft_v11tnp/v11tnp/best_validation_v11tnp.pt --full work/out_ft_v11tnp/v11tnp/final_v11tnp.pt --tag tnp1
```
eval prints and writes research/r1213/ft/eval_tnp1.json (about 30-40 min CPU, cached per list):
A standalone V11 MRR@25 old vs new (r5, r8); B fused with the V11 slot replaced, vs score-jitter control; C weight sweep
(fit-picked); D rank-1 swap gates on the pipeline top 25: D0 old 4/4, D1 V11-TNP replaces V11 in the 4/4, D2 V11-TNP as a
5th voter, D3 V11-TNP-led (CP + V11-TNP margin, fit-picked), each with fires / rescues / breaks, fit/test halves, and a
random-swap control (same fire count, 2000 draws).
r8 uses the cv checkpoints only (finals trained on r8 molecules); r5 uses the 0.60/0.40 pair.

## 4. How it plugs into p531r2b

**Replacement, not a 5th voter.** One insertion in the e160 cell (cell 37, zlib/b64 encoded) right after the line
`_v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]`:
```python
        _tnp_cv = sorted(_ig_glob.glob('/kaggle/input/**/best_validation_v11tnp.pt', recursive=True))
        _tnp_fn = sorted(_ig_glob.glob('/kaggle/input/**/final_v11tnp.pt', recursive=True))
        if _tnp_cv:  # V11-TNP (research/r1213/ft): same 0.60/0.40 blend, fine-tuned seeds
            _v11_ckpts = [(_tnp_cv[0], 0.60), ((_tnp_fn or _v11_fn_hits or _tnp_cv)[0], 0.40)]
        _audit['v11_tnp'] = [str(_p) for _p, _ in _v11_ckpts] if _tnp_cv else None
        print('[v11tnp]', _audit['v11_tnp'], flush=True)
```
Effect: V11-TNP scores feed the e160 fusion (same weights) and cell 41's swap vote (it reads `_v11_out`). Nothing else changes.
`python research/r1213/ft/patch_r2b_v11tnp.py` builds research/r1213/ft/p531tnp/ (only cell 37 differs from r2b, 940 KB,
id ditygr/casmi26-p531tnp, kernel_sources + ditygr/casmi26-ft-v11tnp so the output mounts without an upload).
Main: move it to kaggle/p531tnp. Before a board slot: the commit log must print `[v11tnp] [...v11tnp.pt...]`; a None there
means the files were not mounted and the run is plain r2b (exact 0.535 tie = "did it run?").
Why replacement: one line, covers fusion and votes at once. A 5th voter would need new scoring code in e160 plus cell 41
voter changes. Switch only if eval D2 beats D1 on the test half.

## 4b. Local full run of phase 0 (12-11, done)

- jnliang prep on 4 CPU workers: 22 min data + 4 min graphs + 1.5 min TimNP split. Split reproduced EXACTLY
  (268,092 cv-train mols, TimNP-CV-500 = 500 with 206 examples, 457 scaffolds), so our cv arm uses jnliang's own split.
- ft_prep: 500 val slates (206 examples, mean 23.7 decoys, select/report 241/259); cleavage for 280,624 mols in 222 s on
  12 workers (~11 min on 4); enum.pkl 1.07 GB. A slow flag step (np.isin on 715k strings, 19 min) is fixed (pandas isin,
  0.03 s, same result); notebook rebuilt (33.9 KB). Expected Kaggle phase 0: ~1-1.5 h.
- Domain counts: 183,191 train molecules have timsTOF spectra; only 1,060 of them are NP-library molecules (810 without the
  examples). That is the "flag=1 path saw almost no NP" gap in numbers.
- **LEAK FINDING (affects other chats too): r8 is NOT held out from the published V-models.** 103 of the 104 r8 molecules
  are in jnliang's cv_train_mask and 0 are in TimNP-CV-500 (r8 was built from the mini rebuild, not the real split).
  So best_validation V11/V10/V9/CP all TRAINED on r8 (A_FOR_MAIN said "early-stopped on"; it is worse). Any r8-based
  price of neural scorers or neural votes (e.g. an_rstar_off / R4 off-example checks that used r8) is leaky.
  For this fine-tune: the cv arm holds r8 out explicitly, but the base model saw r8, so eval_v11tnp.py judges on r5 rows
  (+ pick.json TimNP report half); r8 rows are printed as a leaky check only.

- **v69 bench (web1208_v69_cands.parquet, 195 queries) vs the rebuilt jnliang split** (main's request 12-11):
  all 195 are enveda-np-examples in train.parquet; **191 are in TimNP-CV-500** (held out of best_validation weights, but
  used to pick their epoch), **4 are in cv_train** (best_validation trained on them), 0 quarantined.
  All 195 are in the training data of every FINAL checkpoint (final = 100% refit). e160 uses finals: V9 final only, CP final
  only, V10 final+bv, V11 0.4 final. So v69 neural scores and neural-vote prices (r2d, r2x, ISV) are leaky through the
  finals. A cleaner v69 price needs best_validation-only scores for all four (best_validation_v9_fwdfrag.pt and
  best_validation_crossphys.pt exist in ext/), and it is still selection-biased (the epochs were picked on these molecules).
- The 19-min fix does not change results: pandas isin gives the same flags as np.isin (checked on the full data).
  The pushed v1 (pre-fix) only loses ~19 min of the 8.6 h budget.

## 5. Gate before any board slot, and risks

- Board slot only if pick.json go = true AND eval_tnp1 (r5 rows): B or D1 test-half units > 0 and above its control p95 (jitter for B, random swaps for D),
  and the notebook pick.json says go. Every earlier fine-tune passed offline and failed on the board (table in 1).
- Unmeasured: Kaggle prep time and T4 step time. Deadline guards keep the run under 8.6 h; if phase 1 stops early it picks
  from the epochs it finished.
- TimNP slates (random same-formula decoys) are easier than pipeline lists; they only pick the epoch. The price is eval_v11tnp.
- Leak: cv arm uses jnliang's own CV split plus explicit holdouts; r8 scaffold mates are out only through jnliang's quarantine.
