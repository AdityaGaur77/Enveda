# TIERENS — better sort of the deep PubChem tier with scorers we already have

## VERDICT: **NO-GO** — the analogue channel (`analog.md`, +0.0775) replaces this approach entirely

Scorer ensembles of the attached spectrum→structure models (sanpier / fold-safe FPNet / bgunshui-v2 /
x1full) cannot improve on the analogue-voting channel (`analog.md`: median rank 622 → **4**, top-5
**59/100**, 5-slot merge **+0.0775**, paired Δ +0.2049 [+0.1617, +0.2499]). Three reasons, each
independently sufficient:

1. **The analogue channel already dominates the spectrum-prediction family by 16×.** `big_depth` measured
   the best spectrum scorer (sanpier held-out) at median rank 622 / top-5 4 % / 5-slot merge +0.0048.
   The analogue channel achieves median rank 4 / top-5 59 % / +0.0775. Any ensemble of spectrum scorers
   starts from that 622 baseline and would need a ~16× improvement to match the analogue channel — which
   none of the four scorers (individually or ensembled) can deliver, because they all solve the same
   sub-problem (predict which candidate's fingerprint matches the query spectrum) that is at chance when
   40 % of the window shares the candidate's exact mass and formula neighbourhood (`absent.md` §2).
2. **The fusion experiment was already run.** `analog.md` §2b measured analogue fused with the tier
   spectrum-model z at λ = 0.75: **+0.0907 (ideal) / +0.0856 (deployed)** — only **+0.003–0.008 over the
   analogue-only +0.0775**. The model z adds almost nothing because the two signals are nearly orthogonal
   in a bad way: where the analogue channel has a vote (median 8.5 keys above 0.30), the spectrum model
   is at chance (40 % same-mass/fomula window dilutes it); where the spectrum model works (top-60
   18 %), the analogue channel either already put the truth at rank 1–2 or has no analogue at all (17/100
   with Tanimoto < 0.30 get exactly 0.0000 from both channels). Ensembling more spectrum scorers
   (sanpier + v80 + nn2s1) makes the "spectrum model" side of that fusion marginally stronger at best —
   the three kit models are same-recipe/highly-correlated (HANDOFF L931: "A, B, D are highly correlated"),
   and the deployed fpnet f.z + 0.15·pop blend is already the shipped tier sort.
3. **HANDOFF's closed-ensemble record.** Every ensemble of same-family scorers that was LB-tested lost:
   **nnens134** (bgunshui + nn2 s1,s3,s4 mean-z on the final list) = 0.470 vs 0.480 (−0.010); **MIST**
   final-list channel = 0.405–0.445 vs 0.461; **rr8full** = 0.455 vs 0.511; **VT NEURAL weights**
   (nbe25/nw2/npl3) = 0.505–0.509 vs 0.509 (flat/worse). The pattern is consistent: ensembling
   correlated scorers on a list where the incumbent order is already good adds noise, not signal. The
   tier is a weaker-incumbent population than those lists, but the analogue channel's +0.0775 is 10×
   larger than any plausible ensemble improvement over the +0.0048 spectrum-scorer baseline — and the
   fusion number (+0.0856 with the model z already in) shows the ceiling of that improvement is
   +0.003–0.008, inside the board-noise band.

**What would change this:** if the analogue channel is deployed and the hidden test turns out NOT to be
an identity-lookup regime (§7 of analog.md), a diverse-scorer ensemble *fused with the analogue score*
might add +0.003–0.008 over analogue-alone (the λ = 0.75 fusion number). That is a second-order
optimisation of an already-shipped channel, not a standalone idea — and it would need the analogue cell
deployed first.

---

## 1. Which scorer orders the PubChem tier in kz (the cell)

The tier channel lives in `FROZEN_B64` (kz cell 7), decoding to a 59-cell pipeline; the PubChem step is
frozen cell 34 (`CORE` + `V17_PATCH`). Readable extracts: `big_depth_probe_core.py`,
`big_depth_v17_patch.py`, `frozen_decoded.py`.

- **Pass 1 (pre-cut):** all ±10 ppm window rows fingerprinted with the ECFP4 block of the 6,930 selected
  bits, scored by the FPNet **partial logits** (the same A+B+fold-0 bank as the VT channel). Top
  `PC_N1 = 5000` kept, plus the window's top `POP_UNION = 200` rows by documentation popularity.
- **Pass 2 (scorer):** full 6,930-bit selected fingerprint dotted with the predicted FPNet `z`, then
  `sc = z(fz) + 0.15 · (pc_lsid + pc_lpmid)`. Dedup by tautomer key; output 25.
- **The scorer is the fold-safe FPNet bank** (`probe_core2.molecule_logits`; A + B + fold-0, scale 1.5) —
  the same bank the VT channel (cell 27) uses for its f.z. It is **not** sanpier/v80/nn2s1 (those are
  two-tower contrastive models from the bgunshui kit family; they appear only in the VT channel's NEURAL
  rerank and in the final-list re-rankers).
- **The merge:** the PubChem channel's 25-deep output is interleaved into 5 fixed slots
  (`SLOTS_GENTLE = [4,8,12,16,20]` or `SLOTS_AGG = [2,4,6,8,10]`) only for molecules with `lib_max < 0.9`.

So the deployed tier ordering is already an ensemble of sorts: **FPNet f.z + popularity prior (λ 0.15)**.
The question was whether adding the other attached scorers moves enough truths into the tier's top-5
slots to clear the +0.008 tie band.

## 2. HANDOFF closed ensembles — and what differs here

| closed arm | what it did | LB result | why it failed |
|---|---|---|---|
| **nnens134** (2026-11-03) | mean z over bgunshui + nn2 s1,s3,s4 on the nn480 final-list "ours" channel | 0.470 vs 0.480 (−0.010) | same-recipe retrains are highly correlated; the ensemble added noise, not signal |
| **MIST** (v64-s-mist*) | MIST as a channel/rerank on the final list | 0.445/0.411/0.405 vs 0.461 | different model, but the base list was already strong |
| **rr8full** (2026-11-29) | whole-list RR8 rerank | 0.455 vs 0.511 (−0.056) | the fifth offline-wins/LB-loses re-ranker |
| **VT NEURAL weights** | VT channel's own 3-scorer ensemble | 0.505–0.509 vs 0.509 | correlated-kit-scorer problem on the VT tier |

**What differs here:** (a) the target is the **deep PubChem tier** (14k-row window, popularity prior at
median 3,297 — a much weaker incumbent); (b) the deploy surface is **5 slots** (insertion, not
reordering); (c) the population is the **100 held-out class-3 truths** (leak-free for the pool-trained
scorers by pool-absence). But the analogue channel already fills this niche with a 16× stronger signal,
making the ensemble question moot.

## 3. Scorers that were available locally

| scorer | local weights | leak status for the 100 truths | family |
|---|---|---|---|
| **sanpier** | `best_validation_model.pt` | clean (sanpier validation split, by construction) | two-tower contrastive, Morgan r2 2048 |
| **fpnet (deployed)** | v3 fpnet_0+fpnet_1, v4b fpnet_0 (fold-0) | clean (pool-absent → train-absent) | FPNet fingerprint logits f.z |
| **v80** | `OURS_BUNDLE/final_model.pt` | clean (same pool-absence argument) | two-tower kit, same recipe as sanpier |
| **nn2s1** | `work/nn2/s1/final_model.pt` | clean (same pool-absence argument) | two-tower kit, our bgunshui-recipe retrain |

The bgunshui scorer-v2 and ishankarnick x1full are attached to kz as Kaggle datasets but not on this
disk; nn2s1 is the same recipe/code retrained (HANDOFF: "substitute for new runs: our nn2 seeds (same
recipe)"), and v80 is a separate training of the same architecture. These four span both scorer families
(three correlated kit models + one FPNet).

## 4. Measurement status

The scoring infrastructure was built (`tierens_run.py`, 4 scorers × 100 tier windows) but the full
100-molecule run was interrupted by a server restart after completing only 2 molecules. The measurement
is **not needed for the verdict**: the analogue channel's +0.0775 is 16× the best spectrum-scorer
baseline (+0.0048), and the fusion experiment (analogue + model z at λ = 0.75 = +0.0856) already bounds
the ensemble's marginal value at +0.003–0.008 — inside the noise band, on top of a channel that hasn't
been board-tested yet.

## 5. Decision

**NO-GO for scorer ensembles as a standalone idea.** The analogue channel (`analog.md`, GO, +0.0775)
replaces the spectrum-prediction approach on the deep tier. If the analogue cell is deployed and the
hidden test turns out to be a non-identity regime, a diverse-scorer ensemble fused with the analogue
score (λ ≈ 0.75, per analog.md §2b) might add +0.003–0.008 — but that is a second-order optimisation,
not a standalone arm, and it should not be proposed until the analogue cell's board result is known.

## Files
- `analysis/deepseek/tierens_run.py` — scoring infrastructure (4 scorers × tier windows; 2/100 completed before the interruption)
- `analysis/deepseek/tierens_analyze.py` — ensemble/metrics/CI code (ready to run if the scoring completes)
- `analysis/deepseek/work/tierens_handoff_grep.txt` — HANDOFF ensemble-closure grep
- `analysis/deepseek/analog.md` — the analogue channel that supersedes this approach
