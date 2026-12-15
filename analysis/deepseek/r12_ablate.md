# R12_ABLATE — ranked ablation probes of the 0.531 base (p531s)

Written 2026-12-09. Base = `kaggle/p531s` (sanpier 0.531, decoded at `analysis/outside/p531s_decoded/`).
Running now: **p531xe** (`ENABLE_E180X False`, kernel COMPLETE, gated submit pending) and **p531xn**
(`ENABLE_NPX False`, kernel COMPLETE, gated submit pending). Both are exact one-line diffs of cell_02
(verified against the pushed notebooks). A gain over 0.531 = that stage hurts the hidden set.

## Defaults rejected

1. **"Rank by the LB delta each stage had when added"** (smallest gain first). Rejected: those deltas are
   package-confounded and adaptive (r1map §3); the board has since overruled the same kind of evidence three
   times (p531dp offline +0.04..+0.10 → board −0.013; p524pop; p531e1). Here the commit-run change counts and
   the recent board verdicts are the live evidence.
2. **"Newest = riskiest, ablate the new layers first"** (STRAT, swap, NB12). Rejected: the commit run shows the
   new layers mostly idle on the 12 (swap 0 fires, AN2 0 inserts, STRAT 0 lists), while one of the oldest
   stages (E180X, in the stack since the 0.499 line) moved **10/12 rank-1s**. Age is not the risk axis here.
3. **"Rank by reorder size alone"** (ablate APRIOR/FR3-25 first, they re-sort everything). Rejected: stages
   locked out of rank 1 are capped by the metric — one rank-2→1 move = 0.004, and every tail-only probe on this
   board recently tied or lost (p531dpt underpowered, p524st tie, c30 tie, tail rescue −0.001/−0.006 on old
   bases). Rank-1 writers dominate the variance; they rank first here.

Each choice fits this repo because of one fact: **all 12 commit molecules have `library_max = 1.0`**
(`frozen_candidate_evidence.parquet`, 12/12 ≥ 0.90). The commit run therefore shows *nothing* about the
hidden-set behaviour of the shield-gated stages (N1C, swap, STRAT, VT, ExtLib), and shows rank-1 moves only
for the stages that ignore the shield (E180X, SpecFC). The ranking prices that blind spot explicitly.

## Reading rule for every probe (control)

- Public LB ≈ 125 molecules; one rank-2→1 move = 0.004; rerun noise ≈ 0.002; deltas < 0.008 are ties
  (r2map calibration, HANDOFF.md:1489,1661).
- Tie-averaged MRR is convex in rank: random score jitter alone is worth ~+0.003 (ideas3_dsv4f). Removing a
  stage un-averages ties the same way, so an OFF-arm at **+0.003 is jitter-level, not evidence**. Call a stage
  "hurts" only at **≥ +0.005**, prefer arms whose commit counts prove they fire (xe: 10/12 top-1; xn: 1/12).
- A tie for OFF means "no harm found at board resolution", never "the stage does nothing" (p531dpt lesson).

## Ranked next 6 ablation probes (after xe/xn)

| # | Probe (one-line change) | Chance it now hurts | Size of its effect | Why it is ranked here |
|---|---|---|---|---|
| 1 | **SpecFC rank-1 lock** — cell_37 L20: `_FORCE_LOCK_R1 = False` → `True` | **High** | **Large** | The only stage besides E180X that moved a rank 1 in the commit run (**1/12, `fc_r1_moved`**), and it did it while all 12 molecules were library-matched: the documentation/formula-consensus term demoted a library-confirmed leader. Its `_LIB_GUARD = 0.825` set is computed but **never consulted** (dead code), so in the rerun it re-ranks all 400 with no shield. Closest board verdict on a documentation-style promotion is p524pop **−0.064**; POP/SPEC weight arms were flat. Locking rank 1 keeps everything the +0.003 FC-overlay package (0.517→0.520) measured except its rank-1 writes (1/12 on the commit run). Risk: that 1/12 move could be one of the commit molecules' few genuine corrections. |
| 2 | **STRAT off** — cell_39 L7: `STRAT_ON = True` → `False` | **Medium-high** | **Large** | STRAT hands the hidden weak group (no lib ≥ 0.825, positive mode, ExtLib left rank 1 — roughly 2/3 of the board, vs **0/12 on the visible set**) its pre-e160 snapshot, discarding the ICE/GL 6-model fusion exactly where absent truths live (the group where the ICE/GL-only arm earned +0.002, #54 in the climb). Its own margins are thin: p524st (weaker STRAT, lib_tau 0.90) = tie 0.524; the group definition is fragile (p524sn incl. negative = **−0.007**). Risk: STRAT may be protecting weak lists from AN2/virtual imputation; if so the probe pays for it. |
| 3 | **P5 tail off** — cell_02 L79: `ENABLE_P5_TAIL = True` → `False` | **Medium** | **Moderate** | Inserts ~4 strangers per list (12-mol fast-commit selection: 10/12 lists changed, **49 inserted**, 13 at ranks 4-10, 36 at 11-25, 0 at rank 3 — `analysis/probes/work/run_vt_commit/p5tail_audit.json`; the file is absent from `work/runlogs/p531s`). Board verdict on inserted outsiders is consistently negative (p531dp −0.013 at ranks 2/4/6; gen_n_analog 6→12 −0.009); E180X immediately demotes train-key inserts, so the two stages fight; the stage burns up to 5400 s of the session-guard chain (P5 8.0 h → FR 8.2 h → APRIOR 8.65 h → …) that later stages need. Risk: it is the base's only recall layer for absent truths short of the deep-pool cells; p531dpt says a tie won't prove the pool empty. |
| 4 | **N1C-omni off** — cell_02 L65: `ENABLE_N1C = True` → `False` | **Medium** | **Moderate-large** | Offline OOF on hardbench is ≈ 0 (λ .35: −0.0004 NP / +0.0007 tims, CIs span 0; λ ≥ 0.5 all negative); its +0.004 was measured on the 0.488 base, ten stages ago. On the visible 12 it is **fully shielded** (all lib 1.0 ≥ N1C_LIB_SHIELD 0.90 → rank 1 pinned), so its rank-1 path on the hidden set (unshielded lists + the second 5/3 ppm mass guard) has never been observed in a commit run. Risk: N1C λ .35 is still one of the largest single arms ever measured (+0.004, 0.488→0.492); if xe/xn come back as losses, the "keep the measured consensus package" logic wins and this probe should be dropped. |
| 5 | **VT overlay off** — cell_34 L7: in `VT_RULE` set `'kmax': 1` → `0` (and `'fill': [3, 8]` → `[]` for the fills; same line) | **Medium** | **Moderate** | Virtual-NP strangers merged into 12/12 commit lists in the vt509 commit probe (`probe_vt_audit.json`, 300 tag rows; audit absent from runlogs). Its +0.003 dates to the 0.506 base, before e160/swap; every VT knob tested since is flat or worse (c 0.75 −0.003, c 1.25 −0.001, c1 1.25 flat, kmax 2 flat, v80-in-tier +0.000, fill variants ≤ tie, pool scaling much worse). STRAT does not undo VT anywhere. Risk: VT is the only channel reaching outside the candidate pool (47.7M virtual NPs); **wait for p531dvt** (deep CP+V11 on the same tier, pending) before spending the slot — it reads the same structure. |
| 6 | **D-L1 off** — cell_02 L71: `ENABLE_N1C_DL1 = True` → `False` | **Low-medium** | **Small-moderate** | Zero independent evidence: shipped inside the v26/v27 chain (0.494) and the taeyangg4 0.495 package; `top1_changed = 0` by construction (`_dl1_lock_rank1`); it re-sorts rank 2 from train.parquet anchors (leak-prone on visible) and holds a 1800 s budget plus the 8.2 h session guard. Risk: it feeds APRIOR's input order, and its train anchors are the same machinery the NP-likeness chain (xn probe) leans on — read xn before this one. |

**Not ranked, on purpose.** APRIOR (KEEP1-locked, +0.003 package, and load-bearing: absent-adduct ×0.5 = −0.004,
_AP_LAM 1.0 = −0.002), UNIQ (0/12 commit changes; upstream owner precision 80%/307 held-out pairs), FR 3-25
(12/12 lists, 198 candidates moved, 7 rank-3 changes — the largest reorder, but ranks 1-2 locked and it sits
inside two measured packages), dual-sync (≈+0.001 package comment, rank-2 partition only), ExtLib tier-2 (the
only leak-free-negative stage — [0.72,0.80) band precision 0.055 vs ~0.08 break-even, A+B pilot 0/20 — but ≈0
effect size: 0 hits on the commit run, ≤1.7 % fire share; fold it into a later ExtLib arm, not a slot),
V8 mass (`leader_moves 0` on the last full-visible audit; MASS→BASE tied 0.481), DocPrior weights
(POP/SPEC 0.12→0.10 flat; rank-1 protected), K14 dedup (0 duplicate metric keys in the baseline; purely
protective), **swap** (measured +0.004: sanpier pre-swap 0.527 → 0.531; p531pos −0.004 when restricted;
c30 tie) — lowest hurt-chance of all 17 stages; extend it, don't ablate it.

## Full stage coverage

Commit counts: `work/runlogs/p531s/*.json` (p531s commit run); "p524 out" = `analysis/deepseek/p524_kaggle_out/`
(same stage code, same 12 visible molecules — the shared audits match p531s on every count: e180x 12/12+10,
aprior 12/12+0, apex_extlib all-zero). All 12 commit molecules are library-matched (lib_max = 1.0), so shield-gated stages
read 0 here regardless of hidden-set behaviour.

| Stage | One-line off | Rank 1? | 12-mol commit counts | Public-LB evidence when added | Risk note |
|---|---|---|---|---|---|
| P5 tail | cell_02 L79 `ENABLE_P5_TAIL=False` | No (inserts ≥3, asserts ranks 1-2) | 10/12 lists, 49 ins. (13 @ r4-10, 36 @ r11-25) — run_vt_commit | taeyangg4 0.495 package (+0.003 on 0.492, confounded); FR-after-P5 order = omerfarukmerey 0.500 (+0.002 pkg) | Strangers displace; E180X demotes its train-key inserts; 5400 s guard-chain cost |
| FR 3-25 | cell_02 L82 `ENABLE_FR325=False` | No (locks 1-2, writes rank 3) | 12/12 changed, 198 moved, 7 rank-3 (fr3to25_audit) | same 0.495 package | W=3.0 z-blend is the strongest re-sort; trained on train data; tail value capped |
| APRIOR | cell_02 L88 `ENABLE_APRIOR=False` | No (KEEP1) | 12/12 changed, 0 top1 (aprior_audit) | +0.003 (0.495→0.498, with UNIQ); KEEP1-off arms +0.001, +0.004, flat 0.506; λ 1.0 −0.002; absent-adduct ×0.5 −0.004; N_TRAIN 120k −0.004 | Load-bearing; better as turn-up knob (KEEP1) than ablation |
| UNIQ | cell_02 L100 `ENABLE_UNIQ=False` | **Yes** (1↔2 swap on duplicate claimants; sink) | 0 changed, 0 top1 (decided 0, decided_fp 1, demoted 0, sunk 0 — p524 out) | +0.003 package; owner 80% on 307 held-out dup-isomer pairs | Hidden-set duplicate claimants are its exact target; commit can't see them |
| NPX | cell_02 L117 `ENABLE_NPX=False` (**= p531xn, running**) | **Yes** (head swap; old leader unpinned) | 9/12 changed, 1 top1 (p524 out npx_audit; ids in ideas4_b_late_identity_audit) | package 0.500→0.505 (+0.004, of which E180X prose +0.001); NPX_LAM 0.35/0.50/0.70 all flat; ALT_MIN 0.64 tie | AUC 0.9999 on its own holdout = trained into train overlap; hidden is NP-heavy — the off-probe is exactly right |
| NPF | cell_24 `_NPF_ON = True` → `False` | No (`[cands[0]] + sorted rest`) | 3/12 changed, 0 top1 (p524 out npf_audit; id detail in ideas4_b audit) | C36 family prior = tie 0.509 on the tier code; arrives via ozertuu 0.510 line | Gates self-checked (acc 0.959); tiny effect; low priority |
| E180X | cell_02 L130 `ENABLE_E180X=False` (**= p531xe, running**) | **Yes** (tier-A partition) | **12/12 changed, 10 top1** (lead_a 10, top5_a 12, flagged_a 87) | +0.001 prose (0.498→0.499); E180X-version copy +0.002 pkg (0.499→0.501); "1.1" extra rules tie | The biggest rank-1 mover in the stack; its tier-A set = enveda-180 keys minus NP keys — on library-matched hidden lists it strips confirmed leaders; xe is the right probe and should clear the tie threshold |
| D-L1 | cell_02 L71 `ENABLE_N1C_DL1=False` | No (locked by construction) | no audit on file (writes n1c_dl1_audit.json, not copied); top1=0 structurally | inside v26/v27 0.494 and the 0.495 package; taeyangg4 `_NNET_LOCK1` False −0.004 (their L1 rank-1 arm, not ours) | no independent measurement; budget + session-guard cost; leaky anchors |
| n1c-omni | cell_02 L65 `ENABLE_N1C=False` | **Yes** (unshielded lists, lib < 0.90, + 2nd mass guard) | no audit; 12/12 shielded at commit → rank-1 path invisible; ranks 2-25 re-sort only | +0.004 (0.488→0.492, λ .35); λ 0.40 −0.002, λ 0.50 −0.004, TAU 0.5 flat; offline CI spans 0 | See probe 4 |
| VT overlay | cell_34 L7 `VT_RULE` `'kmax': 0` (+ `'fill': []`) | **Yes** (c1=1.5 gate on the channel best vs tower rank-1 z) | 12/12 lists touched (probe_vt_audit, vt509 commit probe) | +0.003 (0.506→0.509); kmax1 +0.001 (0.510); c 0.75 −0.003; c1 1.25 flat; kmax 2 flat; fill arms ≤ tie; pool scaling much worse | Knob surface exhausted; stale evidence; see probe 5 |
| analog NB12 (channel) | cell_33 L9 `ANALOG_ON=False` | No in dump mode (feeds AN2/AGREE) | 290/400 molecules have analog cands (p524 analog_audit.csv); commit applies nothing | analog channel + agreement +0.003 (0.512→0.517, ours #55); NB12 part of sanpier's 0.531 package | Killing it also blanks AN2 + the agreement bonus; do not ablate while xe/xn/dvt read the same machinery |
| AN2 (rank-2 insert) | cell_37: `_an2_elig[:int(round(0.5 * len(_an2_elig)))]` → `[:0]` | No ("NEVER touches Rank 1") | eligible 53, chosen 26, inserted 0, moved 0 — rerun-only (`live: false`) | koushikrudra 0.521 line (N34-A); p524s1 AN2_TOP_SHARE 1.0 = 0.522 (**−0.002** vs 0.524) | The share-up arm already lost; the insert fires only in the hidden rerun — a clean later probe if e160 survives probe 1 |
| STRAT | cell_39 L7 `STRAT_ON=False` | **Yes** (weak group gets the pre-e160 snapshot) | 0/12 (weak group empty: all 12 lib 1.0 ≥ 0.825, cell_38 def) | part of our 0.524 stack; p524st (lib_tau 0.90) tie; p524sn (weak + negative) **−0.007**; p524si (deeper snapshot) built, never scored | See probe 2 |
| e160 ICE/GL + 6P fusion | cell_37 last line: comment out `_run_e143()` | Fusion: No (KEEP1); its SpecFC step: **Yes** | ICE 11, GL 11 scored; 11 pos + 1 neg fused; 12/12 re-ranked, 0 r1 (KEEP1); **SpecFC: 10/12 changed, 1 r1** | FC overlay + guarded ICE/GL = +0.003 (0.517→0.520, kozykappa); AS355 +0.001 (0.520→0.521); stepped-CE no gain (p524ce 0.523); 6-model fusion = part of sanpier 0.524→0.531 | Ablate the rank-1 writer only (probe 1); the fusion proper is the measured core of the 0.531 package |
| dual-sync | cell_02 L61 `ENABLE_DUAL_MODE_MASS_SYNC=False` | No (partition `cands[1:25]`) | no audit; stdout only | ≈ +0.001 package comment (0.510→0.511, junlaii — confounded with the v1/v80 ensemble + adduct-aware overlay); DUAL_MODE_MAX_PPM 5.0 never submitted | Small product; a clean tie candidate, not worth an early slot |
| apex-extlib | cell_02 L53 `EXTLIB_TAU=1.01` (tier-1); L54 `EXTLIB_TIER2_TAU=None` (tier-2) | **Yes** tier-1 (insert at slot 0, old leader pinned r2); tier-2 = rank 2 only | 0 hits, 0 promoted, 0 tier2 (apex_extlib_audit — shield 0.90 vs lib 1.0) | TAU 0.85→0.80 **+0.006** (largest single arm ever); 0.80→0.75 flat; K_PEAKS/LIB_TAU flat; ext2/Source C 0.490 (−0.021); tier-2 band precision 0.055 leak-free, A+B pilot 0/20 | Tier-2 is the only leak-free-negative slot in the stack but ≈0 size; revisit only inside a wider ExtLib arm |
| documentation prior (DocPrior) | cell_02 L37 `POP_W, SPEC_W, NP_W = 0, 0, 0` | No (PIN_OLD_LEADER; NP_PROMO_MARGIN None) | no audit (merge_report.json not copied); rest re-sort only | inside the 0.477 merge chain (+0.005 pkg); POP/SPEC 0.12→0.10 flat; NP_PROMO_MARGIN arm flat | "documentation prior alone MRR 0.8034" is a leaky 250-mol panel — not evidence; family-adjacent to SpecFC (probe 1) |
| V8 mass | cell_02 L44 `V8='BASE'` | **Yes** (mass rank-1 rule: >5 ppm off center, lib < 0.90) | no audit (v8_report not copied); earlier full-visible: `leader_moves: 0` | V8=MASS from popwenman 0.481 (+0.001 pkg); MASS→BASE flat; MASS→RR **−0.021**; BOTH −0.020 | RR8 is radioactive but off; the MASS prior is self-calibrated on the test file's own medians; tiny measured effect |
| K14 dedup | cell_02 L34 `ENABLE_K14_DEDUP=False` | No | 0 duplicates in the baseline 688 slots (ideas4_b_iceman); candidate_audit: 0 removed | inside the 0.477 merge chain; metric-exactness verified against the scorer (audits1130 §2-3) | Purely protective; never ablate |
| Swap (C2, cell_41) | cell_41 L20 `C2_CAP = {'a': 0, ...}` | **Yes** (challenger → rank 1) | arm a: 1 list, 0 eligible; arm b: 11 lists, 5 eligible, 5 would-fire (dry run, written 0) | sanpier +0.004 (0.527→0.531); p531pos −0.004 (restricted); c30 tie; banany338 cap20/guard0.70 tie | Measured good; commit shows 0 because all 12 lists pass the 0.825 guard — on hidden (~1/3 library-matched) it is live; extend, don't remove |

## 3 "turn it up" knobs worth one probe

1. **`APRIOR_KEEP1 = True` → `False`** (cell_02 L91). Measured +0.001 (0.498→0.499) and +0.004 (0.501→0.505),
   flat on the closest same-lineage base (0.506); `APRIOR_PROTECT` still pins ExtLib-changed and lib ≥ 0.90
   leaders, so the 0.459 disaster does not apply (that was the separate APRIOR-G fingerprint gate — r1map §4).
   APRIOR re-sorts all 12 commit lists with 0 top-1 moves, so its head logic is currently dead weight; this is
   the only knob in the stack with two independent positive LB measurements.
2. **Swap arm b (ICE-covered lists), i.e. banany338 v26's `C2_REAL_ARMS`.** The commit dry-run already priced
   it: arm b fires on **5/11** covered lists (vs arm a's 0/1), all with the 4/4 neural agreement. Cap and guard
   extensions are saturated (c30 tie, cap20/guard0.70 tie), but arm b is a different axis — more than double
   the swap's reach. Read banany338 v26's public score first (pending as of 12-09); if it is ≥ 0.531, copy
   instead of re-probing. Composition caveat: p531pos showed the swap's list composition is worth ±0.004.
3. **`UNIQ_DELTA = 0.05` → `0.03`** (cell_02 L102). UNIQ is the only rank-1 writer with an upstream leak-free-ish
   precision claim (owner correct 80% on 307 held-out duplicate-isomer pairs, +0.22 RR/pair) and it never fired
   on the commit run (decided 0, decided_fp 1, demoted 0) — its hidden-set fire rate is untested slack. Loosening the swap
   margin admits 0.03-0.05 deficits; the FPNet path already runs at Δ 0.0, so the ref path at 0.03 is not a new
   regime. One line, cheap, and it probes whether the duplicate-claimant population on the hidden set is real.

## Sources

Commit audits `work/runlogs/p531s/{e180x,aprior,apex_extlib,fr3to25,e160_0524_strat_k1_6p_h1n1,c2a_real,candidate,experiment}_audit.json`
+ `frozen_candidate_evidence.parquet`; p524 same-stack audits `analysis/deepseek/p524_kaggle_out/{uniq,npx,npf,e180x,aprior,apex_extlib}_audit.json`,
`analog_audit.csv`, `ideas4_b_late_identity_audit.json`; P5-tail/VT commit proxies `analysis/probes/work/run_vt_commit/{p5tail,probe_vt}_audit.json`;
stage mechanics `r1map.md`, `r2map.md`, `adduct1_notes.md`, `audits1130.md`, `extprec` tables; LB history
`ag_78arms_md.md` (0.333→0.521) and `HANDOFF.md` (0.524→0.531, p531dp/pos/e1/c30 verdicts, xe/xn queue);
pushed notebooks `kaggle/p531s|p531xe|p531xn/casmi26-*.ipynb` (one-line diffs verified); probe status
`work/agentlogs/gq_p531x{n,e}.log` (kernels COMPLETE, gated submits pending).
