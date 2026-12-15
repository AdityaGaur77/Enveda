# Overnight session 2026-11-12/13 (work ledger)

## Deliverables produced while user sleeps

1. **Source D identified & panel-validated** — sergiomalv/casmi-open-msms-spectra (CC-BY-SA-4.0): 421,671 spectra,
   60,517 structures. 236/250 panel truths are literally present in D.
   Panel (overlay policy, union A+D): 248/250 matched, 207 hits (83%), MRR delta +92.0 (+0.368/mol).
   D-only: +0.364 MRR. Augmentation of today's recipe is driven almost entirely by D.

2. **oz500v5 built and submitted (58296248, 05:09 UTC Nov-13)** — oz500v4 + Source D only.
   kernel status COMPLETE. Submission currently PENDING.

3. **oz500v6 built and pushed** — exact ablation of v5 with V8='MASS' (RR8 off) for the same test.
   Used as a comparison point once v5 posts.

4. **Panel policy simulation** (extlib_panel_pol.py): A-only +0.008, D-only +0.364, union prefer-D +0.368.
   Confirms Source D is the highest-infrastructure-value lever we've found since public 0.500 family decomposition.

5. **Fusion kernel rejected**: kernel sources mount COMMIT outputs (dummies). Real fusion needs inline rerun.
   Deferring to research-lite outcome; not worth the complexity today.

## Candidates for tomorrow's slots (in order of expected value)

| # | ref | variant | expected EV |
|---|---|---|---|
| 1 | (pending 58296248) | oz500v5 = v4 + Source D | High positive if panel transfers (this is the mediator for the whole 0.500 recipe family) |
| 2 | oz500v6 (built, not submitted) | Ablation:
   V8='MASS' (RR8 OFF) | Useful one-knob isolation if v5 margin is close; costs one slot |
| 3 | p487 resubmit (do nothing, keep as safe fallback) | Safest | 0 gain, keeps 0.487 floor available for final selection |
| 4 | v7 (not built) | p487 recipe + D injection with old overlay (no adduct-3-tier change, no RR8) | Cleaner test of D-alone; rebuild cost ~1 hour |

## Do NOT submit

- oz500v3 (rank-1 promote everywhere) — same bundle bug trigger as v3 family AND a worse overall precision policy; skip.
- Graft overlay — already proven net negative; v3/v4 scores 0.478/0.482 on LB.
- oz500v2 (Freeze rank1, Source C) — scored 0.465; froze what was essential.

## What to check when user wakes

1. `kaggle competitions submissions Enveda-CASMI26-molecule-id-mass-spectra --csv` — read `58296248` score.
2. If it's positive (≥0.5): ablations proceed; v6 next slot for RR8 isolation. If negative: confirm the panel's optimistic bias, fall back to p487 safe run, and file Source D under failed panel assumptions.
3. nn480-rrk (58169903) — still PENDING (stuck rerun, ignore).
4. 2026-11-13 slots: 4 remaining; 2026-12-14 is competition end date.
