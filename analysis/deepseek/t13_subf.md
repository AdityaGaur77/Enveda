NO-GO

# T13_SUBF — MS2 subformula explanation as a ranks 2–5 reorder or a rank-1 tie-break, priced on r5 clean

Base: `kaggle/p531wcap` cell 41 (arm a + arm-b caps 15/30, = the 0.543). Bench: 116 r5 clean lists,
deployment-faithful order, md5 halves, controls. **The signal is null in both directions.** A 2–5 candidate
out-covers the incumbent leader on 15 of 31 rank-1 lists (so a coverage rule fires on half the rank-1
population), the 2–5 band separates on 4 of 14 lists, and the best fully-priced arm **loses −0.217 units**
with 0 rescues and 3 breaks. Nothing here is shippable; the two arms below are specified exactly so the next
ranter does not rebuild them.

## Defaults rejected

1. **"Add coverage as a fifth model: `base + λ·z(cov)`, re-sort the whole top 25."** The obvious first move, and
   the one the fusion cell invites. Priced on a 13-point λ grid (±0.05 … ±1.0): **every λ is negative overall**,
   and the two halves disagree on sign wherever the fit half likes it — λ=+0.05 is the fit-best (+0.014) and
   −0.250 on test (**−0.236 units**); λ=−0.05 is +0.392 on test and −0.747 on fit (**−0.357 units**).
   That is the bench's signature for noise, not a weight to tune. Rejected: a 5th fusion weight fitted on 13
   band lists would be fitting the noise even if one λ had looked good.
2. **"Use coverage the MetFrag way: rank 1 = the candidate that explains most of the spectrum."** Priced:
   **−8.485 units (−0.073 MRR)**, 86 of 116 lists fire. The cause is structural, not tuning — mean coverage of
   the truth over the 53 truth-in-top-10 lists is **0.427**, against **0.474** for the base rank-1 candidate
   (rank-1 lists), i.e. almost no separation, and on 15 of 31 rank-1 lists a 2–5 candidate out-covers the leader
   outright. A wrong, larger, more flexible isomer explains as much as the right one.
3. **"Normalise the capacity away: `cov / log1p(#predicted fragments)`"** (the `metfrag_cap` arm of
   `big_isomer.md`, which was the only +CI arm there). Priced on the same base: 2–5 reorder **0.000 units**
   (16 fires, every one a no-op — the normalised order already equals the base order), rank-1 swap **+0.5 units**
   on 12 fires, fit +0.5 / test 0.0, **p=0.474** against random placement: one list, in one half, that half the
   random controls match. The +0.0046 in `big_isomer.md` was a **full candidate-pool ranking** on 1,461 molecules
   (`iso_prop.py`) which that report itself calls below the one-molecule noise floor; at the 25-row window the
   same normalisation moves the order by nothing.
4. **A learned fragment reranker** — needs training and a GPU slot, and `r15_xf.md` already showed the
   formula/subformula axis is a weak discriminator (truth formula 49/108 vs incumbent 92/108). Not touched.

## The prize, sized before any rule

| quantity | value |
|---|---|
| base MRR@25 (post-wcap, = what cell 41 sees) | **0.3309** (pre-wcap 0.3266; sd 0.4331, SE 0.0402; fit 0.2786 / test 0.3797) |
| truth at rank 1 / 2–5 / 6–25 / absent | 32 / **13** / 13 / 58 |
| ceiling: truth at 2–5 moved to rank 2 (rank 1 locked) | **+1.467 units = +0.0126 MRR = +0.0029 board** |
| ceiling: truth at rank 2 moved to rank 1 | +3.000 units = +0.0060 board |
| ceiling: both | +4.467 units = +0.0089 board |
| one rank-2 rescue / one rank-1 break | +0.500 / −0.500 units |

Conversion as in `t12_tail.md`: r2w's **+2.0 bench units = +0.004 board** (MAIN_RESEARCH_1211 line 38), so
1 unit = 0.002 board and units/116 = bench MRR. **A perfect 2–5 reorder is worth +0.0029 board** — under the
board's own run-to-run noise — so this arm needed to be a rank-1 rule to matter, and it is not.

## Why the signal cannot work here (measured, not argued)

| diagnostic | value |
|---|---|
| window formula homogeneity, ranks 1–5 | **116/116 lists are a single formula** (also 1–2 and 2–5) |
| Spearman(cov_truth, truth_rank), truth in top 10, n=53 | **−0.269** (wrong sign; per-cfg −0.03 … −0.44) |
| truth at 2–5 out-covers the incumbent rank 2 | **4 of 14** (ties 8, loses 2); gaps +0.015, +0.017, +0.018, +0.042 |
| rank-1 lists where some 2–5 candidate out-covers the leader | **15 of 31** (gap > 0.05 on 4) |
| truth is the coverage argmax of ranks 2–5 | 6 of 14 |
| coverage vs #predicted fragments (capacity) | Spearman −0.139; mean coverage 0.39 / 0.43 / 0.45 across the three smallest size quintiles, 0.32 in both largest |

Because every window is one formula, this signal is only ever asked to separate **isomers** — exactly the axis
`an_iso75.md` found formula-level subformula sets cannot resolve, and the scorer's own separation on real
isomers here is a ±0.00–0.04 coverage gap. Six scorer configurations (default, BASELINE sqrt/10 mDa, one-bond,
w2=1.0, 2 mDa, no H-shifts) were priced: band gap positive on 1–5 of 14 lists, rho −0.03 … −0.44, rank-1
breaks 13–16, arm price 0.0 … −0.3. **No cfg rescues it**, which rules out "we used the wrong MetFrag-lite".

**Signed-direction control.** Promoting the *lower*-coverage candidate instead is also null-to-negative:
2–5 reorder −0.500 units (61 fires, 1 up / 4 down, p=0.912), rank-1 swap −0.500 (p=1.000). The signal carries
no information in either direction; the negative verdict is not a sign error.

## Idea 1 — coverage as a **gate on the shipped rank-1 swap** (the deployment-relevant tie-break). Rejected.

The shipped cell 41 fires only where four neural models agree the challenger beats the leader; coverage can
veto a fire when the challenger explains less of the spectrum than the leader (a physical-plausibility test the
neural scores do not encode). Exact change, inside `_c2_neural` after `(m1, m2), c = pick` (line 179):

```python
        c1, c2 = _c2_cov(mid, [lead, c])         # share of MS2 intensity explained by <=2-bond fragments
        if not (c2 >= c1):                       # challenger must explain at least as much as the leader
            st['cov_blocked'] += 1
            continue
```

plus, after `_c2_chem()`:

```python
_C2FRAG = None
def _c2_cov(mid, smis, g=None):
    """frag_rescore DEFAULT_CFG (untrained MetFrag-lite): share of the query's own MS2 intensity explained by
    0/1/2-bond-cleavage fragments. No training, no popularity, no truth. Returns one float per SMILES (nan = unparsed)."""
    global _C2FRAG
    g = globals() if g is None else g
    if _C2FRAG is None:
        import frag_rescore as _fr                 # ~300-line module, must be embedded like analog_core.py
        _fr.warmup()
        _C2FRAG = _fr
    row = _c2pd.read_parquet(_c2o.path.join(str(g['COMP']), 'test.parquet'),
                             columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz',
                                      'adduct', 'ionization_mode'],
                             filters=[('molecule_id', '==', mid)]).iloc[0]
    mz, it = _c2np.asarray(row.ms2_mzs, float), _c2np.asarray(row.ms2_normalized_intensities, float)
    k = min(len(mz), len(it))
    spec = [dict(mz=mz[:k], it=it[:k], adduct=str(row.adduct), prec=float(row.precursor_mz),
                 mode=1 if str(row.ionization_mode).lower().startswith('pos') else -1)]
    v = _C2FRAG.score_molecule(spec, list(smis), cfg=None, cache={})
    return tuple(_c2np.nan if x is None else float(x) for x in v)
```

**Price: −0.500 units = −0.0010 board** (the shipped swap nets +0.500 here; the gate zeroes it). The proxy
fires the shipped rule 3 times (arm a 0, b-nonweak 0, b-weak 3/3 — the caps are not binding here); of those,
the **only truth-bearing one is the one the gate blocks**:

| list | truth before swap | cov(leader) | cov(challenger) | gate | swap delta |
|---|---|---|---|---|---|
| BZUDVELGTZDOIG | rank 2 | 0.928 | 0.826 | **block** | +0.500 → 0 |
| PZTJXZKNTPCPJL | absent | 0.208 | 0.346 | pass | 0.000 |
| USEBIPUIVPERGC | absent | 0.422 | 0.519 | pass | 0.000 |

So on the only deployment-faithful sample available the gate removes the sole rescue of the 0.543's one
confirmed win (r2w = +0.004 board) and keeps both no-ops. The generic version of the same idea, priced as a
free-standing tie-break (`|fused window margin| ≤ τ` **and** `cov2 − cov1 ≥ δ`), is also dead: fit-selected
τ=0.05/δ=0 → 5 fires, **0.000 units, 0 up / 0 down**, control p=1.000; τ≥0.1 with δ=0 costs −0.5 to −1.0
(1 up / 3 down), i.e. it degrades into a random swap of the top two.
**Risk:** it is the only arm here that touches a shipped `+0.004`; blocking on a *recall-only* score would delete
the one fire-class the board has ever rewarded, and the 15/31 leader-out-covered lists show the gate's premise
("the leader explains the spectrum better") is false on half of the rank-1 population. Do not ship.

## Idea 2 — coverage reorder of **ranks 2–5**, rank 1 and 6–25 locked. Rejected.

Bubble a candidate at ranks 3–5 above an earlier 2–5 candidate when its coverage exceeds it by δ, iterating
i=1,2,3 and re-scanning after each move. Exact change, in `_c2_run` immediately after
`sub = _c2pd.read_csv(sub_path, …)` (line 225) and **before** the `_c2_swap` pass:

```python
C2_COV_D = 0.10        # coverage gap required to move a 2-5 candidate (fit-selected; 0.0 / 0.02 / 0.05 also priced)

sub = sub.assign(smiles=[';'.join(_c2_covsort(m, [t for t in x.split(';') if t]))
                         for m, x in zip(ids, sub.smiles)])

def _c2_covsort(m, L):
    if len(L) < 3:
        return L
    c = _c2_cov(m, L[:5])                          # same helper as Idea 1 (needs only ranks 1-5)
    for i in (1, 2, 3):
        j = max(range(i, min(5, len(L))),
                key=lambda k: c[k] if _c2m.isfinite(c[k]) else -9.0)
        if _c2m.isfinite(c[j]) and _c2m.isfinite(c[i]) and c[j] - c[i] >= C2_COV_D:
            L.insert(i, L.pop(j))
    return L
```

**Price: −0.217 units = −0.0004 board** (fit −0.133 / test −0.083), 46 of 116 lists fire, **0 rescues / 3
breaks**, control p=0.998 (random 2–5 permutation: +0.093 mean, +0.417 p95). The full δ grid, post-wcap:
δ=0 → −0.133 (99 fires, 2 up / 3 down), δ=0.02 → −0.250, δ=0.05 → −0.300, δ=0.10 → **−0.217** (46 fires,
0 up / 3 down). Pre-wcap: −0.383 / −0.417 / −0.467 / −0.383. Every cell is ≤ 0 in both halves; the jitter
control's fit-selected σ=0.02 is also negative (−0.203 units), so the base order is already locally optimal at
this window and there is no convexity to exploit. **Risk:** it buys 3 demotions of the truth for 0 promotions,
and the four lists where it *could* pay are exactly the four positive band gaps (+0.015 / +0.017 / +0.018 /
+0.042) — three of them below any δ that also removes the 3 breaks. The trade does not exist at any δ.

## What was not measured (open)

- `frozen_candidate_evidence.parquet` / `library_max` (library guard), ICE/GL member scores and their fused
  terms, PS-T VT state (`PSQ`, `_lib`, `_pk`, TOWER, pool parent spectra): absent for r5, so this bench is the
  r2w/r2b proxy, not the shipped post-STRAT list. The caps 15/30 are not binding on this proxy (3 fires).
- The 116-list bench holds 13 band lists and 32 rank-1 lists; a single rescue is ±0.5 units, so any future arm
  priced below ±0.5 here is a coin flip by construction, whatever its p-value.
- Feasibility was checked, not assumed: cell 41 already imports RDKit in `_c2_chem`, `test.parquet` carries
  `ms2_mzs` / `ms2_normalized_intensities` / `precursor_mz` (cell 33 consumes them), and coverage costs ~2 s for
  1114 candidate-spectrum cells after `warmup()` → ≈20 s for 10k cells inside the 400 s probe budget. The arms
  fail on price, not on plumbing.

## Artifacts

| file | what |
|---|---|
| `t13s_bench.py` → `work/t13s_bench.pkl` | 116 lists, wcap-faithful order, coverage for ranks 1–10 (1114 cells, quantiles 0.00/0.11/0.35/0.74/0.96) |
| `t13s_power.py` → `work/t13s_power.json` | signed diagnostics: rho, band gaps, rank-1 breaks |
| `t13s_price.py` → `work/t13s_price.json` | Ideas 1–2, both halves, shuffle + placement controls (1000 draws), jitter (5σ × 100) |
| `t13s_exp2.py` → `work/t13s_price_cap.json`, `work/t13s_nfrag.npy` | capacity bias + `metfrag_cap` reprice |
| `t13s_more.py` → `work/t13s_more.json` | window formula homogeneity, 6-config sensitivity, leader-blind veto (0 fires) |
| `t13s_defaults.py` → `work/t13s_defaults.json` | the three default rejections + reverse-direction control |
| `t13s_gate2.py`, `t13s_numbers.py`, `t13s_final.py` | the deployment gate on the 3 real fires; ceilings and base stats |

Measurements are leak-free: `frag_rescore` `DEFAULT_CFG` is untrained, no popularity enters, caches key on SMILES
only, and no rule reads `truth_skey` (only the scoring does).
