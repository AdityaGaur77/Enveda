# Big idea F — are the missing truths positional isomers of what the list already holds?

**Verdict: NO-GO. Realistic gain +0.003 to +0.006; the oracle ceiling of the single-move enumerator is
+0.019 to +0.034. The bar is +0.015.** The only variant that can reach the bar on paper is a *full*
positional expansion (all 20.8 % of positional relations, not the 8.07 % one move reaches) and it needs a
conversion rate no measurement supports.

Three numbers decide it, all measured on leak-free molecules:

- a single-substituent positional-isomer expansion of the top-3 candidates reaches the truth for
  **8.07 %** of molecules (timsTOF 7.80 %, truths genuinely absent from the list 4.44 %, same-formula-only
  lists 4.88 %);
- only **20.8 %** of truths are positional siblings of any top-3 member at all (timsTOF 15.1 %, absent
  truths 12.2 %) — two thirds to four fifths are a *different scaffold*;
- when the enumerator does reach the truth, the sanpier scorer (the model whose math the deployed neural
  cell uses) puts it at rank 1 in the augmented list **17.6 %** of the time (timsTOF 19.6 %; untrained
  MetFrag-lite: 2.6 %).

`0.42 (hidden class-3 share) × 0.081 (reach) × 0.176 (scorer) ≈ 0.60 %` of molecules promoted to rank 1
≈ **+0.006 MRR**. Inserting the best new isomer into a fixed rank-2 slot instead of replacing rank 1 gives
**+0.004**. Both are 2.5× to 4× below the bar.

---

## What was measured, and with what leak status

Everything below is **leak-free**: the population is `work/hardbench` — the 2,342-molecule sanpier
validation-split NP holdout plus the 590-molecule timsTOF stratum of the same split, pool window ±10 ppm
capped at 60 (all 2,932 keys are in `work/mist_ft_ds/excluded_ik14.txt`). No model is trained; the truth
structure is used only to score reach, and the one model used for step 4 (`best_validation_model.pt`)
never saw these molecules. The second population, `work/isobench/bench.json`, is leak-free by
construction (truth + up to 31 same-formula PubChem rivals ordered by documentation prior).

Two facts force the experimental design:

1. **The old class-3 proxy cannot be used.** The 4,243-row "public-train structures absent from the pool"
   population is a key-convention artefact: 4,241 of 4,243 are in the pool under the pool's
   tautomer-canonical `key`, and all 894 timsTOF rows carry an *identical SMILES string*
   (`big_identity.md`). Counting class 3 against `train.parquet`'s raw `inchikey14` manufactures missing
   truths. Nothing here relies on that comparison.
2. **Hardbench barely reproduces class 3** (3 % of molecules, not 40–45 %), because its pool windows are
   analogue-rich and short. So the class-3 population is built by **truth deletion**: take a leak-free
   molecule whose truth *is* in the window, delete the truth row, and ask whether the truth is a
   positional isomer of what remains. That is exactly "if this truth were missing, would enumerating the
   top-3 bring it back?", with no leak.

| tag | definition | n |
|---|---|---:|
| A | truth in the scored cap, truth row deleted (the intervention) | 2,798 |
| A/np | A, sanpier validation NP stratum | 2,298 |
| A/tims | A, timsTOF stratum (the instrument family of the hidden test) | 590 |
| C | truth inside the ±10 ppm window but **outside** the 60-candidate cap = genuinely absent from the submitted list | 90 |
| iso | isobench: truth deleted, list = 31 **same-formula** rivals | 1,475 |

---

## Step 1–2 — what the truth looks like next to the list it would be cut from

Per molecule: max Morgan-r2 Tanimoto truth ↔ same-formula list members, Murcko-scaffold equality,
side-chain multiset equality (Murcko decomposition), radius-1 atom-environment multiset equality (Morgan
count fingerprint, unfolded). Relation is classified on the **best same-formula top-3 member**.

| population | scaffold change | positional (same scaffold + same substituents, or same r1 env multiset) | no same-formula member in top-3 | median max Tanimoto |
|---|---:|---:|---:|---:|
| A (2,932) | 66.9 % | **20.8 %** | 12.3 % | 0.456 |
| A/np | 64.8 % | 22.3 % | 12.9 % | 0.509 |
| A/tims | 75.3 % | **15.1 %** | 9.7 % | 0.344 |
| C — truth genuinely absent | 82.2 % | **12.2 %** | 5.6 % | 0.435 |

Reading: the list usually holds the right formula (92.2 % of molecules have ≥1 same-formula member,
median 24 of them), but the truth is **not** usually a positional sibling of the best one — two thirds of
the time it is a different scaffold entirely, and on the timsTOF stratum it is 75 % different-scaffold and
only 15 % positional. Positional isomers concentrate where Tanimoto is 0.7–0.9: **59.6 %** positional and
25.5 % one-move reach in that band, versus 2.3 % positional below Tanimoto 0.3.

## Step 3 — the enumerator: reach and decoy load

`big_posiso_enum.py` moves each exocyclic single-bond substituent to every other ring atom of the same
ring that carries a hydrogen (valence repaired by RDKit sanitisation, stereo stripped). Products are
de-duplicated by canonical SMILES and filtered to those not already listed.

| population | reach from rank 1 | reach from top 3 | new isomers, rank-1 median (p90) | new isomers, top-3 median (p90) |
|---|---:|---:|---:|---:|
| A (2,888 ranked) | 5.44 % | **8.07 %** | 7 (49) | **24 (142)** |
| A/np | — | 8.14 % | 7 | 24 |
| A/tims | — | 7.80 % | 7 | 23 |
| C — truth absent | 3.33 % | **4.44 %** | 8 | 32 |
| iso (same-formula lists) | 1.83 % | **4.88 %** | 7 | 22 (111) |

Two calibrations matter:

- Of the 20.8 % of truths that *are* positional isomers of a top-3 member, only **30.1 %** are one
  substituent move away (np 28.9 %, tims 37.1 %); the rest need ≥2 moves or a ring-heteroatom /
  double-bond shift. So the 20.8 % relation share is an upper bound that a one-move enumerator realises
  at 8 %.
- The decoy cost is not small: 24 extra structures per molecule (142 at p90), i.e. the list roughly
  doubles, and every one is a same-formula, same-scaffold near-twin — the hardest possible dilution.

## Step 4 — can a cheap scorer rank the reached truth above its twins?

On the 233 molecules where step 3 reached the truth, we scored `{truth} ∪ {new isomers} ∪ {top-3
originals}` against the molecule's own spectra. Two scorer families: the untrained MetFrag-lite
(`frag_rescore`, `cfg=None` and `BASELINE_CFG`) and the sanpier spectrum-candidate model whose scoring
math the deployed neural cell uses (`ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt`, CPU,
leak-free checkpoint).
Sibling-only = truth + its positional twins; augmented = siblings + the top-3 originals.

| scorer | n | truth rank 1 among siblings | top-3 among siblings | truth rank 1, augmented | top-3, augmented | median augmented rank |
|---|---:|---:|---:|---:|---:|---:|
| MetFrag-lite (`cfg=None`) | 233 | 9.0 % | 28.8 % | 2.6 % | 18.5 % | 9 |
| MetFrag-lite (baseline cfg) | 233 | 9.0 % | 28.3 % | 2.6 % | 17.6 % | 9 |
| **sanpier neural** | 233 | **25.8 %** | 47.2 % | **17.6 %** | 38.6 % | **5** |
| sanpier neural, timsTOF only | 46 | 28.3 % | 60.9 % | 19.6 % | 50.0 % | 3.5 |
| MetFrag-lite, isobench | 72 | 20.8 % | 33.3 % | 4.2 % | 25.0 % | 8.5 |

Positional isomers are hard but not impossible for a spectrum model: the neural score picks the right
twin first once in four tries and puts it in the top 3 half the time; the timsTOF subset is the best case
(n = 46, so its interval is wide). That is the best conversion this angle can get — and it is still only
17.6 % of the 8 % the enumerator reaches.

## The GO/NO-GO number

Hidden class-3 share 0.42; 125 public molecules; one rank-1 promotion = +0.008.

| route | promoted molecules | gain |
|---|---:|---:|
| reach × MetFrag-lite augmented top-1 (2.6 %), replace rank 1 | 0.11 | +0.0009 |
| reach × MetFrag-lite sibling top-1 (9.0 %), insert at rank 2 | 0.38 | +0.0031 |
| reach × **sanpier** sibling top-1 (25.8 %), insert at rank 2 | 1.09 | **+0.0044** |
| reach × **sanpier** augmented top-1 (17.6 %), replace rank 1 | 0.75 | **+0.0060** |
| timsTOF: reach 7.80 % × sanpier sibling top-1 28.3 %, insert at rank 2 | 1.16 | +0.0046 |
| class-3-analogue reach (4.44 %, the honest rate) × sanpier augmented top-1 | 0.41 | +0.0033 |
| oracle: every reached truth promoted to rank 1 (8.07 %) | 4.2 | +0.034 |
| oracle on the class-3-analogue reach (4.44 %) | 2.3 | +0.019 |
| oracle: *every* positional relation (20.8 %), not just one move | 10.9 | +0.087 |

The realistic band is **+0.003 to +0.006**. To clear +0.015 the scorer needs a **44 %** top-1 rate among
reached truths — or **80 %** if the honest class-3-analogue reach (4.44 %, not the whole-population
8.07 %) is used. The best measured is 17.6 %.

---

# The three ideas

## Idea 1 — single-move positional-isomer expansion of the top-3 (the job's idea)
- **Mechanism**: for molecules with no library/analogue evidence, take the top-1/3 same-formula
  candidates, relocate each substituent to every other ring position (optionally shift ring double
  bonds), keep the formula, score the products with the existing scorer and let the best one into slots
  2–25. No new data, no new model, ~0.1 s/molecule of RDKit time, no Kaggle asset.
- **Oracle upper bound**: 8.07 % reach (hardbench) / 4.88 % (isobench) → **+0.034 / +0.021** if every
  reached truth became rank 1.
- **Realistic gain, with evidence**: **+0.003 to +0.006** (table above). Reach is capped by structure
  (only 20.8 % of truths are positional at all, only 30 % of those are one move away) and conversion is
  capped by scoring (17.6 % augmented top-1 for the best scorer measured).
- **Why it is different from what failed**: it adds *rows* from the list itself, needs no library and no
  trained re-ranker — the two things every failed arm needed. **But it is not genuinely new**: it is the
  same-mass half of the already-closed graft generator (`graft_iso` in `analysis/graft/`, reach 0.315
  from own-list parents, +0.040 offline, then 0.505–0.509 on the LB). This measurement explains that
  transfer failure: the offline win came from reach, the LB loss came from the scorer being unable to
  separate the generated twin from the incumbent. Do not re-open it as a generator.
- **Cheap offline test (RUN)**: the reach + decoy + scorer triple above. **NO-GO at +0.003–0.006.**

## Idea 2 — the "any positional move" ceiling (two-move expansion, ring-double-bond shifts)
- **Mechanism**: same idea with a richer move set — two substituent moves, ring double-bond / lactone
  re-arrangement, ring-atom identity permutations — so reach rises from 8.07 % toward the 20.8 % relation
  share (the fraction of truths that share scaffold *and* substituent multiset with a top-3 member).
- **Oracle upper bound**: 0.42 × 0.208 = 8.7 % of molecules → **+0.087** at perfect rank-1 promotion.
- **Realistic gain, with evidence**: this is the only variant with a path to the bar. At the measured
  17.6 % conversion, 20.8 % reach gives `0.42 × 0.208 × 0.176 = 1.54 %` of molecules promoted → **+0.015**
  exactly. Two measured penalties argue against that arithmetic holding: (a) the honest class-3-analogue
  reach is 12.2 %, not 20.8 %, and at that reach the bar needs a 30 % conversion rate; (b) the sibling
  set grows from 24 to hundreds per molecule (isobench is already 111 at p90 for one move), and the
  measured conversion falls as near-identical decoys multiply — MetFrag-lite drops from 9.0 % sibling
  top-1 to 2.6 % augmented, the same direction a two-move set would push the neural score. Expected
  **+0.005 to +0.010**, at the cost of a much larger dilution of ranks 2–25 (worth +0.037 in total).
- **Why it is different from what failed**: it is not different — it is the same generator family with a
  bigger move set, which is exactly the "generic generators (FRIGID)" and graft closure. The one thing it
  adds is reach, and reach was never the binding constraint in the closed arms.
- **Cheap offline test (< 1 day)**: extend `big_posiso_enum.py` with two-move moves and a ring-double-bond
  shift, rerun step 3 + step 4 on the same 2,932 molecules. GO only if reach ≥ 20 % **and** sanpier
  augmented top-1 ≥ 25 % (which together give +0.018). Not run: the decoy explosion makes the second
  condition implausible, and the measured one-move point is already 2.5× below the bar.

## Idea 3 — the honest reading: class 3 is a scaffold problem, not a substituent problem
- **Mechanism**: 66.9 % of truths (75.3 % on timsTOF, 82.2 % for genuinely-absent truths) differ in
  Murcko scaffold from *every* same-formula top-3 member. Nothing that edits a list member — positional
  moves, substituent swaps, double-bond shifts — can reach those; they need de-novo scaffold generation.
- **Oracle upper bound**: the positional fraction — 20.8 % of truths overall, 12.2 % for the harder
  genuinely-absent subset — is the entire addressable space of this angle: **+0.087** at a perfect ranker,
  but only for a generator that permutes the full substituent set (Idea 2), not an editor. For the
  one-move enumerator the matching ceiling is +0.034.
- **Realistic gain, with evidence**: zero from enumeration. Scaffold-level generators are all closed
  (FRIGID +0.002, graft 0.505–0.509, MS2Forge, generic generators); the one channel with headroom — a
  cross-mass analog retriever trained for Tanimoto neighbours — is a multi-day GPU build whose offline
  wins have never transferred.
- **Why it is different from what failed**: it is not a proposal; it is the bound that says why the
  previous three generator attempts failed and why a fourth would fail.
- **Cheap offline test**: the relation table above is the test (leak-free, exact).

---

# What to do with this

1. Do **not** spend an LB slot on the single-move enumerator, in any variant. The number is
   +0.003–0.006 and the mechanism is inside the closed graft family. The only variant with a path to the
   bar (Idea 2) needs ≥ 20 % reach at ≥ 25 % conversion; neither is measured and the decoy growth argues
   against both. If it is ever built, its GO/NO-GO is exactly the step 3 + step 4 pair above.
2. Keep the relation table: it is the first exact statement of *why* class 3 resists list-derived edits —
   two thirds to four fifths of the truths are a different scaffold from anything in the list.
3. If anything from this angle is kept, keep only the **diagnostic**: max Tanimoto(truth, list) is a
   near-perfect gate for positional relations (59.6 % positional and 25.5 % one-move reach in the
   0.7–0.9 band vs 0.3 % below 0.3). It is oracle-only (it needs the truth), so it is not deployable —
   but it reproduces the graft study's finding that only analogue-rich molecules (best-parent Tanimoto
   ≥ 0.7 → dR 0.41–0.48) give a generator anything to work with.

## Files
- `big_posiso_rank.py` → `work/posiso_fusrank.parquet` (per-molecule fused rank; the class-3 selector)
- `big_posiso_stage12.py` → `work/posiso_stage12.json`, `work/posiso_stage12_rows.json` (steps 1–2)
- `big_posiso_stage2.py`, `big_posiso_stage2b.py` (relation tables)
- `big_posiso_enum.py` (the enumerator), `big_posiso_stage3_full.py` → `work/posiso_stage3.json` (step 3)
- `big_posiso_stage4.py` → `work/posiso_stage4.json` (step 4, MetFrag-lite, 2 configs)
- `big_posiso_stage4b_prep.py`, `big_posiso_stage4b.py` → `work/posiso_stage4_neural.json` (step 4, sanpier)
- `big_posiso_iso.py` → `work/posiso_iso_reach.json`, `work/posiso_iso_stage4.json` (isobench replication)
- `big_posiso_summary.py`, `big_posiso_summary2.py` (the gain arithmetic above)
