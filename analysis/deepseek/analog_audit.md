# ANALOG AUDIT — CONFIRMED at **+0.0937**: the analogue vote is leak-free and the deployed weighting is stronger than the benched one

Read: `TASK_ANALOGAUDIT.md`, `analog.md`, `absent.md`, `HANDOFF.md:1237-1331/2542`; the
`analysis/deepseek/analog_*.py`/`aa_*.py` scripts and `work/analog_*`/`work/aa_*`;
`kaggle/p514-kz/casmi26-p514-kz.ipynb` (the `_NNET` block, cell 17 and `run()`);
`analysis/formulainj/_frozen/cells/f47.py` (the competition `metric_identity`);
`work/n1c/report.json`; `analysis/siteloc/build_lib.py`.

## Verdict: **CONFIRMED** — deployed variant **+0.0937** (author's +0.0877 reproduced exactly)

The claim survives every attack I could make. The leak audit is clean under the exact competition
metric and under an independent salt/charge/isotope/multi-component/tautomer normalisation
(**0 / 6,000** retained neighbours are the truth under any identity). The deployed notebook choices
(`[M+H]+`/`[M-H]-` only, `cos^4`, `sum` over 5 edges) re-measure **better** than the benched arm:
mrr5 **0.2639**, gain **+0.09368** (net of the +0.0048 base: **+0.0889**, 95 % bootstrap CI
**+0.072 … +0.106**), truth top-5 **61 %**, median rank **2**. The benched arm is reproduced
exactly (`rank_any_e1_max` mrr5 **0.2470** → **+0.08768**).

Two limits are **scope, not refutation**:

1. **The frozen `_NNET.run()` only reorders the 25 candidates already in the submission.** The
   measured +0.0937 reranks the **tier** (truth at median rank 622) and merges the top 5 slots.
   That is `analog.md`'s proposed change, not a property of the current `submission.csv`.
2. **Hidden-set analogue density is the only unmeasured input.** The bench's neighbours are 92 %
   the query's own `enveda-180` batch; the public test is 100 % `enveda-180` and *hotter*
   (distinct-analogue top-1 median 0.947 vs 0.923), so the bench is conservative *if* the hidden
   set is public-test-like. The cold tail is measured and inert: 17/100 bench queries with no
   analogue ≥ 0.30 gain **0.0000**.

---

## 0. What was measured, and the exact numbers

| check | result | verdict |
|---|---|---|
| 1. leak: exact competition metric identity (InChIKey-14 + heavy-atom composition), plus desalting/uncharging/isotope-stripping/independent tautomer canonicalisation, truth vs all 6,000 retained neighbours | **0 / 6,000** exact identities; 0 same canonical key; 0 same desalted parent; 0 multi-component (0/5,469); 0 isotopic; 33 charged, none identical | **CLEAN** |
| 2a. same-batch selection | **92.2 %** of top-5 neighbours are the query's `enveda-180` batch; **81/100** queries have all top-5 from `enveda-180`; top-1 is 92/100 `enveda-180`; the library is 66 % `enveda-180` | **batch effect, but the right batch** |
| 2b. public-test analogue density | 80/80 self-match; self key **80/80 `enveda-180`**; distinct-analogue top-1 median **0.947**, **82.5 % ≥ 0.85**, median **11** distinct keys ≥ 0.85 | **test is hotter than the bench** |
| 2c. cold tail | 17/100 bench queries with best distinct analogue **< 0.30** gain **+0.0000**; 22 in 0.30-0.45 gain +0.0535 | **floor measured** |
| 3. deployed variant (same adduct, `cos^4`, `sum`) on the same 6,000 neighbours | mrr5 **0.2639**, gain **+0.09368** (net **+0.0889**, 95 % CI **+0.072 … +0.106**), truth top-5 **61 %**, median rank **2** | **holds / improves** |
| 4. existing N-1c on the main list | `work/n1c`: np d **-0.0004** [-0.0017, +0.0010], tims d **+0.0007** [-0.0027, +0.0044] | **inert; the tier is the new scope** |
| 4b. is the gain already in the frozen stage? | `_NNET.run()` parses `submission.csv`, reranks **that** list, checks `sorted(verified[m]) == sorted(lists[m])`, and writes a **permutation** — it cannot add a tier candidate | **tier rerank is a change, not frozen behaviour** |

---

## 1. Leak audit — the author's exclusion is correct and survives stronger normalisation

The competition's `metric_identity` (frozen `f47.py`) is:

```python
(canonicalize_smiles_to_ik14(smiles), heavy_atom_composition(smiles))
# stereo removed *before* TautomerEnumerator.Canonicalize, then InChIKey[:14]
```

The author's `skey` is the same stereo-stripped tautomer-canonical InChIKey-14. The only question
is whether it was compared to the right key. It was: the truth's canonical key equals the
population `sanpier_key` **100/100** (and equals the raw library `key` **0/100** — the two are
different strings for all 100, which is why the author needs *both* guards), so the exclusion
`skey(neighbour) == sanpier_key` is the correct comparison, and the `lk == tk` prefilter
(line 176 of `analog_neighbors.py`) removes the truth's own library group before top-`PRE`
selection.

I recomputed, for all 6,000 retained pairs:

- exact `(ik14, heavy_atom_composition)` equality: **0**;
- same stereo-stripped tautomer-canonical InChIKey-14: **0**;
- same **desalted + uncharged + isotope-stripped + tautomer-canonical** InChIKey-14: **0**;
- neighbour SMILES: **0/5,469 multi-component**, **0/5,469 isotopic**, **33 charged** (none is
  the truth after uncharging).

This closes the salt / counter-ion / charge / isotope / multi-component / tautomer holes the task
listed. The author's constitution audit was sufficient.

## 2. Selection bias — the bench is an `enveda-180` series, and the public test is an even hotter one

### 2a. Same source/ingest batch

| neighbour set | `enveda-180` | `pluskal_ms2` | `gnps` | other |
|---|---:|---:|---:|---:|
| all 6,000 pairs | 4,903 (81.7 %) | 658 | 363 | 76 |
| top-5 (500 pairs) | **461 (92.2 %)** | 18 | 15 | 6 |
| top-1 (100 pairs) | **92** | 3 | 3 | 2 |

81/100 queries have **all** top-5 neighbours from `enveda-180`; 2 queries have no `enveda-180`
neighbour at all. The library itself is 66 % `enveda-180` by key, so the batch is over-represented,
but it is also the batch the bench is drawn from: the `big_depth` truths are held-out class-3
timsTOF compounds, and `HANDOFF.md:1314-1315` describes the hidden class 3 as *Enveda dark NPs on
timsTOF*. Same-batch analogues are the real condition, not a foreign one.

The one thing the batch does **not** tell us is how a query from a different series behaves. That
is measured separately by the public test (below) and by the cold tail (17/100, gain 0).

### 2b. The public test is not colder — it is hotter

`analog_testq.txt` reported top-1 cosine **1.0** for all 80 test molecules, which is the self
match, not an analogue. Dropping the self key and every key within Tanimoto 0.95 of it
(`aa_testq2.txt`, `aa_nbcount.txt`):

| | bench (100 truths) | public test (80 queries) |
|---|---:|---:|
| top-1 **distinct** analogue, median | 0.923 (p10 0.806, min 0.678) | **0.947** (p10 0.82) |
| share distinct top-1 ≥ 0.85 | 79 % | **82.5 %** |
| share distinct top-1 ≥ 0.90 | 59 % | **70 %** |
| distinct keys ≥ 0.85 per query, median | 3 (max 60) | **11** (max 60) |
| pairwise Tanimoto among ≥ 0.85 keys | — | 0.336 |
| self key source | 100/100 `enveda-180` | **80/80 `enveda-180`** |

The public test is 100 % `enveda-180` (80/80 sampled), self-matches the library, and has a
*higher* distinct-analogue cosine and *more* distinct close analogues than the bench. If the
hidden set is the public-test population, the bench is conservative on analogue density, not
optimistic. The bench is also the *right tier*: its truths sit at median rank 622, i.e. in the
hidden set's **38.8 % absent bucket** (`absent.md` §0), not among already-solved molecules.

### 2c. What the bench truth is, and why the self-match does not flatter the number

For each truth I compared its query spectra with the spectra of **its own key** in
`work/siteloc/lib.npz` (built from `train.parquet` only — `analysis/siteloc/build_lib.py`):

| self modified cosine | n |
|---|---:|
| ≥ 0.999 | **96 / 100** (median 30 matched peaks, min 18) |
| 0.8-0.999 | 0 |
| < 0.6 | 4 — **all sodium/multimer-only queries** (`[M+Na]+`/`[2M+Na]+`/`[2M+H]+`); none has an `[M+H]+`/`[M-H]-` spectrum, and 2 (`OHZSTKCPOINSIY`, `XBPKJKMXFHIDCP`) have only `[2M+Na]+`, which is absent from the siteloc library |

This is a duplicate-spectrum property of the bench construction: the queries are train rows, so
the library contains a cosine-1.0 entry for the truth. `analog_neighbors.py` excludes that entry
(`lk == tk`) and then drops canonical variants; therefore the bench's +0.0937 is measured on
**analogue-only** edges (top-1 analogue median 0.923, a different compound). The self-match is
not part of the measured gain and does not inflate it.

Those 4 are **all sodium/multimer adducts**, which the deployed `_NNET_ADDUCTS = ('[M+H]+','[M-H]-')`
restriction cannot search, and they are also the coldest (best distinct analogue Tanimoto
0.18-0.31); they gain **exactly 0.0000**. That is the measured floor, and part of it is an
adduct-coverage defect rather than analogue coldness.

## 3. The deployed variant holds — and is slightly stronger

The notebook's `network_scores_net` uses `[M+H]+`/`[M-H]-` only, same-adduct edges, `weight =
cos ** 4`, and **sums** over the five library edges. The bench used any of 10 adducts, linear
`cos`, and **max** over the five. I re-scored the same 6,000 neighbours on the same tier windows
with each combination; `rank_any_e1_max` reproduces the published **0.2470** exactly.

| arm | mrr5 | gain | truth top-5 | median rank |
|---|---:|---:|---:|---:|
| benched: any adduct, `cos`, `max` | 0.2470 | +0.08768 | 60 % | 2 |
| any adduct, `cos^4`, `max` | 0.2491 | +0.08841 | 60 % | 2 |
| any adduct, `cos`, `sum` | 0.2628 | +0.09330 | 62 % | 2 |
| **deployed: same adduct, `cos^4`, `sum`** | **0.2639** | **+0.09368** | **61 %** | **2** |
| deployed, any adduct, `cos^4`, `sum` | 0.2656 | +0.09427 | 64 % | 2 |
| base spectrum model | 0.0135 | +0.00479 | 4 % | 622 |

Bootstrap (4,000 molecule draws): delta mrr5 **+0.2504 [+0.2029, +0.2978]**, gain net of the base
**+0.0889 [+0.072, +0.106]**, `p(Δ≤0)=0.000`. The adduct restriction costs a little; the `cos^4`
and `sum` more than repay it. **The deployed weighting is not the weakness.** (Gain is the author's
`0.4 · (796/897) · mrr5`; the two constants are carried through unchanged.)

The one piece still not exactly re-built is the notebook's **consensus** library (8 train rows
merged per `(ik14, adduct)`, 0.01 Da max binning, top **120** bins) vs the bench's
`work/siteloc/lib.npz` (at most 3 spectra per `(key, adduct)`, top **30** peaks). More peaks and
a consensus raise the cosine of a true analogue and are unlikely to remove a structural
neighbour; I did not rebuild the 2.5 M-row library. This is the author's own §6 caveat and
remains open.

## 4. The existing N-1c is inert, but the frozen `_NNET` stage cannot deliver the gain as written

`work/n1c/report.json` (the public-data replay) says the N-1c library/graph rerank is inert on the
**main list**: np `d = -0.0004 [-0.0017, +0.0010]`, tims `d = +0.0007 [-0.0027, +0.0044]`;
all tau/lambda/top-k variants are within ±0.008. So the new channel is not a duplicate of an
effective main-list N-1c, and the author's decision to measure the **deep tier only** is the right
scope.

The implementation boundary is sharper. The frozen `_NNET.run()` (notebook lines 1654-1724):

```python
lists = _nnet_parse_submission(before)      # the 25 candidates already in submission.csv
output = rerank_net(lists, graph, lam, ...) # network_scores_net + rerank_lists
...
if any(sorted(verified[m]) != sorted(lists[m]) for m in lists):
    raise ValueError("candidate permutation check failed")
```

It is a **permutation of the submitted 25**. The bench truth sits at median rank **622** of a
median **14,034-row** tier window, i.e. outside those 25; the +0.0937 comes from reranking the
**tier** and taking the top 5 of the reranked list into the merge positions **2, 4, 6, 8, 10**
(the 1/2, 1/4, 1/6, 1/8, 1/10 slots the `mrr5` arithmetic scores). That is `analog.md`'s proposed
step, not behaviour the frozen notebook already has. It is a real, cheap change (the tier window
is a few thousand rows and the analogue score is a sparse Tanimoto sum), but the +0.088 is **not**
a property of the current `submission.csv` until it is added.

This is scope, not arithmetic: on the same candidate pool the rerank is worth +0.0937, and the
N-1c result shows the main-list rerank is not doing it.

## 5. What this does and does not establish

**Establishes**

- The neighbour lists are leak-free under the exact competition metric, including salts, charges,
  isotopes, multi-component SMILES and independent tautomer canonicalisation (**0/6,000**).
- The deployed notebook arithmetic (`[M+H]+`/`[M-H]-`, same adduct, `cos^4`, `sum`) **holds** on
  the bench: **+0.0937** [+0.072, +0.106], not a collapse to the +0.015 bar.
- The public test is an `enveda-180`, analogue-rich population, **hotter** than the bench by both
  top-1 distinct cosine (0.947 vs 0.923) and count (11 vs 3 keys ≥ 0.85).
- The existing N-1c main-list rerank is inert, so the tier is a genuinely new scope.
- The measured floor is explicit: 17/100 cold queries gain 0, and the 4 sodium/multimer-only
  queries gain 0.

**Does not establish**

- That the current frozen `submission.csv` already moves. `_NNET.run()` only reorders the 25; the
  +0.0937 needs the tier rerank + 5-slot merge to be deployed.
- That the hidden **dark-NP** subset is as analogue-rich as the bench. Every bench truth has an
  `enveda-180` neighbour (92 % of top-5); a dark query from another series has no measured
  density. The 17 cold bench queries are the closest proxy and gain 0.
- The consensus-library build (8 rows / 120 bins). The weights hold on the 30-peak siteloc
  library; the 120-bin consensus could shift the neighbour set slightly.

## 6. Recommendation

Carry **+0.0937** as the deployed-variant number, with the two scope lines attached:

- **Deploy the tier rerank and the 5-slot merge, not the frozen reorder.** The frozen `_NNET`
  stage cannot surface a truth at rank 622; applying `rerank_net` to the tier window and taking
  the top 5 is the step that produces the number. Budget it as a change, and keep the current
  permutation guard as the rollback.
- **Gate on analogue density.** Apply the 5-slot merge only when the best distinct library
  modified cosine is ≥ the bench p10 (0.806) *and* the nearest distinct analogue Tanimoto is
  ≥ 0.45. That is the 61 % bucket (T ≥ 0.45) that carries 87 % of the gain; the 17 cold queries
  (T < 0.30) contribute 0 and only risk evicting a real candidate.
- **Widen the adduct set before shipping.** The `[M+H]+`/`[M-H]-` restriction costs 4/100 bench
  truths outright: all four sodium/multimer-adduct queries (`[M+Na]+`, `[2M+Na]+`, `[2M+H]+`) are
  unserved, and two of them have no siteloc entry at all because `[2M+Na]+` is not in the library
  build. The any-adduct arm scores higher (+0.09427 vs +0.09368); the `cos^4`/`sum` weighting
  already protects against the noisier adducts.

Do not quote +0.088 as a board move yet; quote it as a **tier-level +0.0937** with the deployment
step and the density gate named.

---

## 7. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/aa_leak.py       # check 1: metric identity + parent normalisation
py -3.14 -X utf8 analysis/deepseek/aa_selfmatch.py  # check 2b: truth vs its own library key
py -3.14 -X utf8 analysis/deepseek/aa_testq2.py     # check 2c: distinct-analogue density, public test
py -3.14 -X utf8 analysis/deepseek/aa_nbcount.py    # check 2c: bench analogue counts (3 vs 11)
py -3.14 -X utf8 analysis/deepseek/aa_rescore.py --workers 4   # check 3: deployed variant
py -3.14 -X utf8 analysis/deepseek/aa_slices.py     # check 2c/4: gain by analogue bucket
py -3.14 -X utf8 analysis/deepseek/aa_ci.py         # bootstrap CI for the deployed arm
```

Artefacts: `analysis/deepseek/work/aa_leak.txt`, `aa_selfmatch.txt`, `aa_testq2.txt`,
`aa_nbcount.txt`, `aa_rescore.txt`/`.csv`, `aa_slices.txt`, `aa_ci.txt`, and the parquet/json
siblings.

Files read: `analysis/deepseek/analog.md`, `TASK_ANALOGAUDIT.md`, `absent.md`,
`HANDOFF.md:1237-1331/2542`, `work/n1c/report.json`, `analysis/deepseek/work/analog_*` and
`work/aa_*`, `work/siteloc/{lib.npz,keys.parquet}`, `analysis/siteloc/build_lib.py`,
`data/train.parquet`, `data/test.parquet`, `kaggle/p514-kz/casmi26-p514-kz.ipynb` (`_NNET`
cell + `run()`), `ext/ahmedberatozer__casmi26-pubchem-tier/pc_{mass,off,smiles}.npy`,
`ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy`.

**No files outside `analysis/deepseek/` were modified; no Kaggle, web, push or submit action was
taken.**
