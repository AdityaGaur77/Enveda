DONE

## Defaults rejected

1. **Blacklist whole molecules using the saved feature.** Rejected: the saved values lack parent IDs, and removing a molecule is not removing a parent. The replay rebuilds supports and filters only their evidence.
2. **Rerun v69's ranker and forward models.** Rejected: provenance needs only `Engine.analogs` plus generation. No GLACIER/ICEBERG score or GPU was used.
3. **Use `bench_npc` or the MSG-train-free slice.** Rejected: that tests the closed GLACIER-memory channel. Engine-1 did not see these 234 identities; the open question is analog-library leakage, so all 234 remain in the denominator.

These choices are specific to v69's `SIM_SET`/`SIM_HIDE`, shard files, derivation hooks, and `an_mix`'s colder-library result. They are not another rank-1 sweep. The frozen 36-fire/W25/L4 arm was retained as a required reconstruction check.

## Verdict

**NO-GO for p524.** Parent support is not wholly explained by the two libraries or by close parent–truth similarity: each filter retains ten net winning swaps and +0.02137 offline MRR. But the project-specific 2% transfer estimate is only **+0.000427 board MRR**, about one-ninth of a single public rank-2→1 flip (+0.004). `an_gold` already bounds this rank-1-swap family at roughly −0.004…+0.004 on the board; this small, uncertain residual does not justify another arm or a GPU run.

## Results

Denominator = 234 v69-fair molecules. A fire swaps shipped ranks 1↔2; Δ = +0.5 for a rank-2 truth, −0.5 for a rank-1 truth, and 0 otherwise. CI = 20,000 molecule bootstraps, seed 261205.

| parent evidence retained | fires | W | L | ΔMRR@25 [95% CI] | board Δ at 2% transfer [scaled CI] |
|---|---:|---:|---:|---:|---:|
| all | 36 | 25 | 4 | **+0.044872** [+0.023504, +0.066239] | **+0.000897** [+0.000470, +0.001325] |
| cold: no `enveda-180` or `pluskal_ms2` parent | 15 | 12 | 2 | **+0.021368** [+0.006410, +0.038462] | **+0.000427** [+0.000128, +0.000769] |
| only parent–truth Tanimoto <0.7 | 21 | 13 | 3 | **+0.021368** [+0.006410, +0.038462] | **+0.000427** [+0.000128, +0.000769] |

The filters are separate, not cumulative. Cold retains 10/21 of the unfiltered net wins; Tanimoto also retains 10/21, despite a different firing set. The Tanimoto arm uses truth identity and is therefore a leak diagnostic, not a deployable rule. Board columns are the requested mechanical 0.02 scaling, not measured board intervals.

## Provenance

For each of the 36 originally fired molecules, the replay found the rank-2 nonzero-delta support matching its saved best score. There are **41 matched support instances, 36 unique parent structures, and 36/36 molecules covered**. A parent SID maps through `train_structs.sid → inchikey14`; provenance is the union of its `ingest_lib` values in `data/train.parquet`.

| library mentioned on matched parents | support instances |
|---|---:|
| riken | 33 |
| gnps | 32 |
| pluskal_ms2 | 28 |
| mona | 26 |
| msdial | 22 |
| massbank | 22 |
| drug_plus | 7 |
| masaryk | 1 |
| enveda-180 | **0** |

Counts are library mentions, not disjoint parents, so they sum above 41. `pluskal_ms2` is present on 28/41; no matched best support carries `enveda-180`. The cold filter conservatively removes a parent if its structure-level library union intersects either removed library.

## Reconstruction check and runtime

The full CPU replay processed 234/234 molecules in **1,414 s (23.6 min)**. The logged here-string needed four repairs: install `hooks_v1`, exclude the 875 selected query rows as `c04.py` does, keep supports molecule-local, and honor `dp_*`'s pool-only semantics while failing closed on missing engine-1 rows. With those corrections:

- every per-molecule fire matches the saved rule;
- all **388/388 valid top-two pool-candidate `dp_best_sim_nz` values match exactly** (0 mismatches at 1e-5);
- the all-parent arm reproduces **36 fires, W25/L4, +0.044872** before any filter is read.

Reproduce:

```bat
work\fiora_venv\Scripts\python.exe -u analysis\deepseek\an_parent.py
work\fiora_venv\Scripts\python.exe -u analysis\deepseek\an_parent.py --evaluate-only
```

The second command reuses the completed support replay. Machine results: `analysis/deepseek/work/an_parent_results.json`; per-molecule arms: `an_parent_rows.csv`; full replay log: `an_parent_run.log`. No Kaggle files were edited, pushed, or submitted.
