NO-GO as an offline price — the r5 clean bench has zero reach (no list has an example molecule at rank 1), so only the board can judge it; a library-guarded, self-tested cell is ready if a spare slot is spent.

# c13_pex — published-example exclusion on rank 1

Idea (abhishekgodara D765296, holdout +0.0033 CI [0, +0.0083] in the cosmorin ledger, rank 1 allowed to move; mechanism never described by the author): if rank 1 is one of the 250 `enveda-np-examples` molecules, move it down.

## What the data says

| check | result |
|---|---|
| np-examples in train.parquet | 250 IK14 (1,184 spectra), 266 keys with tautomer-canonical keys added |
| r5 clean 116: truths that are examples | 0 |
| r5 clean 116: truths in train.parquet at all | 0 (r5 is fully off-train, like the hidden set) |
| r5 clean 116: lists with any example in the top 25 | 1 |
| r5 clean 116: rank 1 is an example | **0 → price = 0 fires, 0.00 units** |
| visible test.parquet | enveda-180 train rows (known); precursor overlap with examples 4/490 = chance. Says nothing about the hidden set. |
| does p531wcap exclude examples anywhere? | no (cell 33 reads them only for a commit-run logit check) |

So the bench cannot price it. This is a membership idea, like N1C, that only the board can judge (lesson 4 in MAIN_RESEARCH_1211).

## Why it could still be real on the hidden set

- Hosts (Data page): the examples are "deliberately common and appear in other libraries too". The PubChem popularity prior and the external libraries both lift common molecules. A public 0.514 stack ranks them top-1 on 207/250 of their own spectra (D765703). On a hidden NP whose formula matches a common example, that example can take rank 1 by popularity alone.
- If the hidden set excludes the examples (not stated by the hosts), every such rank 1 is wrong.

## Risk control built into the cell

- **Library guard (C2_LIB_GUARD 0.825):** a list keeps its leader when its library match is strong. If a hidden molecule really is an example, its own same-instrument timsTOF spectra are in train, so its library match should be high and the guard protects it. The rule only acts where an example sits at rank 1 without strong spectral support.
- Skips lists that the c2 swap already changed. Cap 15, weakest library evidence first. The new rank 1 is the first non-example candidate. The old leader goes to rank 2, so a wrong demotion costs 0.5 RR, not 1.0.
- Atomic write, multiset asserts, and a fail-closed guard in the rerun. The commit run does nothing.

Self-test `work/c13_pex_test.py` (4-molecule fixture, real example SMILES): it fires on the example leader, keeps the library-guarded list, keeps a non-example leader, skips a c2-moved list, and skips a second example at rank 2. Result: **ok**. The patched cell 41 compiles.

## Build (only if a spare slot is spent; board-only, expected 0 to +1 flip, sign unknown)

`python kaggle/tools/mkprobe.py p531wcap p531px 41 "<old>" "<new>"`

- cell index: **41** of `kaggle/p531wcap`
- old text: the cell's last block:

```
if __name__ != 'c2_test':
    try:
        _c2_run()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[c2] unexpected error: submission.csv left as the 0.527 wrote it', flush=True)
```

- new text: that same block followed by the full content of `analysis/deepseek/work/c13_pex_cell.py`.
- Needs: the notebook global `COMP` (cell 33 already uses `COMP / 'train.parquet'`). No new dataset.
- Read the log: `[px] examples 266 | eligible N | firing K`. If `eligible` is 0, the probe is a byte-identical copy of wcap: do not submit it. If `eligible` is over ~15, the cap binds; note how many.
