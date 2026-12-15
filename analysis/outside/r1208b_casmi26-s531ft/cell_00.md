# 🧪 CASMI26 · Public LB **0.531** | Neural Rank-1 Swap on ICE-blind Lists

**✅ Verified public LB: `0.531`.** Version 1 of this notebook scored **0.531**. This version only adds documentation: all 40 code cells are
byte-identical to the scored version (code sha256 `07632c133d39…`). Every input is public.

## 📈 Where the 0.531 comes from

| Step | Public LB | Change |
|---|---|---|
| [jnliang · e160](https://www.kaggle.com/code/jnliang/casmi-e160-0524-strat-keep1-6p-h1n1) | 0.526 | the base: vanilla formula-consensus overlay + AN2 + 6-model KEEP1 isomer fusion + STRAT |
| + analog `TOP_NEIGHBOURS` 8 → 12 | 0.527 | [yunlong's v111](https://www.kaggle.com/code/yunlong/casmi26-v111-v524-nb12) knob, one line in the embedded `analog_core.py` |
| **+ neural rank-1 swap** (last cell, new) | **0.531** | **+0.004**: rank 1 may change on lists the spectrum simulators cannot see |

## 🧠 What is new: the neural rank-1 swap

The e160 fusion re-sorts ranks 2-25 inside same-formula groups and **locks rank 1** (`KEEP1`). That lock is right where ICEBERG and GLACIER score the
list. But on **ICE-blind lists** (negative mode, adducts the simulators do not support, molecules over the simulation budget), rank 1 is never
checked against a spectrum simulator at all.

The last cell looks at exactly those lists and asks the four neural scorers that e160 already ran (nothing is recomputed):
**V10 forward-fragmentation, V9, V7 CrossPhys and V11 isomer cross-attention**.

- 🔍 **Challenger:** a candidate in the final top 25 with the **same formula** as the leader and a different InChIKey-14.
- 🤝 **Agreement rule:** **all four** scorers must rank it above the leader (z-scores over the top 25). The list's margin is the weakest of the four margins.
- 🎯 **Cap:** only the **15 lists (of 400) with the largest agreed margin** change. There the challenger takes rank 1 and the old leader rank 2;
  every other rank and every other list stays exactly as e160 wrote it.
- 🛡️ **Guards:** lists with a strong library match (`library_max >= 0.825`) are skipped; any error, missing state, no fire or a late session leaves
  `submission.csv` byte-identical; every changed row keeps its set of candidates (no duplicates, nothing dropped).

The only other edit to e160 is one line in its fusion cell that exports the member scores (`_C2_E160_STATE`) for the swap cell to read.

## 🧭 Pipeline at a glance

```
spectra ─► candidate retrieval + rerank (V66AG lineage, virtual tier, analog channel with 12 neighbours)
        ─► e160 cell: formula-consensus overlay · AN2 rank-2 analog · 6-model KEEP1 isomer fusion
        ─► STRAT (weak lists back to the pre-overlay order)
        ─► 🆕 neural rank-1 swap (ICE-blind lists, 4/4 agreement, top 15)
        ─► submission.csv (25 ranked structures per molecule)
```

## 📊 Board-measured notes

- The swap is worth **+0.004** on the public board (0.527 → 0.531): about half a public molecule, net.
- `TOP_NEIGHBOURS = 16` scores the same **0.527** as 12: the neighbour knob is saturated at 12.

## ▶️ How to use

- **Submit:** Output tab → *Submit*, or copy the notebook and submit your copy. Copies of this code reproduce the score exactly.
- **Commit runs are a fast dry run:** on the visible test the notebook only checks its cells, so the commit output is a placeholder. The competition
  rerun on the hidden test runs the full pipeline (GPU T4 x2, inside the 9 h limit).
- **Change the swap:** `C2_CAP` (lists that may change, 15), `C2_LIB_GUARD` (0.825) at the top of the last cell.

## 🙏 Credits

This notebook stands entirely on public work. Thank you all:
- **jnliang**: the [e160 notebook](https://www.kaggle.com/code/jnliang/casmi-e160-0524-strat-keep1-6p-h1n1) and the V7/V9/V10/V11 scorer datasets.
- **yunlong**: [`TOP_NEIGHBOURS = 12`](https://www.kaggle.com/code/yunlong/casmi26-v111-v524-nb12).
- **omerfarukmerey** (STRAT, 0.524), **José Pedro Solano** and **dennis6886** (V66AG pipeline, analog channel, LightGBM weights),
  **koushikrudra** (AN2), **kozykappa** (ICE+GL fusion studies), **jiyuhao1213** (`FUSE_KEEP1`), **adityaraj0612**, **ahmedberatozer**
  (ICEBERG, GLACIER datasets), **ishankarnick** (x1full scorer, virtual tier), **dmitriigluzdov**, **taeyangg4**, **samartalwar**, **bgunshui**
  and **popwenman** (`casmi26-scorer-train-v80`).

Upvote the upstream notebooks too if this one helps you. 🚀

---
