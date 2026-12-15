## 📜 Upstream notes: jnliang's e160 (LB 0.526), kept as written

### 6-Paradigm All-Polarity Neural-Physical Fusion + Selective Reranking (H1N1)

**Verified Public LB: `0.526`** (`+0.002` over the `0.524` verbatim baseline, **0 private inputs** — all 23 attached datasets + `popwenman/casmi26-scorer-train-v80` are 100% public!). Version 1 achieved `0.526`; Version 2 only adds this documentation banner while keeping all 39/39 code cells byte-identical.

### What Moved the Score (`0.524 → 0.526`, `+0.002`)
1. **Selective `weak/restpos` Protection (`0.524 STRAT`)**: Preserves the exact `submission_pre_overlay.csv` snapshot on the `weak/restpos` stratum (`library_max < 0.825`, external library left Rank 1 unchanged, positive-mode only), and applies late reranking strictly to the `nonweak` stratum (including all negative-mode and dual-mode molecules).
2. **Untouched Vanilla `formula_consensus` + 6P-Scored `AN2` (`share=0.5`) + `FUSE_KEEP1=True`**: Eliminates cross-formula Rank-1 disruption while protecting Rank 1 during same-formula isomer fusion.
3. **6-Paradigm All-Polarity Isomer Fusion (4 Newly Open-Sourced Neural-Physical Models + `ICEBERG 2.1` + `GLACIER H1N1`)**:
   - Positive-mode covered: `[ICEBERG 0.25, GLACIER(H1N1) 0.25, V10-FwdFrag-GPS-Rearrange (2-seed) 0.22, V9-FwdFrag 0.10, V7-CrossPhys 0.10, V11-MultiSpec-IsomerCrossPhys-GPS (2-seed) 0.08]` (sum = `1.00`).
   - Negative-mode / `ICE+GL`-blind: `[V10-FwdFrag (2-seed) 0.48, V9-FwdFrag 0.22, V7-CrossPhys 0.16, V11-IsomerCrossPhys (2-seed) 0.14]` (sum = `1.00`), filling the negative-mode blind spot of positive-only simulators.
   - `GLACIER H1N1` matches `AS355` at `0.526` on public LB while improving large natural products (`MW >= 450`) by `+0.094` MRR on held-out Enveda `timsTOF` validation.
4. **Open-Sourced Custom Model Datasets (all `CC0-1.0` / Public)**:
   - `jnliang/casmi26-scorer-v10-fwdfrag` (21.3M GPS Transformer + 14-channel atom-gated forward rearrangement)
   - `jnliang/casmi26-scorer-v9-fwdfrag` (coalesced forward fragmentation scorer)
   - `jnliang/casmi26-scorer-v7-crossphys` (cross-instrument peak-atom physical attention scorer)
   - `jnliang/casmi26-scorer-v11-isomercross` (12.3M multi-spectrum same-formula isomer cross-attention GPS)
   - `jnliang/casmi26-scorer-v7-xinst` (shared inference feature helpers)

### Upstream Acknowledgements
Built directly on the shoulders of the CASMI 2026 open-source community:
- **omerfarukmerey** (`casmi26-lb-0-524-rerank-only-where-it-helps`) for the `0.524` selective reranking (`STRAT`) breakthrough
- **José Pedro Solano** (`casmi26-v66ag`) & **dennis6886** for the V66AG pipeline, analog channel, and LightGBM weights
- **koushikrudra** (`N34-A AN2` Rank-2 analog insert), **kozykappa** (`ICE+GL` fusion & `H1N1`/`AS355` studies), **jiyuhao1213** (`FUSE_KEEP1=True`), **adityaraj0612**, **ahmedberatozer** (`casmi26-iceberg`, `casmi26-glacier`), **ishankarnick** (`x1full`, `VT0` virtual tier), **dmitriigluzdov**, **taeyangg4**, **samartalwar**, **sanpier**, **bgunshui**, and **popwenman** (`casmi26-scorer-train-v80`).

---

# CASMI26 V66AG reproduction

This version credits José Pedro Solano's [V66AG V1](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag?scriptVersionId=376615142), whose exact source earned 0.517. The analog code and LightGBM weights are copied byte for byte from that same notebook's [public Output](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag/output?scriptVersionId=376615142). The original inference and ranking settings are retained. Large cells are packed losslessly for the source-size limit. The public commit is a format and runtime check. The competition generates predictions again on the scored input.
