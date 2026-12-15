# Research scan 2026-11-15: beyond the public line (read-only)

## Q1. Public notebooks (kaggle kernels list, dateRun p1 + voteCount p1-3, ~400 rows)
- Top public titles now 0.492-0.494 (jtheyogi apex-0494-calibrated, jacobcascone 0494-fork). Both = mathleteutd 0.492
  (N-1c network + learned reranker) with knob changes (N-1c LAM 0.38, mass rank-1 rule, NP promotion). Same v4g /
  popwenman v80 / takumuhata extlib / qwertykeypadapple lotus datasets. No new candidate source.
- prvsiyan/casmi-fox-analog-propagation = ozertuu v125 verbatim (0.488) + 20 datasets (sergiomalv, gnps-cc0-expanded,
  massbank-open-202611, extlib2, e180-not-in-train). Extra libraries only (closed idea).
- kingdamon wsp-dual-encoder, rachanabisht pfa-spectra = flexonafft E004/E006 v80 line (0.43-0.44 era) + a ResNet-1D
  dual encoder. Below our line.
- hemantkumarbk isdb-np-casmi-starter: dataset hemantkumarbk/isdb-np-insilico-msms-library (ISDB in-silico spectra,
  ~LOTUS structures, + 105.9M PubChem key14 list). No saved outputs, no LB score. Structures are known LOTUS NPs, so they
  are already in our pool; the spectra are CFM-type simulations (same role as our closed GLACIER sim library). Low value.
- prvsiyan_the-company-a-molecule-keeps: leakage tutorial, no method.
- No public notebook uses full-PubChem-by-formula beyond the existing 105.9M channel, MINEs, BioTransformer, NP-like
  generated libraries, MSNovelist, DiffMS, MARLIN or MS-GPT. FRIGID appears (heliosli, mizeroluckygall, riochiang) - skipped.
- Pulled now: ref_notebooks/{jtheyogi_enveda-casmi26-apex-0494-calibrated, jacobcascone_casmi26-0494-fork,
  kingdamon_casmi26-wsp-dual-encoder-inference, prvsiyan_casmi-fox-analog-propagation, rachanabisht_casmi26-pfa-spectra}.
- Conclusion: the leaders (0.528-0.549) do not publish; nothing public sits above the copied line.

## Q2. Resources that enumerate plausible undescribed NPs
| Rank | Resource | Size | Licence | Where | On Kaggle |
|---|---|---|---|---|---|
| 1 | Tay et al. 2023 NP-like library (LSTM on COCONUT-2021, 100M sampled) | 67,064,204 SMILES, 38 descriptor cols, one JSON | paper CC BY 4.0; figshare dataset licence not read (403), likely CC BY 4.0 | figshare 10.6084/m9.figshare.c.6482266 | not found |
| 2 | Own chemical language model on COCONUT 2.0 (Skinnider DarkNPS / DeepMet recipe: sample 10^7-10^8, count frequency per formula) | as sampled | COCONUT CC0 | train locally | n/a |
| 3 | Glycoside / acyl-glycoside combinatorial expansion of aglycones (Rodriguez 2023 Anal Chem, 3,057 aglycones, 108 novel glycosides in cocoa/tea; Zhang 2022 maize 274 incl. 34 acyl) | rule-based | GitHub (licence not checked) | pubmed 37390485 | no |
| 4 | MassKG generated NP structures (CLM on COCONUT) | 266,353 (secondary source) | unclear; web server only | xomics.com.cn/masskg | no |
| 5 | MINEs (enzyme-promiscuity products of KEGG/EcoCyc) | millions; mostly primary metabolism | open access | figshare collection 3697504 | no |
| 6 | ISDB 5.0 (~1M in-silico spectra, LOTUS+) | known structures only | CC BY | Zenodo / Kaggle (hemantkumarbk) | yes |
- Tay 67M: 37% of 81,384 held-out COCONUT NPs are reproduced (30,229). Deduplicated -> no sampling counts kept.
- COCONUT 2.0 additions are already in our pool (COCONUT 2026-10 adds only 5,231 keys) -> no new known NPs left there.

## Q3. Papers with real numbers
- DeepMet (Skinnider, Nature 2026-01): CLM trained on known metabolites; most frequently sampled structure matched
  withheld metabolites ~29%; dozens (36-47) new mammalian metabolites confirmed. Frequency = plausibility signal.
- DarkNPS (Skinnider, NMI 2021): CLM + exact mass + frequency, 51% top-1 / 86% top-10 for unseen designer drugs.
- MetGenX (Nat Commun 2026, ZhuMetLab/MetGenX GitHub, weights on Zenodo): analog-template generation, top-1 55.9% NIST20
  test, 68.5% / 60.7% real samples pos / neg; 2 new liver metabolites. FINE-TUNED ON NIST20 -> not eligible here.
- MS-GPT (arXiv 2607.23607, github VIKI623/MS-GPT, licence not stated): NPLIB1 17.1% top-1 / 27.6% top-10, MSG 10.2 / 13.2.
- MS2Mol on EnvedaDark (226 novel NPs): 21% close match, 62% meaningful similarity (already in research/envedadark).
- Molecules 2026 review: SOTA de novo ~4.1% top-10 on hard sets. No plant-NP prospective success rate found.
