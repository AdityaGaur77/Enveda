# TASK R12_LEADER — how do the best teams and past CASMI winners find the right structure?
Rules: write only under analysis/deepseek/ and research/scrape/. Never touch kaggle/ or HANDOFF.md. No push/submit. Never post.
Read SKILL_RULE.txt (antialgorithm) first. Report analysis/deepseek/r12_leader.md: max 5 ideas, each testable as ONE board probe
on our 0.531 base (kaggle/p531s, decoded code in analysis/outside/p531s_decoded/) with the exact change you would make.
Our situation: LB 0.531 (public best is also 0.531), gold ~0.540, leader ~0.575, deadline 12-14. Hidden test = 400 timsTOF MS/MS
spectra of molecules from Enveda plant-extract work. ~39% of truths are absent from our 25-lists; deep same-formula PubChem
rescoring with CP/V11 FAILED on the board (0.518), so the missing truths are probably not PubChem same-formula isomers.
Search the web (scrapling: `python research/scrape/fetch.py <url> <out>` from research/scrape/, or plain web search):
CASMI 2022 / 2025 winning methods, Enveda's own papers/blog on timsTOF NP identification, MS2 structure elucidation 2025-2026
(MIST, DreaMS, MassSpecGym leaders, ICEBERG, FIORA, JESTR, MADGEN, de novo generation), Kaggle CASMI26 forum write-ups.
Focus on: where do the absent truths come from (which databases / generation), and cheap rank-1 decision rules.
For each idea: evidence (link), why it could move the hidden set when the public stack is flat, cost on Kaggle T4 in <=1 h, risk.
