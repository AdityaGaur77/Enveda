# Big idea job E: which "closed" ideas were closed on weak evidence?
Read `analysis/deepseek/TASK_BIG_COMMON.md` first (its closed list), then `HANDOFF.md` (long; read it in parts,
search for CLOSED, closed, LB, scored, never fired, did not fire, no-op, silently, bug).

The public leaderboard has ~125 molecules: one molecule = ~0.004-0.008, noise ~0.002-0.016. Some ideas may have
been closed after ONE noisy score, or after a run where the new cell never actually fired (a bug, a missing
dataset, a guard), or after a buggy first version (e.g. npl3 added a prior to only one side and scored 0.346).

## Steps
1. List every idea that was closed or judged "flat/lost", with: the LB score(s) vs its base, how many runs, and
   whether there is proof the cell actually fired in the scored run (audit json, counts).
2. Flag the ones closed on weak evidence: a single score within 0.004 of base, no proof of firing, a known bug
   in the tested version, or tested on an older/weaker base (before a511-nist 0.511).
3. For each flagged idea: what a fair retest would be (exact variant, base a511-nist), and how big the gain could
   be if it worked (with any offline number found). Rank them; at most 5.
4. Write `analysis/deepseek/reopen.md`.

Rules: create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
Python: `py -3.11 -I -X utf8`. Reply at the end with a 10-line summary.
