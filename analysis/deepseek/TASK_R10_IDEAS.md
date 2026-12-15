# TASK R10_IDEAS — new ideas beyond the deep stage (CASMI26, LB 0.531, gold ~0.540, leader 0.575, deadline 12-14)
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No Kaggle push/submit. Max 2 python workers.
Read SKILL_RULE.txt (antialgorithm) FIRST and follow it. Report analysis/deepseek/r10_ideas.md: 5 ideas max, each with
a 1-paragraph mechanism, the evidence from our files, a cheap offline kill test you RAN (with jitter control), verdict.
Facts: loss budget at 0.531: absent truths ~0.39 of MRR, present-not-rank-1 ~0.08. Deep same-formula PubChem rescoring
(deep_cell.py, r9_tims_pipe.md) is the main bet. Board-closed (do not repeat): popularity promote (-0.064), E1 per-spectrum
group vote (0.464, -0.067), positive-only swap (-0.011), swap cap 30 (0), stepped-CE drop, median aggregation (r6_agg.md),
confidence-ordered cap (r7_conf.md), graft/consensus, isomer generation (an_gen.md). Read HANDOFF.md top block and
own_research_1208.md. Look especially for: (a) a second candidate formula for the deep stage when the leader formula is
doubtful; (b) other structure sources than PubChem-tier for absent truths (COCONUT/LOTUS files under ext/); (c) cheap
signals that tell which lists hold an absent truth (to gate the deep insert).
