# TASK R15_XF — catch a wrong-formula leader
Read analysis/deepseek/BRIEF_1211.md first and follow its rules. Also read research/r1212/B_PARKED.md and research/r1212/xf_bench.py.
Fact: on leak-free r5 our top answer has the WRONG formula ~14-15% of the time; formula lock beats open ranking (MRR .546 vs .459); FMAJ (most-populated formula) lost.
Task: find a rank-1 rule that catches a wrong-formula leader: MS2 subformula explanation (fragment peaks explained by the leader formula vs the runner-up formula), mass error ppm (adducts are trustworthy: 99.9% within 4.7 ppm), or MIST-CF-style formula scoring. Price on xf_bench (leak-free, non-example) with a formula-shuffled control, a random-jitter control and a 50/50 split. Give the exact cell for p531r2b.
Report: analysis/deepseek/r15_xf.md (first line GO or NO-GO). Save partial results often.
