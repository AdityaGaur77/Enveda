# Helper prompts and their verdicts

Every task file I sent to a helper agent. Generated from the files. "Verdict" is a regex read of the report; open the report for the real answer.

| Prompt | First line of the prompt | Report | Verdict |
|---|---|---|---|
| [TASK_ABSENT.md](../analysis/deepseek/TASK_ABSENT.md) | TASK_ABSENT — anatomy of the 39-44 % "absent" truths (the only big pot, budget.md) | [absent.md](../analysis/deepseek/absent.md) | NO-GO |
| [TASK_ADDUCT.md](../analysis/deepseek/TASK_ADDUCT.md) | TASK_ADDUCT — molecules the ICE/GL fusion never touches | [adduct.md](../analysis/deepseek/adduct.md) | (no report) |
| [TASK_ADDUCT1.md](../analysis/deepseek/TASK_ADDUCT1.md) | Task: adduct agreement at rank 1 | [adduct1_notes.md](../analysis/deepseek/adduct1_notes.md) | read report |
| [TASK_ANALOG.md](../analysis/deepseek/TASK_ANALOG.md) | TASK_ANALOG — analog voting to sort the deep PubChem tier (MS2Query-style) | [analog.md](../analysis/deepseek/analog.md) | GO |
| [TASK_ANALOGAUDIT.md](../analysis/deepseek/TASK_ANALOGAUDIT.md) | TASK_ANALOGAUDIT — adversarial audit of analog.md (claimed +0.088, 5.8x anything before) | [analog_audit.md](../analysis/deepseek/analog_audit.md) | read report |
| [TASK_AN_CALIB.md](../analysis/deepseek/TASK_AN_CALIB.md) | TASK_AN_CALIB — neighbours as calibrators, not voters | [an_calib.md](../analysis/deepseek/an_calib.md) | NO-GO |
| [TASK_AN_COLD.md](../analysis/deepseek/TASK_AN_COLD.md) | TASK_AN_COLD — how much does analog keep if the hidden set is NOT from the same batches? | [an_cold.md](../analysis/deepseek/an_cold.md) | GO |
| [TASK_AN_COLS.md](../analysis/deepseek/TASK_AN_COLS.md) | AN_COLS — is there a live channel the fusion never uses? (idea 4 in analysis/deepseek/idea | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_CONS.md](../analysis/deepseek/TASK_AN_CONS.md) | AN_CONS — consensus spectrum across collision energies: kill test first | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_DELTA.md](../analysis/deepseek/TASK_AN_DELTA.md) | TASK_AN_DELTA — the mass difference between query and anchor is a clue the vote ignores | [an_delta.md](../analysis/deepseek/an_delta.md) | NO-GO |
| [TASK_AN_FRAG.md](../analysis/deepseek/TASK_AN_FRAG.md) | TASK_AN_FRAG — analog voting weighted by WHICH peaks are shared | [an_frag.md](../analysis/deepseek/an_frag.md) | NO-GO |
| [TASK_AN_FULL.md](../analysis/deepseek/TASK_AN_FULL.md) | TASK_AN_FULL — fused full-tier analog as a buildable cell | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_GATE.md](../analysis/deepseek/TASK_AN_GATE.md) | TASK_AN_GATE — where the late rerank must NOT act | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_GEN.md](../analysis/deepseek/TASK_AN_GEN.md) | TASK_AN_GEN — analog-anchored candidate generation | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_GOLD.md](../analysis/deepseek/TASK_AN_GOLD.md) | TASK_AN_GOLD — where do the last 0.011 points live (0.524 -> gold 0.535) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_HEDGE.md](../analysis/deepseek/TASK_AN_HEDGE.md) | TASK_AN_HEDGE — hedge rank 2 | [an_hedge.md](../analysis/deepseek/an_hedge.md) | GO |
| [TASK_AN_ISO75.md](../analysis/deepseek/TASK_AN_ISO75.md) | TASK_AN_ISO75 — anatomy of the 75 molecules nothing rescues | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_KEY.md](../analysis/deepseek/TASK_AN_KEY.md) | TASK_AN_KEY — the metric's own identity, used as evidence | [an_key.md](../analysis/deepseek/an_key.md) | NO-GO |
| [TASK_AN_KEY2.md](../analysis/deepseek/TASK_AN_KEY2.md) | TASK_AN_KEY2 — finish AN_KEY (the earlier helper died on a 429) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_LBMAP.md](../analysis/deepseek/TASK_AN_LBMAP.md) | TASK_AN_LBMAP — our own leaderboard history as a measuring instrument | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_LIB.md](../analysis/deepseek/TASK_AN_LIB.md) | TASK_AN_LIB — bigger analogue library | [an_lib.md](../analysis/deepseek/an_lib.md) | NO-GO |
| [TASK_AN_LIT.md](../analysis/deepseek/TASK_AN_LIT.md) | AN_LIT — what do winners of similar contests do that we do not? | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_LOSS.md](../analysis/deepseek/TASK_AN_LOSS.md) | TASK_AN_LOSS — neutral losses as substructure gates | [an_loss.md](../analysis/deepseek/an_loss.md) | NO-GO |
| [TASK_AN_MAIN.md](../analysis/deepseek/TASK_AN_MAIN.md) | TASK_AN_MAIN — analog voting for the main list (ranks 1-5), not just the deep tier | [an_main.md](../analysis/deepseek/an_main.md) | NO-GO |
| [TASK_AN_MIX.md](../analysis/deepseek/TASK_AN_MIX.md) | TASK_AN_MIX — one honest board estimate for analog, and the best fixed positions | [an_mix.md](../analysis/deepseek/an_mix.md) | read report |
| [TASK_AN_NEG.md](../analysis/deepseek/TASK_AN_NEG.md) | TASK_AN_NEG — analog voting for negative-mode-only molecules | [an_neg.md](../analysis/deepseek/an_neg.md) | GO |
| [TASK_AN_NEGLIB.md](../analysis/deepseek/TASK_AN_NEGLIB.md) | TASK_AN_NEGLIB — kill test for ideas4_C_nemo.md (negative-mode library scorer) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_NP.md](../analysis/deepseek/TASK_AN_NP.md) | TASK_AN_NP — natural-product likeness for absent truths | [an_np.md](../analysis/deepseek/an_np.md) | (no report) |
| [TASK_AN_ORDER.md](../analysis/deepseek/TASK_AN_ORDER.md) | TASK_AN_ORDER — run the analog insert BEFORE the ICE/GL fusion cell | [an_order.md](../analysis/deepseek/an_order.md) | read report |
| [TASK_AN_ORIGIN.md](../analysis/deepseek/TASK_AN_ORIGIN.md) | TASK_AN_ORIGIN — where the molecules were bought from | [an_origin.md](../analysis/deepseek/an_origin.md) | NO-GO |
| [TASK_AN_PAIR.md](../analysis/deepseek/TASK_AN_PAIR.md) | TASK_AN_PAIR — learn which retrieved neighbours are the true analogues (MS2DeepScore-style | [an_pair.md](../analysis/deepseek/an_pair.md) | NO-GO |
| [TASK_AN_PARENT.md](../analysis/deepseek/TASK_AN_PARENT.md) | TASK_AN_PARENT — finish Codex's library-leak check of "parent-spectrum support" | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_POOL.md](../analysis/deepseek/TASK_AN_POOL.md) | TASK_AN_POOL — analog voting in the other channels (pool / COCONUT and VT), not only the P | [an_pool.md](../analysis/deepseek/an_pool.md) | NO-GO |
| [TASK_AN_POPISO.md](../analysis/deepseek/TASK_AN_POPISO.md) | AN_POPISO — is "the truth is the more popular isomer" a real signal or a base rate? | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_RET.md](../analysis/deepseek/TASK_AN_RET.md) | TASK_AN_RET — better anchors: combine spectral similarity measures for analog retrieval | [an_ret.md](../analysis/deepseek/an_ret.md) | NO-GO |
| [TASK_AN_REVERSE.md](../analysis/deepseek/TASK_AN_REVERSE.md) | TASK_AN_REVERSE — check our top candidates from the other side | [an_reverse.md](../analysis/deepseek/an_reverse.md) | NO-GO |
| [TASK_AN_RING2.md](../analysis/deepseek/TASK_AN_RING2.md) | AN_RING2 — does CE-FPS fail only because it cuts one bond? | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_ROWVAR.md](../analysis/deepseek/TASK_AN_ROWVAR.md) | TASK_AN_ROWVAR — reward score spread across spectra rows (sign flip of IDEAS3 R1) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_SELF.md](../analysis/deepseek/TASK_AN_SELF.md) | TASK_AN_SELF — the test set as its own library | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_SELF2.md](../analysis/deepseek/TASK_AN_SELF2.md) | TASK_AN_SELF2 — pseudo anchors where rank 1 is actually good | [an_self2.md](../analysis/deepseek/an_self2.md) | NO-GO |
| [TASK_AN_SLOTS.md](../analysis/deepseek/TASK_AN_SLOTS.md) | TASK_AN_SLOTS — give analog more slots when it is confident | [an_slots.md](../analysis/deepseek/an_slots.md) | NO-GO |
| [TASK_AN_STACK524.md](../analysis/deepseek/TASK_AN_STACK524.md) | TASK_AN_STACK524 — what moved 0.521 -> 0.524, and can the moves stack | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_STACKAUDIT.md](../analysis/deepseek/TASK_AN_STACKAUDIT.md) | TASK_AN_STACKAUDIT — audit the two add-ons before they go on the board | [an_stackaudit.md](../analysis/deepseek/an_stackaudit.md) | read report |
| [TASK_AN_STEPCE.md](../analysis/deepseek/TASK_AN_STEPCE.md) | TASK_AN_STEPCE — kill test: drop stepped-CE ("20,40,60") rows from score averages | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_SUBPAT.md](../analysis/deepseek/TASK_AN_SUBPAT.md) | AN_SUBPAT — biosynthetic substitution-pattern prior for position isomers | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_SWAP.md](../analysis/deepseek/TASK_AN_SWAP.md) | TASK_AN_SWAP — does the GLACIER+engine-1 rank-2 -> rank-1 swap hold on molecules GLACIER n | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_TIME.md](../analysis/deepseek/TASK_AN_TIME.md) | TASK_AN_TIME — will the analog cell finish on the hidden rerun? | [an_time.md](../analysis/deepseek/an_time.md) | read report |
| [TASK_AN_VAR.md](../analysis/deepseek/TASK_AN_VAR.md) | TASK_AN_VAR — analog variants (author session) | [an_var.md](../analysis/deepseek/an_var.md) | NO-GO |
| [TASK_AN_VETO.md](../analysis/deepseek/TASK_AN_VETO.md) | TASK_AN_VETO — analog as a rare rank-1 override, not 5 extra bets | [an_veto.md](../analysis/deepseek/an_veto.md) | NO-GO |
| [TASK_AN_WEAKNEG.md](../analysis/deepseek/TASK_AN_WEAKNEG.md) | TASK_AN_WEAKNEG — does the "weak group" rule hold in negative mode? | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_AN_XADD.md](../analysis/deepseek/TASK_AN_XADD.md) | TASK_AN_XADD — anchors from other ion forms | [an_xadd.md](../analysis/deepseek/an_xadd.md) | NO-GO |
| [TASK_AN_XAUDIT.md](../analysis/deepseek/TASK_AN_XAUDIT.md) | TASK_AN_XAUDIT — is engine-1 memorising the SIM bench? | [an_xaudit.md](../analysis/deepseek/an_xaudit.md) | YES |
| [TASK_AN_XMODEL.md](../analysis/deepseek/TASK_AN_XMODEL.md) | TASK_AN_XMODEL — spread the bet between scorer families | [an_xmodel.md](../analysis/deepseek/an_xmodel.md) | GO |
| [TASK_ARMS.md](../analysis/deepseek/TASK_ARMS.md) | TASK_ARMS — mine the "78 arms" notebook for untried wins | [arms.md](../analysis/deepseek/arms.md) | read report |
| [TASK_AUDITS1130.md](../analysis/deepseek/TASK_AUDITS1130.md) | Task: mine 3 public analysis notebooks for actionable ideas | [audits1130.md](../analysis/deepseek/audits1130.md) | read report |
| [TASK_BIG_CLASS3.md](../analysis/deepseek/TASK_BIG_CLASS3.md) | Big idea job A: the missing truths (class 3, ~40-45% of molecules) | [big_class3.md](../analysis/deepseek/big_class3.md) | GO |
| [TASK_BIG_COMMON.md](../analysis/deepseek/TASK_BIG_COMMON.md) | Shared rules for the "big idea" jobs (read with your own task file) | - | (no report) |
| [TASK_BIG_DEPTH.md](../analysis/deepseek/TASK_BIG_DEPTH.md) | Big idea job K: dig deeper into PubChem by spectrum, not by popularity | [big_depth.md](../analysis/deepseek/big_depth.md) | NO-GO |
| [TASK_BIG_FUSION.md](../analysis/deepseek/TASK_BIG_FUSION.md) | Big idea job C: combine different public pipelines | [big_fusion.md](../analysis/deepseek/big_fusion.md) | read report |
| [TASK_BIG_ISOMER.md](../analysis/deepseek/TASK_BIG_ISOMER.md) | Big idea job B: same-formula isomers at rank 1 (95.6% of rank-1 errors) | [big_isomer.md](../analysis/deepseek/big_isomer.md) | read report |
| [TASK_BIG_POSISO.md](../analysis/deepseek/TASK_BIG_POSISO.md) | Big idea job F: are the missing truths near-isomers of what is already in the list? | [big_posiso.md](../analysis/deepseek/big_posiso.md) | NO-GO |
| [TASK_BIG_PRESENCE.md](../analysis/deepseek/TASK_BIG_PRESENCE.md) | Big idea job D: which database holds the missing truths? | [big_presence.md](../analysis/deepseek/big_presence.md) | read report |
| [TASK_BLEND.md](../analysis/deepseek/TASK_BLEND.md) | TASK_BLEND — two different pipelines in one notebook (big idea) | [blend.md](../analysis/deepseek/blend.md) | NO-GO |
| [TASK_BR_GATE.md](../analysis/deepseek/TASK_BR_GATE.md) | TASK BR_GATE | [br_gate.md](../analysis/deepseek/br_gate.md) | GO |
| [TASK_BR_SIG.md](../analysis/deepseek/TASK_BR_SIG.md) | TASK BR_SIG | [br_sig.md](../analysis/deepseek/br_sig.md) | NO-GO |
| [TASK_BR_TOP.md](../analysis/deepseek/TASK_BR_TOP.md) | TASK BR_TOP | [br_top.md](../analysis/deepseek/br_top.md) | NO-GO |
| [TASK_BR_TRANS.md](../analysis/deepseek/TASK_BR_TRANS.md) | TASK BR_TRANS | [br_trans.md](../analysis/deepseek/br_trans.md) | NO-GO |
| [TASK_BR_WILD.md](../analysis/deepseek/TASK_BR_WILD.md) | TASK BR_WILD | [br_wild.md](../analysis/deepseek/br_wild.md) | GO |
| [TASK_BUDGET.md](../analysis/deepseek/TASK_BUDGET.md) | TASK_BUDGET — where are the missing points? (decides what "big" can be) | [budget.md](../analysis/deepseek/budget.md) | NO-GO |
| [TASK_CE.md](../analysis/deepseek/TASK_CE.md) | TASK_CE — collision-energy-aware forward-model matching | [ce.md](../analysis/deepseek/ce.md) | NO-GO |
| [TASK_CLASS.md](../analysis/deepseek/TASK_CLASS.md) | TASK_CLASS — compound-class prior from the spectrum | [classprior.md](../analysis/deepseek/classprior.md) | NO-GO |
| [TASK_DIFF1130.md](../analysis/deepseek/TASK_DIFF1130.md) | Task: diff the 8 newest public notebooks against our best | [diff1130_report.md](../analysis/deepseek/diff1130_report.md) | read report |
| [TASK_DIFF511.md](../analysis/deepseek/TASK_DIFF511.md) | Task: find every structural difference between our best notebook and the top public notebo | [diff511_report.md](../analysis/deepseek/diff511_report.md) | read report |
| [TASK_EXTPREC.md](../analysis/deepseek/TASK_EXTPREC.md) | Task: how often is an external-library direct hit right, per cosine band? | [extprec.md](../analysis/deepseek/extprec.md) | read report |
| [TASK_EXTPREC_AB.md](../analysis/deepseek/TASK_EXTPREC_AB.md) | Task: extprec for the libraries our best notebook really uses (Sources A and B) | [extprec_ab.md](../analysis/deepseek/extprec_ab.md) | read report |
| [TASK_FORMULA.md](../analysis/deepseek/TASK_FORMULA.md) | TASK_FORMULA — shrink the deep PubChem tier by predicted formula | [formula.md](../analysis/deepseek/formula.md) | NO-GO |
| [TASK_IDEAS2.md](../analysis/deepseek/TASK_IDEAS2.md) | IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: AGENT_NAME) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_IDEAS2_dsf.md](../analysis/deepseek/TASK_IDEAS2_dsf.md) | IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: dsf) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_IDEAS2_dsr.md](../analysis/deepseek/TASK_IDEAS2_dsr.md) | IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: dsr) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_IDEAS2_glm.md](../analysis/deepseek/TASK_IDEAS2_glm.md) | IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: glm) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_IDEAS2_kimi.md](../analysis/deepseek/TASK_IDEAS2_kimi.md) | IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: kimi) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_IDEAS3.md](../analysis/deepseek/TASK_IDEAS3.md) | TASK_IDEAS3 — new ideas after the popularity probe failed | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_IDEAS4.md](../analysis/deepseek/TASK_IDEAS4.md) | TASK_IDEAS4 — find ONE new idea through your assigned LENS (given in the message) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_LAMLEAK.md](../analysis/deepseek/TASK_LAMLEAK.md) | TASK_LAMLEAK — is the lambda bench leaky? | [lam_leak.md](../analysis/deepseek/lam_leak.md) | YES |
| [TASK_MASSCAL.md](../analysis/deepseek/TASK_MASSCAL.md) | TASK_MASSCAL — mass recalibration to shrink the candidate window | [masscal.md](../analysis/deepseek/masscal.md) | NO-GO |
| [TASK_MIST1.md](../analysis/deepseek/TASK_MIST1.md) | Task: GO/NO-GO for "MIST rank-1-only promotion" (your reopen.md idea #3) | [mist1.md](../analysis/deepseek/mist1.md) | NO-GO |
| [TASK_N1_LEAKFREE.md](../analysis/deepseek/TASK_N1_LEAKFREE.md) | N1_LEAKFREE (overnight 12-11/12). Read BRIEF_1211.md first; all its rules hold. | [n1_leakfree.md](../analysis/deepseek/n1_leakfree.md) | NO-GO |
| [TASK_N2_STACK.md](../analysis/deepseek/TASK_N2_STACK.md) | N2_STACK (overnight 12-11/12). Read BRIEF_1211.md first; all its rules hold. | [n2_stack.md](../analysis/deepseek/n2_stack.md) | GO |
| [TASK_N3_IDEAS.md](../analysis/deepseek/TASK_N3_IDEAS.md) | N3_IDEAS (overnight 12-11/12). Read BRIEF_1211.md and SKILL_RULE.txt first; all rules hold | [n3_ideas.md](../analysis/deepseek/n3_ideas.md) | NO-GO |
| [TASK_NLC.md](../analysis/deepseek/TASK_NLC.md) | TASK_NLC — the NLC stage from the Family B notebooks | [nlc.md](../analysis/deepseek/nlc.md) | GO |
| [TASK_P514.md](../analysis/deepseek/TASK_P514.md) | Job: the new public 0.514 line — what moved, and what to try next | [p514_diff.md](../analysis/deepseek/p514_diff.md) | read report |
| [TASK_PATCH1130.md](../analysis/deepseek/TASK_PATCH1130.md) | Task: turn your audits1130 Changes 1 and 3 into exact, verified string replaces | [audits1130.md](../analysis/deepseek/audits1130.md) | read report |
| [TASK_R10_FULL.md](../analysis/deepseek/TASK_R10_FULL.md) | TASK R10_FULL — decisive offline test of the p531dp deep stage on FULL pools and sanpier-h | [r10_full.md](../analysis/deepseek/r10_full.md) | GO |
| [TASK_R10_IDEAS.md](../analysis/deepseek/TASK_R10_IDEAS.md) | TASK R10_IDEAS — new ideas beyond the deep stage (CASMI26, LB 0.531, gold ~0.540, leader 0 | [r10_ideas.md](../analysis/deepseek/r10_ideas.md) | read report |
| [TASK_R10_POLICY.md](../analysis/deepseek/TASK_R10_POLICY.md) | TASK R10_POLICY — end-to-end policy test of deep outsider insertion on real-looking lists  | [r10_policy.md](../analysis/deepseek/r10_policy.md) | GO |
| [TASK_R11_BIGPOOL.md](../analysis/deepseek/TASK_R11_BIGPOOL.md) | TASK R11_BIGPOOL — fix stage-0 recall on big same-formula pools (reuse your R10_FULL data) | [r11_bigpool.md](../analysis/deepseek/r11_bigpool.md) | (no report) |
| [TASK_R11_SLOTS.md](../analysis/deepseek/TASK_R11_SLOTS.md) | TASK R11_SLOTS — more insertion policies for the deep stage (reuse your R10_POLICY machine | [r11_slots.md](../analysis/deepseek/r11_slots.md) | (no report) |
| [TASK_R12_ABLATE.md](../analysis/deepseek/TASK_R12_ABLATE.md) | TASK R12_ABLATE — rank the next stage ablations of the 0.531 base | [r12_ablate.md](../analysis/deepseek/r12_ablate.md) | read report |
| [TASK_R12_DISCLOSE.md](../analysis/deepseek/TASK_R12_DISCLOSE.md) | TASK R12_DISCLOSE — what do the top teams use that we do not? | [r12_disclose.md](../analysis/deepseek/r12_disclose.md) | read report |
| [TASK_R12_HISTORY.md](../analysis/deepseek/TASK_R12_HISTORY.md) | TASK R12_HISTORY — what kinds of changes ever raised our board score? | [r12_history.md](../analysis/deepseek/r12_history.md) | read report |
| [TASK_R12_LEADER.md](../analysis/deepseek/TASK_R12_LEADER.md) | TASK R12_LEADER — how do the best teams and past CASMI winners find the right structure? | [r12_leader.md](../analysis/deepseek/r12_leader.md) | NO-GO |
| [TASK_R13_FX.md](../analysis/deepseek/TASK_R13_FX.md) | TASK R13_FX — failure anatomy -> one fixable bucket -> one board probe | [r13_fx.md](../analysis/deepseek/r13_fx.md) | NO-GO |
| [TASK_R14_NPX.md](../analysis/deepseek/TASK_R14_NPX.md) | TASK R14_NPX — the board just proved NPX and E180X help. How far can we push them? | [r14_npx.md](../analysis/deepseek/r14_npx.md) | NO-GO |
| [TASK_R14_PICK.md](../analysis/deepseek/TASK_R14_PICK.md) | TASK R14_PICK — final-pick calculator, ready before the board scores land | [r14_pick.md](../analysis/deepseek/r14_pick.md) | NO-GO |
| [TASK_R14_PLANT.md](../analysis/deepseek/TASK_R14_PLANT.md) | TASK R14_PLANT — a third "is it a plant natural product?" rule in the NPX/E180X family | [r14_plant.md](../analysis/deepseek/r14_plant.md) | NO-GO |
| [TASK_R15_XF.md](../analysis/deepseek/TASK_R15_XF.md) | TASK R15_XF — catch a wrong-formula leader | [r15_xf.md](../analysis/deepseek/r15_xf.md) | NO-GO |
| [TASK_R1MAP.md](../analysis/deepseek/TASK_R1MAP.md) | Task: map every rank-1 writer in our best notebook and find a mis-set gate | [r1map.md](../analysis/deepseek/r1map.md) | read report |
| [TASK_R1PREC.md](../analysis/deepseek/TASK_R1PREC.md) | Task: measure the precision of 2 more rank-1 writers, the way extprec.md did for the libra | [r1prec.md](../analysis/deepseek/r1prec.md) | read report |
| [TASK_R2MAP.md](../analysis/deepseek/TASK_R2MAP.md) | Task: who writes rank 2? Find rank-2 "hedges" that waste the slot | [r2map.md](../analysis/deepseek/r2map.md) | read report |
| [TASK_R5_ARMS.md](../analysis/deepseek/TASK_R5_ARMS.md) | TASK_R5_ARMS | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R5_BLIND.md](../analysis/deepseek/TASK_R5_BLIND.md) | TASK_R5_BLIND | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R5_DEEP.md](../analysis/deepseek/TASK_R5_DEEP.md) | TASK_R5_DEEP — can the new neural scorers pull deep truths into the top 25? (leak-free) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R5_DIFF.md](../analysis/deepseek/TASK_R5_DIFF.md) | TASK_R5_DIFF | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R5_IDEAS.md](../analysis/deepseek/TASK_R5_IDEAS.md) | TASK_R5_IDEAS | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R5_SWAPBENCH.md](../analysis/deepseek/TASK_R5_SWAPBENCH.md) | TASK_R5_SWAPBENCH | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R5_TRAIN.md](../analysis/deepseek/TASK_R5_TRAIN.md) | TASK_R5_TRAIN | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R6_AGG.md](../analysis/deepseek/TASK_R6_AGG.md) | TASK_R6_AGG — do the six e160 scorers average spectra badly? (robust per-spectrum aggregat | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R6_E1.md](../analysis/deepseek/TASK_R6_E1.md) | TASK_R6_E1 — is the "E1 multispectrum vote" a real rank-1 signal? (leak-aware) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R6_LIT.md](../analysis/deepseek/TASK_R6_LIT.md) | TASK_R6_LIT — literature mining for cheap rank-1 decision rules | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R7_CONF.md](../analysis/deepseek/TASK_R7_CONF.md) | TASK_R7_CONF — should the neural rank-1 swap fire where the leader is LEAST CONFIDENT? | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R8_SLOTS.md](../analysis/deepseek/TASK_R8_SLOTS.md) | TASK_R8_SLOTS — where to insert deep-rescored outsiders without hurting present truths | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R8_TIMS.md](../analysis/deepseek/TASK_R8_TIMS.md) | TASK_R8_TIMS — deep same-formula rescoring on held-out timsTOF natural products | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
| [TASK_R9_TIMS_PIPE.md](../analysis/deepseek/TASK_R9_TIMS_PIPE.md) | TASK R9_TIMS_PIPE — offline test of the exact p531dp deep-stage design on timsTOF held-out | [r9_tims_pipe.md](../analysis/deepseek/r9_tims_pipe.md) | GO |
| [TASK_REOPEN.md](../analysis/deepseek/TASK_REOPEN.md) | Big idea job E: which "closed" ideas were closed on weak evidence? | [reopen.md](../analysis/deepseek/reopen.md) | GO |
| [TASK_SERIES.md](../analysis/deepseek/TASK_SERIES.md) | TASK_SERIES — set-level scaffold consensus across the 400 hidden molecules | [series.md](../analysis/deepseek/series.md) | NO-GO |
| [TASK_STRONGBASE.md](../analysis/deepseek/TASK_STRONGBASE.md) | TASK_STRONGBASE — make the bench honest | [strongbase.md](../analysis/deepseek/strongbase.md) | NO |
| [TASK_T12_BLIND.md](../analysis/deepseek/TASK_T12_BLIND.md) | T12_BLIND (12-12). Read BRIEF_1212.md first. | [t12_blind.md](../analysis/deepseek/t12_blind.md) | (no report) |
| [TASK_T12_LIBNEAR.md](../analysis/deepseek/TASK_T12_LIBNEAR.md) | T12_LIBNEAR (12-12). Read BRIEF_1212.md first. | [t12_libnear.md](../analysis/deepseek/t12_libnear.md) | (no report) |
| [TASK_T12_MULTI.md](../analysis/deepseek/TASK_T12_MULTI.md) | T12_MULTI (12-12). Read BRIEF_1212.md first. | [t12_multi.md](../analysis/deepseek/t12_multi.md) | (no report) |
| [TASK_T12_NEG.md](../analysis/deepseek/TASK_T12_NEG.md) | T12_NEG (12-12). Read BRIEF_1212.md first. | [t12_neg.md](../analysis/deepseek/t12_neg.md) | (no report) |
| [TASK_T12_PICK.md](../analysis/deepseek/TASK_T12_PICK.md) | T12_PICK (12-12). Read BRIEF_1212.md first. | [t12_pick.md](../analysis/deepseek/t12_pick.md) | GO |
| [TASK_T12_SLOTS.md](../analysis/deepseek/TASK_T12_SLOTS.md) | T12_SLOTS (12-12). Read BRIEF_1212.md first. | [t12_slots.md](../analysis/deepseek/t12_slots.md) | NO-GO |
| [TASK_T12_SUBF.md](../analysis/deepseek/TASK_T12_SUBF.md) | T12_SUBF (12-12). Read BRIEF_1212.md first. | [t12_subf.md](../analysis/deepseek/t12_subf.md) | (no report) |
| [TASK_T12_TAIL.md](../analysis/deepseek/TASK_T12_TAIL.md) | T12_TAIL (12-12). Read BRIEF_1212.md first. | [t12_tail.md](../analysis/deepseek/t12_tail.md) | NO-GO |
| [TASK_T12_TIE.md](../analysis/deepseek/TASK_T12_TIE.md) | T12_TIE (12-12). Read BRIEF_1212.md first. | [t12_tie.md](../analysis/deepseek/t12_tie.md) | GO |
| [TASK_T12_WEIGHTS.md](../analysis/deepseek/TASK_T12_WEIGHTS.md) | T12_WEIGHTS (12-12). Read BRIEF_1212.md first. | [t12_weights.md](../analysis/deepseek/t12_weights.md) | NO-GO |
| [TASK_T13_ARMC.md](../analysis/deepseek/TASK_T13_ARMC.md) | T13_ARMC (12-12B). Read BRIEF_1212B.md first. | [t13_armc.md](../analysis/deepseek/t13_armc.md) | (no report) |
| [TASK_T13_BLIND.md](../analysis/deepseek/TASK_T13_BLIND.md) | T13_BLIND (12-12B). Read BRIEF_1212B.md first. | [t13_blind.md](../analysis/deepseek/t13_blind.md) | NO-GO |
| [TASK_T13_CAPS.md](../analysis/deepseek/TASK_T13_CAPS.md) | T13_CAPS (12-12B). Read BRIEF_1212B.md first. | [t13_caps.md](../analysis/deepseek/t13_caps.md) | NO-GO |
| [TASK_T13_LIBNEAR.md](../analysis/deepseek/TASK_T13_LIBNEAR.md) | T13_LIBNEAR (12-12B). Read BRIEF_1212B.md first. | [t13_libnear.md](../analysis/deepseek/t13_libnear.md) | NO-GO |
| [TASK_T13_MULTI.md](../analysis/deepseek/TASK_T13_MULTI.md) | T13_MULTI (12-12B). Read BRIEF_1212B.md first. | [t13_multi.md](../analysis/deepseek/t13_multi.md) | NO-GO |
| [TASK_T13_NEG.md](../analysis/deepseek/TASK_T13_NEG.md) | T13_NEG (12-12B). Read BRIEF_1212B.md first. | [t13_neg.md](../analysis/deepseek/t13_neg.md) | NO-GO |
| [TASK_T13_ORDER.md](../analysis/deepseek/TASK_T13_ORDER.md) | T13_ORDER (12-12B). Read BRIEF_1212B.md first. | [t13_order.md](../analysis/deepseek/t13_order.md) | NO-GO |
| [TASK_T13_SUBF.md](../analysis/deepseek/TASK_T13_SUBF.md) | T13_SUBF (12-12B). Read BRIEF_1212B.md first. | [t13_subf.md](../analysis/deepseek/t13_subf.md) | NO-GO |
| [TASK_T14_ARMA.md](../analysis/deepseek/TASK_T14_ARMA.md) | T14_ARMA. Read BRIEF_1213.md first, then t13_neg.md and t13_blind.md. | [t14_arma.md](../analysis/deepseek/t14_arma.md) | NO-GO |
| [TASK_T14_FINAL.md](../analysis/deepseek/TASK_T14_FINAL.md) | T14_FINAL. Read BRIEF_1213.md first, and memory rule: 1,301 teams tie at 0.531; pick by P( | [t14_final.md](../analysis/deepseek/t14_final.md) | GO |
| [TASK_T14_GUARD.md](../analysis/deepseek/TASK_T14_GUARD.md) | T14_GUARD. Read BRIEF_1213.md first. | [t14_guard.md](../analysis/deepseek/t14_guard.md) | NO-GO |
| [TASK_T14_PX.md](../analysis/deepseek/TASK_T14_PX.md) | T14_PX. Read BRIEF_1213.md first, then c13_pex.md and work/c13_pex_cell.py. | [t14_px.md](../analysis/deepseek/t14_px.md) | NO-GO |
| [TASK_T14_WILD.md](../analysis/deepseek/TASK_T14_WILD.md) | T14_WILD. Read BRIEF_1213.md first. Load the antialgorithm skill first. | [t14_wild.md](../analysis/deepseek/t14_wild.md) | MAYBE |
| [TASK_T15_FREE.md](../analysis/deepseek/TASK_T15_FREE.md) | T15_FREE. Read BRIEF_1213.md first (all rules hold). | [t15_free.md](../analysis/deepseek/t15_free.md) | NO-GO |
| [TASK_T15_ICEW.md](../analysis/deepseek/TASK_T15_ICEW.md) | T15_ICEW. Read BRIEF_1213.md first, then t14_wild.md (Idea 2: ICE/GL budget). | [t15_icew.md](../analysis/deepseek/t15_icew.md) | NO-GO |
| [TASK_T15_MID.md](../analysis/deepseek/TASK_T15_MID.md) | T15_MID. Read BRIEF_1213.md first, then t14_wild.md. | [t15_mid.md](../analysis/deepseek/t15_mid.md) | NO-GO |
| [TASK_T15_POOL.md](../analysis/deepseek/TASK_T15_POOL.md) | T15_POOL. Read BRIEF_1213.md first. | [t15_pool.md](../analysis/deepseek/t15_pool.md) | NO-GO |
| [TASK_T16_NEWA.md](../analysis/deepseek/TASK_T16_NEWA.md) | T16_NEWA. Read analysis/deepseek/BRIEF_1213.md first (all, incl. 19:00Z update). Before id | [t16_newa.md](../analysis/deepseek/t16_newa.md) | MAYBE |
| [TASK_T16_NEWB.md](../analysis/deepseek/TASK_T16_NEWB.md) | T16_NEWB. Read analysis/deepseek/BRIEF_1213.md first (all, incl. 19:00Z update). Before id | [t16_newb.md](../analysis/deepseek/t16_newb.md) | NO-GO |
| [TASK_T16_NEWC.md](../analysis/deepseek/TASK_T16_NEWC.md) | T16_NEWC: popularity / prior hail mary. | [t16_newc.md](../analysis/deepseek/t16_newc.md) | NO-GO |
| [TASK_T16_NEWD.md](../analysis/deepseek/TASK_T16_NEWD.md) | T16_NEWD: error anatomy hail mary. | [t16_newd.md](../analysis/deepseek/t16_newd.md) | GO |
| [TASK_T16_PICK.md](../analysis/deepseek/TASK_T16_PICK.md) | T16_PICK. Read analysis/deepseek/BRIEF_1213.md first (all of it, incl. the 19:00Z update), | [t16_pick.md](../analysis/deepseek/t16_pick.md) | read report |
| [TASK_T16_SLOTS.md](../analysis/deepseek/TASK_T16_SLOTS.md) | T16_SLOTS. Read analysis/deepseek/BRIEF_1213.md first (all of it, incl. the 19:00Z update) | [t16_slots.md](../analysis/deepseek/t16_slots.md) | read report |
| [TASK_TIERENS.md](../analysis/deepseek/TASK_TIERENS.md) | TASK_TIERENS — better sort of the deep PubChem tier with scorers we already have | [tierens.md](../analysis/deepseek/tierens.md) | NO-GO |
| [TASK_TTA.md](../analysis/deepseek/TASK_TTA.md) | TASK_TTA — test-time augmentation of the first-stage scorer | [tta.md](../analysis/deepseek/tta.md) | NO-GO |
| [TASK_VT2.md](../analysis/deepseek/TASK_VT2.md) | Job: build the VT2 (two-step virtual derivative) patch for the a511-nist notebook | [vt2_patch.md](../analysis/deepseek/vt2_patch.md) | read report |
| [TASK_CODEX1.md](../analysis/outside/TASK_CODEX1.md) | TASK_CODEX1 — new ideas for CASMI26 gold, each with a cheap leak-free test | [codex_ideas1.md](../analysis/outside/codex_ideas1.md) | read report |
| [TASK_CODEX2.md](../analysis/outside/TASK_CODEX2.md) | TASK_CODEX2 — is "parent-spectrum support" real, or library leak? | [codex_swap2.md](../analysis/outside/codex_swap2.md) | (no report) |
| [TASK_CODEX3.md](../analysis/outside/TASK_CODEX3.md) | TASK_CODEX3 — one new isomer discriminator, tested on 1,016 clean molecules | [codex_iso3.md](../analysis/outside/codex_iso3.md) | GO |
| [TASK_CODEX4.md](../analysis/outside/TASK_CODEX4.md) | TASK_CODEX4 — does CE-FPS add on top of the REAL pipeline? | [codex_iso4.md](../analysis/outside/codex_iso4.md) | GO |
| [TASK_CODEX5.md](../analysis/outside/TASK_CODEX5.md) | TASK_CODEX5 — chemistry diagnostic-ion rules for same-formula position isomers | [codex_iso5.md](../analysis/outside/codex_iso5.md) | (no report) |
| [TASK_CODEX6.md](../analysis/outside/TASK_CODEX6.md) | TASK_CODEX6 — peak-dropout stability (your idea 4 from ideas2_codex.md) | [codex_iso6.md](../analysis/outside/codex_iso6.md) | NO-GO |
| [TASK_CODEX7.md](../analysis/outside/TASK_CODEX7.md) | TASK_CODEX7 — tautomer-variant rescoring (idea 3 in analysis/deepseek/ideas2_glm.md) | [codex_iso7.md](../analysis/outside/codex_iso7.md) | NO-GO |
| [TASK_CODEX8.md](../analysis/outside/TASK_CODEX8.md) | TASK_CODEX8 — which offline judge predicts the board? | [codex_iso8.md](../analysis/outside/codex_iso8.md) | (no report) |
| [TASK_CODEX9.md](../analysis/outside/TASK_CODEX9.md) | TASK_CODEX9 — anti-popularity: demote a popular rank 1 when spectra disagree | [codex_iso9.md](../analysis/outside/codex_iso9.md) | read report |
| [TASK_IDEAS2_codex.md](../analysis/outside/TASK_IDEAS2_codex.md) | IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: codex) | [ANTIALGORITHM.md](../analysis/deepseek/ANTIALGORITHM.md) | read report |
