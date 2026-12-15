import sys
sys.path.insert(0, 'analysis/deepseek')
import r14_pick as R

c = R.calibrate()
xe = R.row_probs(333, 0, -0.005, None, c, "coin")
pos = R.row_probs(27, 0, -0.004, None, c, "coin")
for name, r in (("xe", xe), ("pos", pos)):
    print(name, "mean %.5f sd %.5f Pwin %.4f Ptie %.4f" %
          (r["mean"], r["sd"], r["P_win"], r["P_tie"]))
for rho in (0.0, 0.237, 0.5, 1.0):
    print("rho", rho, "pair", R.pair_prob(xe, pos, rho))
print("indep from marginals", 1 - (1 - xe["P_win"]) * (1 - pos["P_win"]))
