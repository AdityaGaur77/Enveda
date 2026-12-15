"""R6 task 3: final-pick table for 12-14 with analysis/deepseek/r14_pick.py (model unchanged; prior 'coin' = its default).
Copy = p531s 0.531. n_r1 = estimated hidden rank-1 changes vs p531s (r2b arm b cap 15 on top of p531s).
Grid: every possible public score of each waiting probe -> P(private > copy), then the best PAIR (Kaggle keeps the better of 2 picks)."""
import sys, itertools; sys.path.insert(0,'analysis/deepseek'); import r14_pick as R
cal=R.calibrate()
def pw(n1,pub,nt=0,slots=None,prior='coin'):
    return R.row_probs(n1,nt,pub-R.SCORE_COPY,slots,cal,prior)
# estimates of hidden rank-1 changes vs p531s (see R6_FOR_MAIN.md s3 for each source)
WAIT={'p531r2d':30,'p531r2w':30,'p531r2x':45,'p531sib':18,'p531r2c':15}
TAIL={'p531r2c':400}            # neon17 re-sorts ranks 2-25 on most lists (KEEP1)
for prior in ('coin','history'):
    b=pw(15,0.535,prior=prior)
    print(f'\n### prior {prior}:  p531r2b (0.535, n1=15): P(win) {b["P_win"]:.3f} P(tie) {b["P_tie"]:.3f} E[dpriv] {b["mean"]:+.5f}')
    print('probe     n1  ' + ' '.join(f'{s:.3f}' for s in (0.529,0.531,0.533,0.535,0.537,0.539,0.541,0.543)))
    for nm,n1 in WAIT.items():
        row=[]
        for s in (0.529,0.531,0.533,0.535,0.537,0.539,0.541,0.543):
            nt=TAIL.get(nm,0); p=pw(n1,s,nt,(2,3,4,5,6,7,8,9,10) if nt else None,prior)
            row.append(p['P_win'])
        print(f'{nm:9s} {n1:3d}  '+' '.join(f'{x:.3f}' for x in row))
# pair rule check: with r2b fixed as pick 1, which waiting score makes it pick 2 vs r2b-alone pairs
print('\nrho used by the tool for two swap arms sharing the r2b base:',R.shared_rho(dict(name='p531r2b',family='swap',n1=15),dict(name='p531r2d',family='swap',n1=30)) if hasattr(R,'shared_rho') else 'n/a')
