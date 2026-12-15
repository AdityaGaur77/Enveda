import os, glob
for d in ['work/out_gnet', 'analysis/deepseek/p524_kaggle_out', 'analysis/deepseek/r12_panel',
          'work/meta_r2b', 'work/out_gr2w', 'work/out_r2b', 'analysis/deepseek/work/r5bench/ice_smoke']:
    print('='*20, d)
    if not os.path.isdir(d):
        print('missing'); continue
    for e in sorted(os.listdir(d)):
        p = os.path.join(d, e)
        if os.path.isdir(p):
            print('  DIR', e, len(os.listdir(p)))
        else:
            print(f"  {os.path.getsize(p):>10} {e}")
