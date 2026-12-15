import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_jnliang import load_nets

t0 = time.time()
nets = load_nets()
print('all nets loaded ok', time.time() - t0, flush=True)
for k, v in nets.items():
    if isinstance(v, list):
        print(k, len(v), 'entries')
    else:
        print(k, type(v).__name__)
