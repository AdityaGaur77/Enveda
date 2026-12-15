"""Print the last lines of the r14n logs with sizes/mtimes (session-restart check)."""
import io, os, time
from pathlib import Path

W = Path(__file__).resolve().parent / 'work'
for f in ['r14n_npc.log', 'r14n_visible.log', 'r14n_vis2.log', 'r14n_tail2.log',
          'r14n_tail3.log', 'r14n_real12.log', 'r14n_e180x.log', 'r14n_price.log',
          'r14n_decomp.log', 'r14n_build.log', 'r14n_tail.log']:
    p = W / f
    try:
        lines = io.open(p, encoding='utf-8', errors='replace').read().splitlines()
        age = time.time() - os.path.getmtime(p)
        print(f'=== {f} ({len(lines)} lines, {age/3600:.1f} h old)')
        for L in lines[-6:]:
            print('  ' + L[:200])
    except Exception as e:
        print(f'=== {f} ERR {e!r}')
