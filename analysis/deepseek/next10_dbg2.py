"""How often does kz actually move anything, and do the allowed groups coincide with no-change?"""
import json
import sys
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402
sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
import next10_bench2 as B  # noqa: E402


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    for pname, rows in (('CLEAN', [m for m in mols if not m['truth_in_msg']]),
                        ('NOT_TRAIN', [m for m in mols if not m['truth_in_msg_train']])):
        moved = sum(1 for m in rows if B.fuse_on(m, list(range(len(m['smis']))), (0.5, 0.5)) !=
                    list(range(len(m['smis']))))
        moved85 = sum(1 for m in rows if B.fuse_on(m, list(range(len(m['smis']))), (0.5, 0.85)) !=
                      list(range(len(m['smis']))))
        moved_k3 = sum(1 for m in rows if B.fuse_on(m, list(range(len(m['smis']))), (0.5, 0.5), koff=3) !=
                       list(range(len(m['smis']))))
        print(f'{pname} n={len(rows)}  kz moves order in {moved}'
              f'  [0.5,0.85] {moved85}  k=3 {moved_k3}')
        # how many molecules have at least one 3+ member group with both models covering >=2
        n3 = 0
        for m in rows:
            g = {}
            for i, f in enumerate(m['fms'][:25]):
                g.setdefault(f, []).append(i)
            for f, idx in g.items():
                if len(idx) >= 3:
                    ci = sum(m['sc']['metfrag'].get(m['smis'][i]) is not None for i in idx)
                    cg = sum(m['sc']['glacier'].get(m['smis'][i]) is not None for i in idx)
                    if ci >= 2 and cg >= 2:
                        n3 += 1
                        break
        print(f'   molecules with a >=3-member both-covered group: {n3}')


if __name__ == '__main__':
    main()
