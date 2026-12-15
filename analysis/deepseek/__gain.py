import numpy as np
c3 = 0.42
def gain(reach, p, per):
    q = c3 * reach * p
    return q, q * 125, q * 125 * per
rows = [
 ('reach * sanpier sib top1 (25.8%), insert at rank 2', 0.0807, 0.258, 1/2/125),
 ('reach * sanpier aug top1 (17.6%), replace rank 1', 0.0807, 0.176, 1/125),
 ('class3 reach 4.44% * sib top1 25.8%, rank 2', 0.0444, 0.258, 1/2/125),
 ('class3 reach 4.44% * aug top1 17.6%, rank 1', 0.0444, 0.176, 1/125),
 ('tims reach 7.80% * sib top1 28.3%, rank 2', 0.078, 0.283, 1/2/125),
 ('tims reach 7.80% * aug top1 19.6%, rank 1', 0.078, 0.196, 1/125),
 ('isobench reach 4.88% * lite sib top1 20.8%, rank 2', 0.0488, 0.208, 1/2/125),
]
for n, r, p, per in rows:
    q, m, g = gain(r, p, per)
    print(f'{n:52s} q={100*q:.3f}%  mol={m:.2f}  gain={g:+.4f}')
print()
for n, r in [('hardbench oracle reach', 0.0807), ('class3 oracle 4.44%', 0.0444), ('isobench oracle', 0.0488), ('any positional 20.8%', 0.208)]:
    q = c3 * r
    print(f'{n:52s} q={100*q:.2f}%  mol={q*125:.1f}  gain@rank1={q:+.4f}')
print()
print('top1 rate needed for +0.015 at reach 8.07%:', round(0.015 / (c3 * 0.0807), 3))
print('top1 rate needed for +0.015 at reach 4.44%:', round(0.015 / (c3 * 0.0444), 3))
print('top1 rate needed for +0.015 at reach 20.8%:', round(0.015 / (c3 * 0.208), 3))
