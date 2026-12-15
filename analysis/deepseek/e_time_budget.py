# Budget model for p524 cell_40 (icegl2). Constants measured in e_time_measure.py.
GUARD_S = 8.75 * 3600
SUBTRACT = 300.0
ICE_NEED = 1424.0  # 400 mols x 145.4 jobs/mol / 41.6 pred/s + 25s load
GL_NEED = 695.0    # 400 mols x 145.4 jobs/mol / 85.9 pred/s + 18s load


def left0(T_h):
    return GUARD_S - T_h * 3600 - SUBTRACT


def budget(left, nominal=1500.0):
    grace = 300.0 if left > nominal + 600.0 else 60.0
    return min(nominal, left - grace - 60.0)


print('cell40_start_h  left0_s  ICE_bud_s(GL_bud_s sequential)  GL_cover%  concurrent_bud  GL_cover%')
for T in [7.0, 7.5, 7.8, 8.0, 8.1, 8.2, 8.3, 8.4]:
    L = left0(T)
    bi = budget(L)
    if bi < 120:
        seq = 'SKIP'
    else:
        # GL recomputes budget after ICE actually burns its budget (worst case) or its need (best case).
        Lg = L - min(bi, ICE_NEED)
        bg = budget(Lg)
        seq = '%d (%.0f)' % (bi, bg) if bg >= 120 else '%d (SKIP)' % bi
    cov = 100.0 * min(1.0, max(0.0, bg / GL_NEED)) if isinstance(bg, (int, float)) else 0.0
    bc = budget(L)  # same snapshot for both when launched together
    covc = 100.0 * min(1.0, max(0.0, bc / GL_NEED))
    print('%6.1f  %8.0f  %-24s  %7.1f  %8.0f  %7.1f' % (T, L, seq, cov, bc, covc))

print()
print('Sequential cell-40 wall (both full budgets): %.0f s; concurrent on 2 T4: %.0f s; saved %.0f s' % (
    ICE_NEED + GL_NEED, max(ICE_NEED, GL_NEED), min(ICE_NEED, GL_NEED)))
