# gated PubChem merge (v3.6, unchanged) -> submission.csv
def merge(base, base_keys, pc, pc_keys, slots, n=25):
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out
def promote(base, base_keys, pc, pc_keys, slots, n=25):
    # v47 (public b417 / V18): the top PubChem-only guess leads; every other entry keeps its usual merge slot
    usual = merge(base, base_keys, pc, pc_keys, slots, n=n)
    if not pc:
        return usual
    return ([pc[0]] + [x for x in usual if x != pc[0]])[:n]
def promo_fires(p, rel):
    S, pop = p.get('S'), float(p.get('top_pop') or 0.0)
    return bool((S is not None and float(S) > CFG['PROMO_S_TAU'] and pop >= CFG['PROMO_POP_TAU'])
                or rel > CFG['PROMO_REL_TAU'])
_b, _bk, _p, _pk = ['A', 'B', 'C'], ['ka', 'kb', 'kc'], ['X', 'Y'], ['kx', 'ky']
assert merge(_b, _bk, _p, _pk, [2, 4]) == ['A', 'X', 'B', 'Y', 'C']
assert promote(_b, _bk, _p, _pk, [2, 4]) == ['X', 'A', 'B', 'Y', 'C']
assert promote(_b, _bk, [], [], [2, 4]) == ['A', 'B', 'C']
print('v47 promotion: S_TAU', CFG['PROMO_S_TAU'], 'POP_TAU', CFG['PROMO_POP_TAU'], 'REL_TAU', CFG['PROMO_REL_TAU'], '| self-test OK')
rows, stats = [], dict(untouched=0, gentle=0, aggressive=0, no_pc=0, promoted=0, promo_error=0)
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    if p is None or not p['pc']:
        stats['no_pc'] += 1; final = smis
    elif lib_max >= LIB_TAU:
        stats['untouched'] += 1; final = smis
    else:
        rel = (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
        stats['aggressive' if rel > REL_TH else 'gentle'] += 1
        final = merge(smis, keys, p['pc'], p['pc_keys'], slots)
        try:
            if promo_fires(p, rel):
                final = promote(smis, keys, p['pc'], p['pc_keys'], slots); stats['promoted'] += 1
        except Exception as _e:          # any failure keeps the usual merge
            stats['promo_error'] += 1
    if not final: final = ['CCO']
    rows.append((mid, ';'.join(final[:25])))
print('merge stats', stats)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
json.dump(dict(secs=round(time.time() - T0), merge=stats, n_errors=n_err, families=MAN['families'],
               gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None), open('run_manifest.json', 'w'), indent=1)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()