# ── Stage 8e: R14-PLANT — demote a rank-1 leader whose only LOTUS provenance is non-plant ─────────
# Third rule of the NPX / E180X family. Offline verdict: NO-GO (analysis/deepseek/r14_plant.md §6),
# so the arm ships DISABLED: set ENABLE_R14PLANT = True to arm it (probe / board test).
#
# Rule (rank-1 swap only, alt must sit at ranks 2-5):
#   leader is non-plant-only in LOTUS/NPAtlas  (kingdoms present, no Archaeplastida, >=1 of
#                                              Fungi/Metazoa/Bacteria)
#   leader rests on ONE organism record        (n_organisms <= 1: a single stray non-plant record)
#   a plant-provenance NP sits at ranks 2-5    -> promote the first such candidate to rank 1,
#                                                the old leader takes its slot.
#
# Data: one key table, either
#   (a) r14_plant_keys.parquet  — 1.6 MB, columns k/plant/nonplant/norg  (recommended upload), or
#   (b) natural_products.parquet from the p524 natural_product_knowledge_table (9.6 MB) with
#       kingdoms + n_organisms columns (the file E180X already reads).
# Both are far below the 500 MB Kaggle dataset limit. Nothing else is needed; the candidate keys
# come from RDKit (SMILES -> InChIKey14) exactly as E180X does it.
#
# p531s insertion: new cell immediately AFTER cell 25 (E180X demotion) and before cell 26
# (report cell); it must run before the overlay/e160 fusion cells (cell 36/37) touch
# submission.csv. Anchor: paste directly below the `ex_run(...)` commit block of cell 25.
import csv
import io
import json
import os
import time
import uuid
from pathlib import Path

_PL_ON = bool(globals().get('ENABLE_R14PLANT', False))       # NO-GO offline: off by default
_PL_CAP_S = float(globals().get('R14PLANT_BUDGET_S', 600.0))
_PL_SESSION_S = float(globals().get('R14PLANT_SESSION_S', 8.80 * 3600))
_PL_VERSION = '1.0.0'
_PL_MAX_ALT = int(globals().get('R14PLANT_MAX_ALT_RANK', 5))   # alt may sit at ranks 2..5
_PL_WEAK_NORG = int(globals().get('R14PLANT_WEAK_MAX_NORG', 1))


def pl_load_keys(inp, deadline=None):
    """Return (plant, nonplant, norg dict) from the compact parquet or the knowledge table."""
    import pyarrow.parquet as pq

    def find(name):
        hits = sorted((p for p in Path(inp).rglob(name) if 'sample_submission' not in p.parts),
                      key=lambda p: len(str(p)))
        return hits[0] if hits else None

    plant, nonplant, norg = set(), set(), {}

    compact = find('r14_plant_keys.parquet')
    if compact is not None:
        df = pq.read_table(compact, columns=['k', 'plant', 'nonplant', 'norg']).to_pandas()
        plant = set(df.loc[df['plant'] == 1, 'k'].astype(str))
        nonplant = set(df.loc[(df['nonplant'] == 1) & (df['plant'] == 0), 'k'].astype(str)) - plant
        norg = dict(zip(df['k'].astype(str), df['norg'].astype(int)))
        return plant, nonplant, norg, dict(table='r14_plant_keys.parquet', rows=len(df))

    full = find('natural_products.parquet')
    if full is not None:
        cols = pq.read_schema(full).names
        if 'kingdoms' in cols and 'n_organisms' in cols:
            key_col = 'scorer_key' if 'scorer_key' in cols else 'ik14'
            df = pq.read_table(full, columns=[key_col, 'kingdoms', 'n_organisms']).to_pandas()
            low = df['kingdoms'].fillna('').astype(str).str.lower()
            has = low.str.len() > 0
            arch = has & low.str.contains('archaeplastida')
            other = has & ~low.str.contains('archaeplastida') & low.str.contains('fungi|metazoa|bacteria')
            plant = set(df.loc[arch, key_col].astype(str))
            nonplant = set(df.loc[other & ~arch, key_col].astype(str)) - plant
            norg = dict(zip(df[key_col].astype(str),
                            df['n_organisms'].fillna(0).astype(int)))
            return plant, nonplant, norg, dict(table='natural_products.parquet', rows=len(df))
    return set(), set(), {}, dict(table=None, rows=0)


def pl_keyer():
    """SMILES -> InChIKey14, cached, tolerant of junk (mirrors E180X's keyer)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]
    return key


def pl_swap(cands, keys, plant, nonplant, norg,
            max_alt=_PL_MAX_ALT, weak_norg=_PL_WEAK_NORG):
    """Rank-1 swap: weak non-plant-only leader -> first plant NP at ranks 2..max_alt.

    cands : list of candidate strings (SMILES or keys), rank order
    keys  : same-length list of InChIKey14 (None where unparseable)
    Returns a new list; the member multiset is unchanged.
    """
    n = len(cands)
    if n < 2 or not keys:
        return list(cands)
    lead = keys[0]
    if lead is None or lead not in nonplant or lead in plant:
        return list(cands)
    if int(norg.get(lead, 0)) > int(weak_norg):
        return list(cands)
    stop = min(int(max_alt) - 1, n - 1)      # ranks 2..max_alt  ==  indices 1..max_alt-1
    for i in range(1, stop + 1):
        k = keys[i]
        if k is not None and k in plant:
            # plain swap of the two slots: only these two members change position
            return [cands[i]] + list(cands[1:i]) + [cands[0]] + list(cands[i + 1:])
    return list(cands)


def pl_run(work, inp, pipeline_done, enabled=True, cap_s=_PL_CAP_S):
    """Apply the rule to submission.csv. Fail-closed: any error keeps the original bytes."""
    started = time.monotonic()
    audit = dict(version=_PL_VERSION, status='started', max_alt_rank=_PL_MAX_ALT,
                 weak_max_norg=_PL_WEAK_NORG)
    target = Path(work) / 'submission.csv'
    try:
        if not enabled:
            audit['status'] = 'disabled'
        elif not pipeline_done:
            audit['status'] = 'fast commit: original bytes kept'
        elif not target.is_file():
            audit['status'] = 'skipped: submission.csv absent'
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode('utf-8'), newline='')))
            if not rows or rows[0] != ['molecule_id', 'smiles']:
                raise ValueError('invalid submission header')
            lists = {r[0]: r[1].split(';') for r in rows[1:]}
            plant, nonplant, norg, info = pl_load_keys(inp, deadline)
            audit.update(info)
            if not plant or not nonplant:
                raise FileNotFoundError('no plant/nonplant key table with provenance columns found')
            key = globals().get('ex_keyer')() if callable(globals().get('ex_keyer')) else pl_keyer()
            output, stats = {}, dict(fires=0, lead_nonplant=0, top5_plant=0, unkeyed=0)
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError('R14PLANT time budget exhausted')
                keys = [key(s) for s in cands]
                stats['unkeyed'] += sum(k is None for k in keys)
                stats['lead_nonplant'] += bool(keys and keys[0] in nonplant and keys[0] not in plant)
                stats['top5_plant'] += any(k in plant for k in keys[1:5])
                new = pl_swap(cands, keys, plant, nonplant, norg)
                if new != list(cands) and new[0] != cands[0]:
                    stats['fires'] += 1
                output[mid] = new
            changed = sum(output[m] != lists[m] for m in lists)
            top1 = sum(output[m][0] != lists[m][0] for m in lists)
            audit.update(stats, molecules=len(lists), changed_lists=changed, top1_changed=top1)
            if changed:
                stream = io.StringIO(newline='')
                writer = csv.writer(stream, lineterminator='\n')
                writer.writerow(['molecule_id', 'smiles'])
                writer.writerows((m, ';'.join(output[m])) for m in lists)
                after = stream.getvalue().encode('utf-8')
                check = {r[0]: r[1].split(';')
                         for r in list(csv.reader(io.StringIO(after.decode('utf-8'), newline='')))[1:]}
                if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError('candidate permutation check failed')
                if target.read_bytes() != before:
                    raise RuntimeError('submission changed concurrently')
                (Path(work) / 'submission_pre_r14plant.csv').write_bytes(before)
                tmp = target.with_name('submission.csv.r14plant_' + uuid.uuid4().hex)
                with tmp.open('xb') as handle:
                    handle.write(after)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
            audit['status'] = 'applied'
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:500])
    audit['elapsed_s'] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / 'r14plant_audit.json').write_text(json.dumps(audit, indent=2, default=str) + '\n',
                                                        encoding='utf-8')
    except Exception:
        pass
    return audit


# ── commit-mode self-test: synthetic sets, no files touched ───────────────────────────────────────
def _pl_selftest():
    P, N = {'PL1', 'PL2'}, {'NP1', 'NP2'}
    norg = {'NP1': 1, 'NP2': 3}
    # 1. weak non-plant leader, plant at rank 2 -> swap
    got = pl_swap(list('abcde'), ['NP1', 'PL1', 'x', 'y', 'z'], P, N, norg)
    assert got == ['b', 'a', 'c', 'd', 'e'], got
    # 2. plant only at rank 4 -> swap ranks 1 and 4, the middle slots keep their members
    got = pl_swap(list('abcde'), ['NP1', 'x', 'y', 'PL2', 'z'], P, N, norg)
    assert got == ['d', 'b', 'c', 'a', 'e'], got
    # 3. leader is a plant NP -> untouched
    assert pl_swap(list('abcde'), ['PL1', 'NP1', 'x', 'y', 'z'], P, N, norg) == list('abcde')
    # 4. non-plant leader with >1 organism record -> untouched
    assert pl_swap(list('abcde'), ['NP2', 'PL1', 'x', 'y', 'z'], P, N, norg) == list('abcde')
    # 5. plant only at rank 6 -> untouched
    assert pl_swap(list('abcdef'), ['NP1', 'x', 'y', 'z', 'w', 'PL1'], P, N, norg) == list('abcdef')
    # 6. leader absent from the table -> untouched
    assert pl_swap(list('abcde'), ['zz', 'PL1', 'x', 'y', 'z'], P, N, norg) == list('abcde')
    # 7. short list / unkeyable entries -> untouched, never raises
    assert pl_swap(['a'], ['NP1'], P, N, norg) == ['a']
    assert pl_swap(list('ab'), [None, None], P, N, norg) == ['a', 'b']
    # 8. multiset is preserved in every swap
    for keys in (['NP1', 'PL1', 'x', 'y', 'z'], ['NP1', 'x', 'y', 'PL2', 'z']):
        out = pl_swap(list('abcde'), keys, P, N, norg)
        assert sorted(out) == sorted('abcde')
    return True


if globals().get('_PL_NOTEBOOK_RUN', True) and 'ROOT' in globals():
    import time as _pl_t
    import json as _pl_json
    _pl_left = _PL_SESSION_S - (_pl_t.time() - float(globals().get('NB_T0', _pl_t.time())))
    if not _PL_ON:
        _pl_audit = pl_run(str(ROOT), str(INPUT), bool(globals().get('PIPELINE_DONE')), enabled=False)
        print('[r14plant] disabled (offline verdict NO-GO; set ENABLE_R14PLANT=True to arm)',
              _pl_json.dumps(_pl_audit), flush=True)
    elif bool(globals().get('PIPELINE_DONE')):
        if _pl_left < 180:
            print('[r14plant] skipped: session time guard, %.0f s left' % _pl_left, flush=True)
        else:
            _pl_audit = pl_run(str(ROOT), str(INPUT), True, enabled=_PL_ON,
                               cap_s=min(_PL_CAP_S, _pl_left - 90))
            print('[r14plant]', _pl_json.dumps(_pl_audit), flush=True)
    else:
        try:
            _pl_t0 = _pl_t.monotonic()
            assert _pl_selftest()
            print(f'[r14plant] commit self-test passed | {_pl_t.monotonic() - _pl_t0:.1f} s', flush=True)
        except Exception as _pl_exc:
            print('[r14plant] commit dry run FAILED:', repr(_pl_exc)[:400], flush=True)


if __name__ == '__main__':
    assert _pl_selftest()
    print('self-test passed')
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'submission.csv')
    with open(p, 'w', newline='') as f:
        f.write('molecule_id,smiles\nM1,CCO;c1ccccc1;CCN\nM2,CCO;CCN\n')
    globals()['_PL_SESSION_S'] = 1e9
    print(pl_run(d, r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work', True, enabled=True))
