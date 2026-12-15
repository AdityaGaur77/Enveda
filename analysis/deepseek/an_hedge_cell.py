# ===== ANALOG HEDGE: diversity swap at rank 2 when rank 1/2 are near copies =====
# Drop-in replacement for the shipped ANALOG cell (last cell of
# analysis/deepseek/casmi26-p514-kz.analog.ipynb). Identical to the shipped cell except:
#   * after the frozen 5-slot merge, a gated swap exchanges output rank 2 with the first
#     candidate in ranks 3-10 that is structurally different from rank 1
#     (Tanimoto(r1, cand) < _HEDGE_DELTA), and only when Tanimoto(rank1, rank2) >= _HEDGE_TAU.
#   * rank 1 is never touched; molecules the analog channel did not touch are never touched;
#     molecules with no qualifying swap-in keep the shipped list.
# Bench (analysis/deepseek/an_hedge.md, SIM instrument, 307 real final lists, split-half gate):
#   test half dMRR@25 +0.0040 [95% CI +0.0010, +0.0080]; fired rows 8 wins / 0 losses / 41 ties.
# Every failure path leaves submission.csv byte-identical (guards unchanged from the shipped cell).

_ANALOG_NOTEBOOK = True
"""ANALOG overlay: analogue voting over the deep PubChem tier (analysis/deepseek/analog.md),
with the AN-HEDGE rank-2 diversity swap (analysis/deepseek/an_hedge.md)."""

_HEDGE_TAU = 0.55    # fire when Tanimoto(rank1, rank2) >= tau   (fit half of the SIM bench)
_HEDGE_DELTA = 0.5   # swap-in must satisfy Tanimoto(rank1, cand) < delta

_AN_STATE = {}


def _analog_left(nominal, grace=300.0):
    import time
    t = globals().get('NB_T0')
    if not isinstance(t, (int, float)):
        return float('inf')
    return 8.75 * 3600 - (time.time() - float(t)) - 300.0 - grace - float(nominal)


def _analog_init(mass_p, off_p, buf_p):
    import numpy as np
    _AN_STATE['mass'] = np.load(mass_p, mmap_mode='r')
    _AN_STATE['off'] = np.load(off_p, mmap_mode='r')
    _AN_STATE['buf'] = np.load(buf_p, mmap_mode='r')
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    _AN_STATE['Chem'] = Chem
    _AN_STATE['gen'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _analog_window(neutral, ppm=None):
    import numpy as np
    mass, off, buf = _AN_STATE['mass'], _AN_STATE['off'], _AN_STATE['buf']
    if ppm is None:
        ppm = float(_AN_STATE.get('ppm', 10.0))
    tol = float(neutral) * float(ppm) * 1e-6
    lo = int(np.searchsorted(mass, float(neutral) - tol, 'left'))
    hi = int(np.searchsorted(mass, float(neutral) + tol, 'right'))
    if hi <= lo:
        return []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return [raw[o[i] - base:o[i + 1] - base].decode('ascii', 'ignore') for i in range(hi - lo)]


def _analog_canon(mol):
    Chem = _AN_STATE['Chem']
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def _hedge_fp(smi):
    """Stereo-stripped Morgan fingerprint, or None (same canon convention as the analog vote)."""
    try:
        Chem, gen = _AN_STATE['Chem'], _AN_STATE['gen']
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprint(m)
    except Exception:
        return None


def _hedge_swap(merged):
    """AN-HEDGE: if rank 1 and rank 2 are near copies, exchange rank 2 with the first candidate
    in ranks 3-10 that is structurally different from rank 1. Rank 1 never moves; any error
    or missing piece returns the list unchanged."""
    try:
        n = len(merged)
        if n < 3 or _HEDGE_TAU is None:
            return merged
        from rdkit import DataStructs
        f0 = _hedge_fp(merged[0])
        f1 = _hedge_fp(merged[1])
        if f0 is None or f1 is None:
            return merged
        if DataStructs.TanimotoSimilarity(f0, f1) < float(_HEDGE_TAU):
            return merged
        for j in range(2, min(10, n)):
            fj = _hedge_fp(merged[j])
            if fj is None:
                continue
            if DataStructs.TanimotoSimilarity(f0, fj) < float(_HEDGE_DELTA):
                out = list(merged)
                out[1], out[j] = out[j], out[1]
                return out
        return merged
    except Exception:
        return merged


def _analog_score_one(task):
    """task = (mid, neutral_mass, [(weight, smiles), ...]) -> (mid, [(smiles, score), ...], n_rows)."""
    import time
    from rdkit import DataStructs
    mid, neutral, anchors = task
    if time.monotonic() > _AN_STATE.get('deadline', float('inf')):
        return mid, [], 0
    Chem, gen = _AN_STATE['Chem'], _AN_STATE['gen']
    fps = []
    for w, smi in anchors:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        fps.append((float(w), gen.GetFingerprint(m)))
    if not fps:
        return mid, [], 0
    rows = _analog_window(neutral)
    best = {}
    seen = set()
    for smi in rows:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        canon = _analog_canon(m)
        if canon in seen:
            continue
        seen.add(canon)
        fp = gen.GetFingerprint(m)
        score = 0.0
        for w, afp in fps:
            t = DataStructs.TanimotoSimilarity(fp, afp)
            if w * t > score:
                score = w * t
        if canon not in best or score > best[canon][0]:
            best[canon] = (score, smi)
    top = sorted(best.values(), key=lambda x: -x[0])
    return mid, [(s, round(float(v), 6)) for v, s in top], len(rows)


def _analog_score_chunk(tasks):
    return [_analog_score_one(t) for t in tasks]


def _analog_merge(base, new, positions=(2, 4, 6, 8, 10)):
    """Frozen 5-slot merge: new[j] after base[j] (1-based output ranks 2,4,6,8,10), base order otherwise."""
    head = list(base[:len(positions)])
    tail = list(base[len(positions):])
    out = []
    for i, item in enumerate(head):
        out.append(item)
        if i < len(new):
            out.append(new[i])
    if len(base) < len(positions):
        out.extend(new[len(base):])
    out.extend(tail)
    seen, dedup = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            dedup.append(s)
    return dedup[:25]


def _analog_overlay(work='/kaggle/working', inp='/kaggle/input', enabled=True, kmax=5, ppm=10.0,
                    workers=4, nominal_s=5400.0, min_new_frac=0.05):
    import json
    import os
    import time
    import uuid
    from pathlib import Path

    import numpy as np
    import pandas as pd

    t0 = time.monotonic()
    audit = dict(version='analog-1.2.0-hedge', status='started', kmax=int(kmax), ppm=float(ppm),
                 positions=[2, 4, 6, 8, 10], hedge=dict(tau=float(_HEDGE_TAU), delta=float(_HEDGE_DELTA)))
    target = Path(work) / 'submission.csv'
    left = _analog_left(nominal_s)
    try:
        if not enabled:
            audit['status'] = 'disabled'
        elif not target.is_file():
            audit['status'] = 'no submission.csv'
        elif left < 300.0:
            audit['status'] = 'skipped: session guard'
        else:
            before = target.read_bytes()
            sub = pd.read_csv(target, dtype=str, keep_default_na=False)
            if list(sub.columns) != ['molecule_id', 'smiles']:
                raise ValueError('unexpected submission columns %r' % (list(sub.columns),))
            lists = {}
            for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
                cands = [x for x in str(s).split(';') if x]
                if cands:
                    lists[m] = cands
            if not lists or any(len(v) > 25 for v in lists.values()):
                raise ValueError('submission lists malformed')

            def find(name):
                hits = sorted(Path(inp).rglob(name), key=lambda p: len(str(p)))
                return hits[0] if hits else None

            mass_p, off_p, buf_p = find('pc_mass.npy'), find('pc_off.npy'), find('pc_smiles.npy')
            test_p = find('test.parquet')
            train_p = find('train.parquet')
            if not (mass_p and off_p and buf_p):
                audit['status'] = 'no PubChem tier asset (pc_mass/off/smiles.npy)'
                raise SystemExit
            if test_p is None or train_p is None:
                audit['status'] = 'no test/train parquet'
                raise SystemExit

            test = pd.read_parquet(test_p)
            ids = set(lists) & set(test.molecule_id.astype(str))
            audit['molecules'] = len(ids)
            if not ids:
                audit['status'] = 'no overlapping molecule ids'
                raise SystemExit

            reserve = 900.0
            budget = max(120.0, min(float(nominal_s), left - reserve))
            deadline = t0 + budget
            spectra = build_spectra(test, ids, deadline)
            if not spectra:
                audit['status'] = 'no query spectra for [M+H]+/[M-H]-'
                raise SystemExit
            library, structures = load_library(train_p, deadline)
            raw = library_raw_edges(spectra, library, deadline)
            audit['library_entries'] = {a: int(len(library[a]['prec'])) for a in library}
            audit['raw_edges'] = len(raw)

            best = {}
            for q, ik, adduct, cosine, matches, qprec, lprec, *_ in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
                old = best.get((q, ik))
                if old is None or cosine > old[0]:
                    best[(q, ik)] = (float(cosine), adduct, float(qprec))
            per = {}
            for (q, ik), (cosine, adduct, qprec) in best.items():
                if ik not in structures:
                    continue
                per.setdefault(q, []).append((cosine, ik, adduct, qprec))
            anchors = {}
            for q, items in per.items():
                items.sort(key=lambda x: (-x[0], x[1]))
                anchors[q] = ([(max(0.0, c) ** 4, structures[ik]) for c, ik, _, _ in items[:int(kmax)]],
                              items[0][2], items[0][3])
            audit['with_anchors'] = len(anchors)
            audit['identity_anchors'] = int(sum(1 for q in anchors if anchors[q][0][0][0] >= 0.999))

            tasks = []
            for mid, (anc, adduct, qprec) in anchors.items():
                sign = -1.00728 if str(adduct).endswith('+') else 1.00728
                tasks.append((mid, float(qprec) + sign, anc))
            if not tasks:
                audit['status'] = 'no anchors -> tier untouched'
                raise SystemExit

            _analog_init(str(mass_p), str(off_p), str(buf_p))
            _AN_STATE['deadline'] = deadline
            _AN_STATE['ppm'] = float(ppm)
            got = {}
            import multiprocessing as mp
            if int(workers) > 1 and 'fork' in mp.get_all_start_methods():
                import multiprocessing as mp
                ctx = mp.get_context('fork') if hasattr(mp, 'get_context') and 'fork' in mp.get_all_start_methods() else mp
                chunks = [tasks[i::int(workers)] for i in range(int(workers))]
                with ctx.Pool(int(workers)) as pool:
                    for part in pool.map(_analog_score_chunk, chunks):
                        for mid, cands, n_rows in part:
                            got[mid] = (cands, n_rows)
            else:
                for task in tasks:
                    mid, cands, n_rows = _analog_score_one(task)
                    got[mid] = (cands, n_rows)

            changed, new_total, firsts, rows_total, hedge_fired = 0, 0, [], 0, 0
            out = {}
            for mid in sub.molecule_id.astype(str):
                base = lists.get(mid)
                if base is None:
                    continue
                cands, n_rows = got.get(mid, ([], 0))
                rows_total += n_rows
                have = set()
                for s in base:
                    m = _AN_STATE['Chem'].MolFromSmiles(s)
                    if m is not None:
                        have.add(_analog_canon(m))
                new = []
                for smi, _score in cands:
                    if len(new) >= 5:
                        break
                    m = _AN_STATE['Chem'].MolFromSmiles(smi)
                    if m is None or _analog_canon(m) in have:
                        continue
                    new.append(smi)
                if not new:
                    out[mid] = base
                    continue
                plain = _analog_merge(base, new)
                merged = _hedge_swap(plain)
                if merged != plain:
                    hedge_fired += 1
                if merged != base:
                    changed += 1
                    new_total += len(new)
                    firsts.append(merged.index(new[0]) + 1 if new[0] in merged else 0)
                out[mid] = merged

            frac = changed / max(len(ids), 1)
            audit.update(windows_scored=rows_total, changed=changed, new_candidates=new_total,
                         changed_frac=round(frac, 3), hedge_fired=int(hedge_fired),
                         first_positions={p: int(sum(1 for x in firsts if x == p)) for p in sorted(set(firsts))})
            if changed == 0:
                audit['status'] = 'applied, no list changed'
                raise SystemExit
            if frac < float(min_new_frac):
                audit['status'] = 'no-op: %.3f of molecules changed (< %.2f)' % (frac, min_new_frac)
                raise SystemExit

            rows = []
            for mid in sub.molecule_id.astype(str):
                v = out.get(mid) or lists.get(mid)
                if v is None:
                    continue
                if not (1 <= len(v) <= 25) or len(set(v)) != len(v):
                    raise ValueError('list invalid for %s' % mid)
                rows.append((mid, ';'.join(v)))
            res = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
            if list(res.molecule_id.astype(str)) != list(sub.molecule_id.astype(str)):
                raise ValueError('molecule order changed')
            after = res.to_csv(index=False).encode('utf-8')
            if target.read_bytes() != before:
                raise RuntimeError('submission changed concurrently')
            backup = Path(work) / 'submission_pre_analog.csv'
            if not backup.exists():
                backup.write_bytes(before)
            tmp = target.with_name('submission.analog.%s.tmp.csv' % uuid.uuid4().hex)
            tmp.write_bytes(after)
            if list(pd.read_csv(tmp, dtype=str, keep_default_na=False).molecule_id.astype(str)) != list(sub.molecule_id.astype(str)):
                tmp.unlink()
                raise ValueError('round-trip molecule order changed')
            if target.read_bytes() != before:
                tmp.unlink()
                raise RuntimeError('submission changed before commit')
            os.replace(tmp, target)
            audit['status'] = 'applied'
    except SystemExit:
        pass
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:400])
    audit['elapsed_s'] = round(time.monotonic() - t0, 1)
    try:
        with (Path(work) / 'analog_audit.json').open('w', encoding='utf-8', newline='\n') as handle:
            json.dump(audit, handle, ensure_ascii=False, indent=2, default=str)
            handle.write('\n')
    except Exception:
        pass
    print('[analog-hedge]', audit, flush=True)
    return audit


if _ANALOG_NOTEBOOK and globals().get('PIPELINE_DONE', False):
    _analog_audit = _analog_overlay(work=str(globals().get('ROOT', '/kaggle/working')),
                                    inp=str(globals().get('INPUT', '/kaggle/input')),
                                    enabled=True, workers=4)
