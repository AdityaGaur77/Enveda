# ===== ANALOG + PICK5: analogue vote, the 5 inserted keys chosen by a fused model+vote score =====
# Re-scores every PubChem tier row by its structural similarity to the structures of the k nearest
# measured library spectra (train.parquet). The best `kmax` new structures are inserted at output
# ranks 2,4,6,8,10 (the frozen 5-slot merge measured in analysis/deepseek/analog.md).
#
# PICK5 (an_full.md §7): the top-25 rows of the analogue vote are re-scored by the spectrum model
# and the five inserted keys are chosen by z(model) + z(amax) instead of by amax alone. The model
# is the notebook's own BUNDLE (globals()['BUNDLE'], final_model.pt + config.json); if the bundle,
# config or torch is missing the cell silently returns the shipped pure-amax order. Model
# fingerprints use the bundle's own features.structure, so they are exactly the training features.
#
# Every failure path leaves submission.csv byte-identical; the pick5 stage is fail-soft (a model
# error degrades one task to the shipped amax order, it never aborts the overlay).
_ANALOG_NOTEBOOK = True
"""ANALOG + PICK5 overlay: analogue voting over the deep PubChem tier (analysis/deepseek/analog.md)."""

_AN_STATE = {}
_PICK5_ON = True
_PICK5_POOL = 25          # rows of the analogue vote the model re-scores (an_full.md §1: 3 ms/task)
_PICK5_CKPT = 'final_model.pt'
_PICK5_W = {}


def _pick5_load():
    """Lazy model load from globals()['BUNDLE'] in a private module namespace.

    Returns True when the model is usable. Never raises: a missing bundle/config/checkpoint, a
    torch import failure or a state_dict mismatch all return False and the cell keeps amax order.
    """
    if 'ok' in _PICK5_W:
        return bool(_PICK5_W['ok'])
    _PICK5_W['ok'] = False
    try:
        import importlib.util
        import json
        import sys
        import types
        from pathlib import Path
        bundle = globals().get('BUNDLE')
        if not bundle:
            return False
        bundle = Path(str(bundle))
        if not (bundle / 'config.json').is_file() or not (bundle / _PICK5_CKPT).is_file():
            return False
        import torch
        package = '_casmi_own'
        p = types.ModuleType(package)
        p.__path__ = [str(bundle)]
        sys.modules[package] = p
        for name in ('features', 'model'):
            spec = importlib.util.spec_from_file_location(package + '.' + name, bundle / (name + '.py'))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        feat = sys.modules[package + '.features']
        cls = sys.modules[package + '.model'].SpectrumCandidateModel
        cfg = json.loads((bundle / 'config.json').read_text())
        model = cls(cfg)
        ck = torch.load(bundle / _PICK5_CKPT, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['state_dict'])
        model.eval()
        torch.set_num_threads(1)
        _PICK5_W.update(ok=True, torch=torch, feat=feat, cfg=cfg, model=model,
                        bundle=str(bundle), ckpt=_PICK5_CKPT)
    except Exception:
        _PICK5_W['ok'] = False
    return bool(_PICK5_W['ok'])


def _pick5_score_pool(pool, records):
    """Reorder [(amax, smiles, canon)] by z(model)+z(amax) over the pool; None on any failure.

    `records` are the query's raw spectra rows ({mzs, intensities, precursor_mz, adduct,
    ionization_mode, collision_energy}); the bundle's features.peaks/metadata do the preprocessing,
    exactly as neural_scores.py does, and every observed spectrum is averaged.
    """
    import numpy as np
    if not _PICK5_ON or not pool or not records or not _pick5_load():
        return None
    try:
        torch, feat, cfg, model = _PICK5_W['torch'], _PICK5_W['feat'], _PICK5_W['cfg'], _PICK5_W['model']
        prepared = []
        for r in records[:3]:
            p, n = feat.peaks(r['mzs'], r['intensities'], r['precursor_mz'], cfg['max_peaks'])
            if n < cfg['min_peaks']:
                continue
            m, a = feat.metadata(r['precursor_mz'], r['adduct'], r['ionization_mode'],
                                 r.get('collision_energy'))
            prepared.append((p, n, m, a))
        if not prepared:
            return None
        with torch.inference_mode():
            zs, ps = [], []
            for start in range(0, len(prepared), 64):
                b = prepared[start:start + 64]
                t = [torch.as_tensor(np.array([v[j] for v in b])) for j in range(4)]
                zq_, pq_ = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
                zs.append(zq_)
                ps.append(pq_)
            zq = torch.cat(zs).mean(0)
            pq = torch.cat(ps).mean(0)
            fps = [feat.structure(item[1], cfg['fp_bits'])[-1] for item in pool]
            F = torch.as_tensor(np.stack(fps), dtype=torch.float32)
            s = (model.encode_molecules(F) @ zq) / cfg['temperature']
            s = s + cfg['fp_score_weight'] * (F @ pq) / cfg['fp_bits']
            ms = s.cpu().numpy().astype(np.float64)
        amax = np.asarray([float(v[0]) for v in pool], np.float64)
        if not (np.isfinite(ms).all() and np.isfinite(amax).all()):
            return None
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        fused = z(ms) + z(amax)
        order = np.argsort(-fused, kind='stable')
        return [pool[int(i)] for i in order]
    except Exception as e:
        _PICK5_W['err'] = repr(e)[:200]
        return None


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


def _analog_score_one(task):
    """task = (mid, neutral_mass, [(weight, smiles), ...], query_records) ->
    (mid, [(smiles, score), ...], n_rows).

    The returned order is the shipped amax order, except that the top-25 rows are reordered by
    z(model)+z(amax) when the bundle is available (pick5); the tail keeps the amax order so the
    merge still finds 5 new keys when the pool has fewer than 5 not already in the base list.
    """
    import time
    from rdkit import DataStructs
    mid, neutral, anchors, records = task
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
    fused_ok = False
    if _PICK5_ON and len(top) > 2:
        ordered = _pick5_score_pool(top[:_PICK5_POOL], records)
        if ordered is not None:
            top = ordered + top[_PICK5_POOL:]
            fused_ok = True
            _AN_STATE['pick5_tasks'] = int(_AN_STATE.get('pick5_tasks', 0)) + 1
    return mid, [(s, round(float(v), 6)) for v, s in top], len(rows), fused_ok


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
    audit = dict(version='analog-1.3.0-pick5', status='started', kmax=int(kmax), ppm=float(ppm),
                 positions=[2, 4, 6, 8, 10], pick5=dict(enabled=bool(_PICK5_ON), pool=int(_PICK5_POOL),
                                                          ckpt=_PICK5_CKPT))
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
            rawq = {}
            if _PICK5_ON:
                for r in test.itertuples(index=False):
                    mid0 = str(r.molecule_id)
                    if mid0 not in ids:
                        continue
                    rawq.setdefault(mid0, []).append(dict(
                        mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
                        precursor_mz=r.precursor_mz, adduct=r.adduct,
                        ionization_mode=r.ionization_mode,
                        collision_energy=getattr(r, 'collision_energy_ev', None)))
            _AN_STATE['pick5_tasks'] = 0
            for mid, (anc, adduct, qprec) in anchors.items():
                sign = -1.00728 if str(adduct).endswith('+') else 1.00728
                tasks.append((mid, float(qprec) + sign, anc, rawq.get(mid, [])))
            if not tasks:
                audit['status'] = 'no anchors -> tier untouched'
                raise SystemExit

            _analog_init(str(mass_p), str(off_p), str(buf_p))
            _AN_STATE['deadline'] = deadline
            _AN_STATE['ppm'] = float(ppm)
            got = {}
            pick5_hits = 0
            import multiprocessing as mp
            if int(workers) > 1 and 'fork' in mp.get_all_start_methods():
                import multiprocessing as mp
                ctx = mp.get_context('fork') if hasattr(mp, 'get_context') and 'fork' in mp.get_all_start_methods() else mp
                chunks = [tasks[i::int(workers)] for i in range(int(workers))]
                with ctx.Pool(int(workers)) as pool:
                    for part in pool.map(_analog_score_chunk, chunks):
                        for mid, cands, n_rows, hit in part:
                            got[mid] = (cands, n_rows)
                            pick5_hits += int(bool(hit))
            else:
                for task in tasks:
                    mid, cands, n_rows, hit = _analog_score_one(task)
                    got[mid] = (cands, n_rows)
                    pick5_hits += int(bool(hit))
            audit['pick5_tasks'] = int(pick5_hits)
            audit['pick5_model'] = bool(_PICK5_W.get('ok', False))

            changed, new_total, firsts, rows_total = 0, 0, [], 0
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
                merged = _analog_merge(base, new)
                if merged != base:
                    changed += 1
                    new_total += len(new)
                    firsts.append(merged.index(new[0]) + 1 if new[0] in merged else 0)
                out[mid] = merged

            frac = changed / max(len(ids), 1)
            audit.update(windows_scored=rows_total, changed=changed, new_candidates=new_total,
                         changed_frac=round(frac, 3),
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
    print('[analog]', audit, flush=True)
    return audit


if _ANALOG_NOTEBOOK and globals().get('PIPELINE_DONE', False):
    _analog_audit = _analog_overlay(work=str(globals().get('ROOT', '/kaggle/working')),
                                    inp=str(globals().get('INPUT', '/kaggle/input')),
                                    enabled=True, workers=4)
