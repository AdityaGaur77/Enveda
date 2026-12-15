# rr8full: apply the notebook's own RR8 isomer model to the WHOLE final list instead of only the leader's formula
# group. Nothing new is trained and no structure is added or removed - it is the same booster, the same features, the
# same z(-log position) + alpha*z(score) rail, with the movable set widened from "candidates that share the leader's
# molecular formula" to "the whole list".
#
# Why: on the hard bench (2,842 molecules with the truth inside the candidate cap) the shipped group rail scores
# top1 0.549 / MRR@25 0.682; the same model with the full window scores top1 0.590 / MRR 0.708. Applied on top of the
# shipped output the chain fixes 175 wrong rank-1s and breaks 60 at alpha 1.0 (analysis/rerank_chain.py,
# analysis/rerank_rail.py). A learned model that replaces RR8 on the same features is WORSE (MRR -0.028 through the
# group rail), so this is a window change, not a model change.
#
# FAILS CLOSED: any exception keeps submission.csv byte-identical, writes rr8full_audit.json and never raises. A commit
# run without a pipeline answer does nothing. A partial pass (time budget) leaves the shipped answer for untouched
# molecules, because every molecule is rewritten only after its own reorder succeeded.
_RF_ON = True
_RF_VERSION = '1.0.0'
_RF_ALPHA = 1.0            # measured optimum for rank-1 net gain on the bench (fix 175 / break 60); 1.5 gains more
_RF_LIB_TAU = 0.9          # same library-match gate as the shipped overlay: a strong library hit is left alone
_RF_FREEZE = False         # freeze was measured as harmful here: every bench truth is a train structure, and the whole
                           # point is to let a novel candidate outrank a library structure. The lib_tau gate above is
                           # the protection that matters at deploy time.
_RF_CAP_S = 2700.0         # local budget; the cell tail also clamps to (session left - 180 s)


def rf_rerank(smiles, scores, alpha):
    """Whole-list reorder: z(-log pos) + alpha*z(score). Same set, same length, stable on ties."""
    import math
    import numpy as np
    n = len(smiles)
    if n < 2:
        return list(smiles)
    pos = np.arange(n, dtype=float)
    base = -np.log(pos + 1.0)
    sd = base.std()
    base = (base - base.mean()) / sd if sd > 1e-12 else np.zeros(n)
    s = np.array([scores[i] for i in range(n)], dtype=float)
    s = np.nan_to_num(s, nan=-1e9, posinf=1e9, neginf=-1e9)
    sd = s.std()
    s = (s - s.mean()) / sd if sd > 1e-12 else np.zeros(n)
    fused = base + float(alpha) * s
    order = np.argsort(-fused, kind='stable')
    return [smiles[i] for i in order]


def rf_run(work, inp, is_rerun, cap_s=_RF_CAP_S, alpha=_RF_ALPHA, lib_tau=_RF_LIB_TAU, freeze=_RF_FREEZE):
    import base64
    import json
    import os
    import sys
    import time
    import zlib
    from pathlib import Path

    started = time.monotonic()
    audit = dict(version=_RF_VERSION, status='started', alpha=float(alpha), lib_tau=float(lib_tau),
                 freeze=bool(freeze), is_rerun=bool(is_rerun))
    target = Path(work) / 'submission.csv'
    try:
        g = globals()
        if not all(k in g for k in ('_RR8_FEATURES', '_RR8_OVERLAY', '_RR8_MODEL_Z')):
            audit['status'] = 'no RR8 payload in this notebook: original bytes kept'
            return audit
        before = target.read_bytes()
        import csv
        import io
        rows = list(csv.reader(io.StringIO(before.decode('utf-8'), newline='')))
        if not rows or rows[0] != ['molecule_id', 'smiles']:
            raise ValueError('invalid submission header')
        names = [r[0] for r in rows[1:]]
        lists = [[t for t in r[1].split(';') if t] for r in rows[1:]]
        if not names:
            raise ValueError('empty submission')

        code = Path(work) / 'code'
        code.mkdir(parents=True, exist_ok=True)
        (code / 'rr_features.py').write_text(str(g['_RR8_FEATURES']), encoding='utf-8')
        (code / 'rr_overlay.py').write_text(str(g['_RR8_OVERLAY']), encoding='utf-8')
        for p in (str(code), str(work)):
            if p not in sys.path:
                sys.path.insert(0, p)
        # frag_rescore lives in the upstream code directory cell 26 added to sys.path; if this cell ever runs with a
        # different path state, look for the file in the same places cell 26 does before giving up
        for p in tuple(str(x) for x in (g.get('CODE'), Path(work) / 'code', Path(work)) if x):
            if p not in sys.path and (Path(p) / 'frag_rescore.py').is_file():
                sys.path.insert(0, p)
        for mod in ('rr_features', 'rr_overlay'):
            sys.modules.pop(mod, None)
        import lightgbm
        import frag_rescore
        import rr_features
        import rr_overlay
        booster = lightgbm.Booster(model_str=zlib.decompress(base64.b64decode(str(g['_RR8_MODEL_Z']))).decode())
        frag_rescore.warmup()
        audit['model_trees'] = int(booster.num_trees())

        tests = sorted(Path(inp).rglob('test.parquet'),
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
        if not tests:
            raise FileNotFoundError('test.parquet')
        spectra = rr_overlay.load_spectra(str(tests[0]))
        trains = sorted(Path(inp).rglob('train.parquet'), key=lambda p: len(str(p)))
        train_keys = set()
        if trains:
            import pandas as pd
            train_keys = set(pd.read_parquet(trains[0], columns=['inchikey14']).inchikey14.astype(str))
        audit['train_keys'] = len(train_keys)
        lib_max = {}
        ev = Path(work) / 'frozen_candidate_evidence.parquet'
        if ev.is_file():
            import pandas as pd
            frame = pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
            lib_max = {str(m): float(v) for m, v in frame.groupby('molecule_id').library_max.max().items()}
        audit['lib_rows'] = len(lib_max)

        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog('rdApp.*')
        facts, cache, fcache = {}, {}, {}
        out, stats = [], dict(reranked=0, changed=0, top1_changed=0, skipped_library=0, skipped_short=0,
                              no_spectra=0, failed=0, timed_out=0, candidates=0, frozen_skipped=0)

        def info(smi):
            if smi not in facts:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    facts[smi] = None
                else:
                    try:
                        key = Chem.MolToInchiKey(m)[:14]
                    except Exception:
                        key = None
                    facts[smi] = (CalcMolFormula(m), key)
            return facts[smi]

        for mid, smis in zip(names, lists):
            new = smis
            if len(smis) < 2:
                stats['skipped_short'] += 1
            elif float(lib_max.get(mid, 0.0)) >= lib_tau:
                stats['skipped_library'] += 1
            elif mid not in spectra:
                stats['no_spectra'] += 1
            elif time.monotonic() - started > float(cap_s):
                stats['timed_out'] += 1
            else:
                try:
                    keep = [i for i, s in enumerate(smis) if not (freeze and (info(s) or (None, None))[1] in train_keys)]
                    if len(keep) < 2:
                        stats['frozen_skipped'] += 1
                    else:
                        cand = [smis[i] for i in keep]
                        F = rr_overlay.model_features(rr_features, frag_rescore, spectra[mid], cand, cache, fcache)
                        sc = booster.predict(F)
                        stats['candidates'] += len(cand)
                        order = rf_rerank(cand, [float(v) for v in sc], alpha)
                        new = list(smis)
                        for slot, smi in zip(keep, order):
                            new[slot] = smi
                        stats['reranked'] += 1
                        if new != smis:
                            stats['changed'] += 1
                            stats['top1_changed'] += int(new[0] != smis[0])
                except Exception as exc:
                    stats['failed'] += 1
                    if stats['failed'] <= 3:
                        print('[rr8full]', mid, type(exc).__name__, exc, flush=True)
            out.append((mid, ';'.join(new) if new else ';'.join(smis)))
            if len(cache) > 30000:
                cache.clear()
                fcache.clear()
        audit.update(stats)

        stream = io.StringIO(newline='')
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['molecule_id', 'smiles'])
        writer.writerows(out)
        after = stream.getvalue().encode('utf-8')
        check = {}
        for row in list(csv.reader(io.StringIO(after.decode('utf-8'), newline='')))[1:]:
            check[row[0]] = [t for t in row[1].split(';') if t]
        ok = (list(check) == names and all(1 <= len(check[m]) <= 25 for m in names)
              and all(len(set(check[m])) == len(check[m]) for m in names)
              and all(set(check[m]) == set(lists[i]) for i, m in enumerate(names)))
        if not ok:
            raise ValueError('list-shape check failed')
        if target.read_bytes() != before:
            raise RuntimeError('submission changed concurrently')
        (Path(work) / 'submission_before_rr8full.csv').write_bytes(before)
        tmp = target.with_name('submission.csv.rf_tmp')
        tmp.write_bytes(after)
        os.replace(tmp, target)
        audit['status'] = 'applied' if stats['changed'] else 'applied: no list changed'
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:500])
    audit['elapsed_s'] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / 'rr8full_audit.json').write_text(json.dumps(audit, indent=1, default=str) + '\n')
    except Exception:
        pass
    print('[rr8full]', json.dumps(audit, default=str), flush=True)
    return audit


# self-checks: same set and length, alpha 0 is the identity, a dominant score rises to rank 1, ties stay put
_rf_L = ['a', 'b', 'c', 'd', 'e']
assert rf_rerank(_rf_L, [1.0, 0.0, 0.0, 0.0, 0.0], 0.0) == _rf_L
assert rf_rerank(_rf_L, [0.0, 0.0, 0.0, 0.0, 9.0], 3.0)[0] == 'e'
assert sorted(rf_rerank(_rf_L, [0.1, 9.0, 0.1, 0.1, 0.1], 1.0)) == _rf_L
assert rf_rerank(['x'], [1.0], 1.0) == ['x']
assert rf_rerank(_rf_L, [1.0, 1.0, 1.0, 1.0, 1.0], 1.0) == _rf_L          # constant score: no churn
_rf_ord = rf_rerank(_rf_L, [0.0, 0.0, 5.0, 0.0, 0.0], 1.0)
assert _rf_ord[:2] == ['c', 'a'], _rf_ord                                       # slot 3 rises, rest keep order

_RF_NOTEBOOK = __name__ == '__main__'
if _RF_NOTEBOOK and _RF_ON:
    import json as _rf_json
    import os as _rf_os
    import time as _rf_t
    _rf_rerun = bool(_rf_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _rf_pipe = bool(globals().get('PIPELINE_DONE'))
    _rf_root = str(globals().get('ROOT', '/kaggle/working'))
    _rf_left = 8.7 * 3600 - (_rf_t.time() - float(globals().get('NB_T0', _rf_t.time())))
    try:
        if not _rf_pipe:
            # a fast commit run holds a placeholder list (CO;CCO;...): never re-order that and never report success
            _rf_audit = dict(status='pipeline not done: original bytes kept', is_rerun=_rf_rerun, pipeline_done=False)
        elif _rf_left < 180:
            _rf_audit = dict(status='session time guard: original bytes kept', left_s=round(_rf_left),
                             is_rerun=_rf_rerun)
        else:
            _rf_audit = rf_run(work=_rf_root, inp=str(globals().get('INPUT', '/kaggle/input')), is_rerun=_rf_rerun,
                               cap_s=min(_RF_CAP_S, max(120.0, _rf_left - 180)))
            _rf_audit['left_s'] = round(_rf_left)
    except Exception as _rf_e:
        # never take the submission down with it: the incumbent answer is still valid
        _rf_audit = dict(status='failed closed: original bytes kept', exception=repr(_rf_e)[:500],
                         is_rerun=_rf_rerun)
    _rf_audit['is_rerun'] = bool(_rf_rerun)
    try:
        open(_rf_os.path.join(_rf_root, 'rr8full_audit.json'), 'w', encoding='utf-8').write(
            _rf_json.dumps(_rf_audit, indent=1, default=str) + '\n')
    except Exception:
        pass
    print('[rr8full]', _rf_json.dumps(_rf_audit, default=str), flush=True)
