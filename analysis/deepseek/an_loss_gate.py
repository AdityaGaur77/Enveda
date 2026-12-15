# ===== AN-LOSS: neutral-loss substructure demotion over the current top-25 lists =====
# NOT SHIPPED — verdict NO-GO, see analysis/deepseek/an_loss.md (the calibrated gate moves
# MRR@25 by +0.003 [-0.004, +0.015] over the shipped analog arm on the an_loss bench).
# Kept as the validated implementation of the measured gate: detects the neutral losses of
# the an_loss sheet in the query MS/MS (per-loss intensity floor fitted offline on timsTOF
# train, analysis/deepseek/an_loss_trainfit.json), maps each to a SMARTS, and demotes top-25
# candidates whose structure lacks a substructure the spectrum clearly shows. Runs AFTER the
# analog overlay; never touches output rank 1. Every failure path leaves submission.csv
# byte-identical.

_ANLOSS_NOTEBOOK = True
_AN_LOSS_FLOORS = {  # loss name -> (monoisotopic mass, rel-intensity floor, [SMARTS])
    # the three losses that passed the train fit (precision >= 0.90, >= 30 fires);
    # the sheet's seven other losses are rejected by the fit and must not be re-added
    # without refitting (analysis/deepseek/an_loss_trainfit.json).
    'co2_44':  (43.989829, 0.005, ['[CX3](=O)[OX2H1]']),
    'me15':    (15.023475, 0.05,  ['[CH3]~[#7,#8,#16]', '[c][CH3]']),
    'nh3_17':  (17.026549, 0.2,   ['[NX3;H2]']),
}
_AN_LOSS_PPM = 10.0


def _anloss_neutral_masses(g):
    """Per-spectrum (eff_ion_mz, rel_int) pairs; None where the adduct is unusable."""
    import numpy as np
    protons = []
    rows = []
    for _, r in g.iterrows():
        a = str(r['adduct'])
        mz = float(r['precursor_mz'])
        if a == '[M+H]+':
            protons.append(mz - 1.00728)
        elif a == '[M-H]-':
            protons.append(mz + 1.00728)
        rows.append((a, mz, r['ms2_mzs'], r['ms2_normalized_intensities']))
    if not protons:
        return None
    import statistics
    neutral = statistics.median(protons)
    out = []
    for a, mz, mzs, ints in rows:
        if a in ('[M+H]+', '[M-H]-', '[M+Na]+', '[M+Cl]-'):
            shift = 0.0
        elif a in ('[2M+H]+', '[2M-H]-', '[2M+Na]+'):
            shift = -neutral
        elif a == '[M+NH4]+':
            shift = 17.026549
        elif a == '[M+CH2O2-H]-':
            shift = 46.005481
        else:
            continue
        out.append((mz - shift, mzs, ints))
    return out


def _anloss_detect(rows):
    """max relative intensity per loss across the molecule's spectra."""
    import numpy as np
    mrl = {name: 0.0 for name in _AN_LOSS_FLOORS}
    for eff, mzs, ints in rows:
        mz = np.asarray(mzs, np.float64)
        it = np.asarray(ints, np.float64)
        mx = float(it.max()) if len(it) else 0.0
        if mx <= 0 or not len(mz):
            continue
        rel = it / mx
        losses = eff - mz
        for name, (mass, floor, _smarts) in _AN_LOSS_FLOORS.items():
            m = np.abs(losses - mass) <= mass * _AN_LOSS_PPM * 1e-6
            if m.any():
                v = float(rel[m].max())
                if v > mrl[name]:
                    mrl[name] = v
    return mrl


def _anloss_demote_list(lst, mrl, chem):
    """Stable demotion inside one 25-list; rank 1 untouched."""
    from rdkit import Chem
    fired = [name for name, (mass, floor, _s) in _AN_LOSS_FLOORS.items() if mrl[name] > floor]
    if not fired or len(lst) < 3:
        return lst, []
    cache = {}

    def has(name, smi):
        if smi not in cache:
            m = Chem.MolFromSmiles(smi)
            cache[smi] = m if m is not None else False
        m = cache[smi]
        if m is False:
            return True  # unparseable: never demote on a parse failure
        return any(m.HasSubstructMatch(chem[p]) for p in _AN_LOSS_FLOORS[name][2])

    keep, drop = [], []
    for i, smi in enumerate(lst):
        if i == 0:
            keep.append(smi)
            continue
        if any(not has(name, smi) for name in fired):
            drop.append(smi)
        else:
            keep.append(smi)
    return keep + drop, fired


def _anloss_overlay(work='/kaggle/working', inp='/kaggle/input', enabled=True):
    import json
    import os
    import time
    import uuid
    from pathlib import Path

    import pandas as pd

    t0 = time.monotonic()
    audit = dict(version='anloss-1.0.0', status='started')
    target = Path(work) / 'submission.csv'
    try:
        if not enabled:
            audit['status'] = 'disabled'
        elif not target.is_file():
            audit['status'] = 'no submission.csv'
        elif not _AN_LOSS_FLOORS:
            audit['status'] = 'no losses passed the train fit'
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

            test_p = find('test.parquet')
            if test_p is None:
                audit['status'] = 'no test.parquet'
                raise SystemExit
            test = pd.read_parquet(test_p, columns=[
                'molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
            ids = set(lists) & set(test.molecule_id.astype(str))
            if not ids:
                audit['status'] = 'no overlapping molecule ids'
                raise SystemExit

            from rdkit import Chem, RDLogger
            RDLogger.DisableLog('rdApp.*')
            chem = {}
            for _name, (_mass, _floor, smarts) in _AN_LOSS_FLOORS.items():
                for p in smarts:
                    if p not in chem:
                        chem[p] = Chem.MolFromSmarts(p)
                if any(chem[p] is None for p in smarts):
                    raise ValueError('bad SMARTS for %s' % _name)

            test = test[test.molecule_id.astype(str).isin(ids)]
            out, changed, fired_mols, demoted = {}, 0, 0, 0
            for mid, g in test.groupby('molecule_id'):
                base = lists.get(str(mid))
                if base is None:
                    continue
                rows = _anloss_neutral_masses(g)
                if not rows:
                    out[str(mid)] = base
                    continue
                mrl = _anloss_detect(rows)
                new, fired = _anloss_demote_list(base, mrl, chem)
                if fired:
                    fired_mols += 1
                if new != base:
                    changed += 1
                    demoted += len(base) - len([x for x in base if x in new])
                out[str(mid)] = new

            audit.update(molecules=len(ids), fired_mols=fired_mols, changed=changed,
                         demoted_total=demoted)
            if changed == 0:
                audit['status'] = 'applied, no list changed'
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
            backup = Path(work) / 'submission_pre_anloss.csv'
            if not backup.exists():
                backup.write_bytes(before)
            tmp = target.with_name('submission.anloss.%s.tmp.csv' % uuid.uuid4().hex)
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
        with (Path(work) / 'anloss_audit.json').open('w', encoding='utf-8', newline='\n') as handle:
            json.dump(audit, handle, ensure_ascii=False, indent=2, default=str)
            handle.write('\n')
    except Exception:
        pass
    print('[anloss]', audit, flush=True)
    return audit


if _ANLOSS_NOTEBOOK and globals().get('PIPELINE_DONE', False):
    _anloss_audit = _anloss_overlay(work=str(globals().get('ROOT', '/kaggle/working')),
                                    inp=str(globals().get('INPUT', '/kaggle/input')),
                                    enabled=True)
