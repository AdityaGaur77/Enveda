# ===== ours: NEGMODE - negative-mode MetFrag-lite term for molecules with no positive spectrum (last cell) =====
# ICEBERG/GLACIER are positive-only, so ~7% of test molecules (only [M-H]- / [M+CH2O2-H]- / [M+Cl]- spectra) get no
# forward-model score. For those molecules only: score each top-25 candidate with frag_rescore.score_molecule (the
# notebook's MetFrag-lite, negative charge carriers) over the molecule's negative spectra, z-score it inside the list and
# re-rank ranks 2-25 by -ln(rank) + _NEG_W * z. Rank 1 stays (offline: freeing rank 1 hurts once RR8 is in the base).
# Offline (analysis/negmode, hardbench, 186 negative-only NP molecules): +0.050 MRR over nn+pop; deployment-shaped
# (top 25, -ln rank, ranks 2-25, w 0.5) on base nn+pop+0.5 RR8: +0.007 [-0.0004, 0.015]. Small, may be ~0 on the LB.
# Skips molecules with a library match (library_max >= 0.825). Fails closed in the rerun: any error keeps submission.csv.
import os, sys, json, time, glob, uuid, io, csv
import numpy as np, pandas as pd

_NEG_ON = True
_NEG_W = 0.5
_NEG_FREE1 = False        # True: rank 1 may move too
_NEG_CAP_S = 1200.0


def _neg_parse(raw):
    rd = csv.reader(io.StringIO(raw.decode('utf-8')))
    assert next(rd) == ['molecule_id', 'smiles']
    return {r[0]: r[1].split(';') for r in rd}


def _neg_rerank(L, f, w, free1):
    """L: list of SMILES (rank order), f: scores (None/NaN = unscored -> list mean). Returns the new order."""
    f = np.array([np.nan if x is None else x for x in f], float)
    if not np.isfinite(f).any():
        return list(L)
    f = np.where(np.isfinite(f), f, np.nanmean(f)); sd = f.std()
    z = (f - f.mean()) / sd if sd > 1e-12 else np.zeros_like(f)
    s = -np.log(np.arange(1, len(L) + 1)) + w * z
    if not free1:
        s[0] = np.inf
    return [L[i] for i in np.argsort(-s, kind='stable')]


def neg_run(work='/kaggle/working', inp='/kaggle/input', is_rerun=True, cap_s=_NEG_CAP_S, w=_NEG_W, free1=_NEG_FREE1):
    t0 = time.time(); deadline = t0 + cap_s
    audit = dict(status='started', molecules=0, neg_only=0, protected=0, scored=0, changed=0, rank1_changed=0,
                 w=w, free1=free1)
    sub_path = os.path.join(work, 'submission.csv')
    try:
        if work not in sys.path:
            sys.path.insert(0, work)                      # frag_rescore.py is written to ROOT by the _physical cell
        import frag_rescore as frag
        before = open(sub_path, 'rb').read(); lists = _neg_parse(before); audit['molecules'] = len(lists)
        tp = os.path.join(inp, 'test.parquet')
        if not os.path.isfile(tp):
            tp = sorted(glob.glob(f'{inp}/**/test.parquet', recursive=True), key=len)[0]
        T = pd.read_parquet(tp)
        T['molecule_id'] = T.molecule_id.astype(str)
        neg = T.ionization_mode.astype(str).str.lower() == 'negative'
        allneg = neg.groupby(T.molecule_id).all()
        negonly = set(allneg.index[allneg]) & set(lists)
        audit['neg_only'] = len(negonly)
        prot = set()
        ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
        if os.path.exists(ev):
            lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max()
            prot = set(lm.index[lm >= 0.825].astype(str))
        elif is_rerun:
            raise FileNotFoundError('library evidence missing')
        audit['protected'] = len(prot & negonly)
        out = {m: list(L) for m, L in lists.items()}
        cache = {}
        for mid, g in T[T.molecule_id.isin(negonly - prot)].groupby('molecule_id', sort=False):
            if time.time() > deadline:
                audit['timed_out'] = True; break                 # keep what is done; the rest stay unchanged
            sp = [dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float),
                       prec=float(r.precursor_mz), adduct=str(r.adduct), mode=-1) for r in g.itertuples()]
            L = lists[mid]
            f = frag.score_molecule(sp, L, cache=cache)
            new = _neg_rerank(L, f, w, free1)
            audit['scored'] += 1; audit['unparsed'] = audit.get('unparsed', 0) + sum(x is None for x in f)
            assert sorted(new) == sorted(L), 'not a permutation'
            if new != L:
                out[mid] = new; audit['changed'] += 1; audit['rank1_changed'] += int(new[0] != L[0])
        assert not audit['scored'] or audit['unparsed'] < 25 * audit['scored'] * 0.9, 'fragment scorer parsed nothing (rdkit?)'
        if audit['changed']:
            assert list(out) == list(lists) and all(sorted(out[m]) == sorted(lists[m]) for m in lists)
            st = io.StringIO(newline=''); wr = csv.writer(st, lineterminator='\n'); wr.writerow(['molecule_id', 'smiles'])
            wr.writerows((m, ';'.join(out[m])) for m in lists)
            after = st.getvalue().encode('utf-8'); assert list(_neg_parse(after)) == list(lists)
            assert open(sub_path, 'rb').read() == before, 'submission changed concurrently'
            open(os.path.join(work, 'submission_pre_negmode.csv'), 'wb').write(before)
            tmp = sub_path + '.negmode_' + uuid.uuid4().hex
            with open(tmp, 'wb') as h:
                h.write(after); h.flush(); os.fsync(h.fileno())
            os.replace(tmp, sub_path)
        audit['status'] = 'applied'
    except Exception as e:
        audit.update(status='failed closed: submission kept', exception=repr(e)[:500])
        if not is_rerun:
            raise
    audit['elapsed_s'] = round(time.time() - t0, 1)
    try:
        json.dump(audit, open(os.path.join(work, 'negmode_audit.json'), 'w'), indent=1)
    except Exception:
        pass
    print('[negmode]', audit, flush=True)
    return audit


# self-check of the re-rank rule: rank 1 frozen, a strong fragment score lifts rank 5 to rank 2
assert _neg_rerank(list('abcde'), [0, 0, 0, 0, 1], 2.0, False)[:2] == ['a', 'e']

_NEG_NOTEBOOK = __name__ == '__main__'   # notebook cell; exec() in a local test passes another __name__
if _NEG_NOTEBOOK and _NEG_ON:
    _neg_audit = neg_run(is_rerun=bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False)))
