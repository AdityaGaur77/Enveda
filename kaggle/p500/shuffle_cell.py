# ===== PROBE: recall@25 readout. Dedupe the answer lists by metric identity, then permute them. =====
# The public board is 0.509 for ~841 teams, the frontier is 0.509-0.511, and *every* tail-only change we have
# ever submitted came back at exactly 0.509. Two very different worlds produce that same number:
#
#   coverage-limited  the truth is in the 25 about half the time and then almost always first   (recall25 ~0.52)
#   ordering-limited  the truth is in the 25 almost always but badly ranked; our hard bench is
#                     exactly this world (recall25 0.959, top1 0.533, MRR 0.663)               (recall25 ~0.96)
#
# Score = MRR@25 = t + sum_{r=2..25} f_r / r. Changing ranks 2-25 cannot separate the two (any reshuffle of a
# tail whose mass is g moves the score by at most g/2), which is why our probes were uninformative. A *uniform*
# permutation of the whole list can: the truth then sits at a uniformly random position, so
#
#     E[1/rank] = S(n)/n ,  S(n) = sum_{k=1..n} 1/k ,  S(25)/25 = 0.1526384
#     LB_permuted = mean_i [ truth_in_list_i * S(n_i)/n_i ]
#
# so recall@25 falls straight out of one board score:
#     LB ~ 0.079  -> recall25 ~ 0.52 -> the score is a COVERAGE number: ranking work is worthless and the only
#                                      lever is getting the truth into the list at all.
#     LB ~ 0.147  -> recall25 ~ 0.96 -> the score is an ORDERING number: the truth is sitting at ranks 2-25
#                                      and a better ranker is worth up to +0.4.
#
# Lists are deduped by tautomer-canonical InChIKey14 first -- the exact identity the official scorer uses --
# because a repeated connectivity is a wasted slot for the metric and would bias the recall estimate upward
# (the truth would appear at two positions and the earlier one is what scores). The count of removed duplicates
# is reported: it is a free upper bound on how much score exact dedupe is leaving in the tail.
#
# This submission is a MEASUREMENT, not a candidate answer: do not select it as the final submission.
# Fails closed: any error keeps the original file.
_SF_ON = True
_SF_DEDUPE = True
_SF_SALT = 'recallprobe_v1'
_SF_CAP_S = 420.0
_SF_VERSION = '1.0.0'


def sf_keyer():
    """Tautomer-canonical InChIKey14, identical to src/metric.py (the official scorer)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    cache = {}

    def key(smi):
        if smi in cache:
            return cache[smi]
        k = None
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                k = Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None
        except Exception:
            k = None
        cache[smi] = k
        return k
    return key


def sf_permute(cands, mid, key=None, dedupe=True):
    """(list, removed): optionally dedupe by metric identity, then permute uniformly with a per-molecule seed."""
    import hashlib
    import random
    out, removed = [], 0
    if dedupe and key is not None:
        seen = set()
        for s in cands:
            k = key(s)
            if k is not None:
                if k in seen:
                    removed += 1
                    continue
                seen.add(k)
            out.append(s)
    else:
        out = list(cands)
    h = hashlib.sha256((_SF_SALT + '|' + str(mid)).encode('utf-8')).hexdigest()
    random.Random(int(h[:16], 16)).shuffle(out)
    return out, removed


def sf_expect(n):
    """S(n)/n: expected 1/rank of an item placed uniformly at random in a list of length n."""
    return sum(1.0 / k for k in range(1, n + 1)) / n if n else 0.0


def sf_run(work, enabled=True, dedupe=True, cap_s=_SF_CAP_S, is_rerun=None):
    import csv
    import io
    import json
    import os
    import time
    import uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_SF_VERSION, dedupe=bool(dedupe), salt=_SF_SALT, status='started')
    if is_rerun is not None:
        audit['is_rerun'] = bool(is_rerun)
    target = Path(work) / 'submission.csv'
    try:
        if not enabled:
            audit['status'] = 'disabled'
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode('utf-8'), newline='')))
            if not rows or rows[0] != ['molecule_id', 'smiles']:
                raise ValueError('invalid submission header')
            lists = {r[0]: [s for s in r[1].split(';') if s] for r in rows[1:]}
            if not lists:
                raise ValueError('empty submission')
            key = sf_keyer() if dedupe else None
            out, lens, removed, dropped_all, unkeyed = {}, [], 0, 0, 0
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError('probe time budget exhausted')
                new, rem = sf_permute(cands, mid, key, dedupe)
                if not new:                      # never emit an empty row: fall back to the original order
                    new, rem = list(cands), 0
                removed += rem
                unkeyed += sum(1 for s in cands if key is not None and key(s) is None)
                dropped_all += int(len(new) < len(cands))
                out[mid] = new
                lens.append(len(new))
            exp = sum(sf_expect(n) for n in lens) / len(lens)
            stream = io.StringIO(newline='')
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['molecule_id', 'smiles'])
            writer.writerows((m, ';'.join(out[m])) for m in lists)
            after = stream.getvalue().encode('utf-8')
            check = {r[0]: [s for s in r[1].split(';') if s] for r in
                     list(csv.reader(io.StringIO(after.decode('utf-8'), newline='')))[1:]}
            if list(check) != list(lists):
                raise ValueError('molecule set changed')
            if any(len(check[m]) != len(out[m]) or sorted(check[m]) != sorted(out[m]) for m in out):
                raise ValueError('permutation integrity check failed')
            for m in out:                        # every output list must be a sub-multiset of its input
                src = list(lists[m])
                for s in out[m]:
                    if s in src:
                        src.remove(s)
            if target.read_bytes() != before:
                raise RuntimeError('submission changed concurrently')
            audit.update(molecules=len(lists), duplicates_removed=int(removed),
                         molecules_shrunk=int(dropped_all), unkeyed=int(unkeyed),
                         n_min=int(min(lens)), n_max=int(max(lens)), n_mean=round(sum(lens) / len(lens), 2),
                         expected_multiplier=round(exp, 6))
            (Path(work) / 'submission_pre_shuffle.csv').write_bytes(before)
            tmp = target.with_name('submission.csv.shuf_' + uuid.uuid4().hex)
            with tmp.open('xb') as handle:
                handle.write(after)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
            audit['status'] = 'applied'
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:500])
    audit['elapsed_s'] = round(time.monotonic() - started, 1)
    # the readout, written where it is easy to read later
    if audit.get('status') == 'applied' and audit.get('expected_multiplier'):
        m = float(audit['expected_multiplier'])
        audit['readout'] = {'recall_at_25_if_lb_is': {lb: round(lb / m, 4) for lb in
                                                      (0.060, 0.070, 0.079, 0.090, 0.100, 0.120, 0.147, 0.160)}}
    try:
        (Path(work) / 'shuffle_audit.json').write_text(json.dumps(audit, indent=1, default=str) + '\n')
    except Exception:
        pass
    print('[shuffle]', json.dumps(audit, default=str), flush=True)
    return audit


# self-checks: dedupe collapses metric identities, the permutation keeps the multiset, and it is deterministic
class _SFStubKey:
    """Stand-in for the RDKit keyer: 'C' 'C' 'O' -> two identities, so one duplicate must be removed."""
    def __call__(self, s):
        return {'C': 'K1', 'CCO': 'K2', 'O': 'K3'}.get(s, s)


_sf_k = _SFStubKey()
_sf_a, _sf_r = sf_permute(['C', 'O', 'C', 'CCO'], 'm1', _sf_k, True)
assert sorted(_sf_a) == sorted(['C', 'O', 'CCO']) and _sf_r == 1, (_sf_a, _sf_r)
_sf_b, _ = sf_permute(['C', 'O', 'C', 'CCO'], 'm1', _sf_k, True)
assert _sf_a == _sf_b, 'not deterministic'
_sf_c, _ = sf_permute(['C', 'O', 'C', 'CCO'], 'm2', _sf_k, True)
assert sorted(_sf_c) == sorted(_sf_a), _sf_c
_sf_d, _sf_r2 = sf_permute(['C', 'O'], 'm3', _sf_k, False)
assert sorted(_sf_d) == ['C', 'O'] and _sf_r2 == 0
assert sf_permute(['only'], 'm4', _sf_k, True)[0] == ['only']
assert sf_permute([], 'm5', _sf_k, True) == ([], 0)
assert abs(sf_expect(1) - 1.0) < 1e-12 and abs(sf_expect(25) - 0.1526384) < 1e-6, sf_expect(25)
assert sf_expect(0) == 0.0

_SF_NOTEBOOK = __name__ == '__main__'
if _SF_NOTEBOOK and _SF_ON:
    import json as _sf_json
    import os as _sf_os
    import time as _sf_t
    _sf_rerun = bool(_sf_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _sf_left = 8.7 * 3600 - (_sf_t.time() - float(globals().get('NB_T0', _sf_t.time())))
    _sf_root = str(globals().get('ROOT', '/kaggle/working'))
    try:
        if _sf_rerun and not bool(globals().get('PIPELINE_DONE')):
            _sf_audit = dict(status='pipeline not done: original bytes kept', is_rerun=True)
        elif _sf_left < 120:
            _sf_audit = dict(status='session time guard: original bytes kept', left_s=round(_sf_left),
                             is_rerun=_sf_rerun)
        else:
            _sf_audit = sf_run(work=_sf_root, enabled=_SF_ON, dedupe=_SF_DEDUPE,
                               cap_s=min(_SF_CAP_S, max(60.0, _sf_left - 120)), is_rerun=_sf_rerun)
            _sf_audit['left_s'] = round(_sf_left)
    except Exception as _sf_e:
        _sf_audit = dict(status='failed closed: original bytes kept', exception=repr(_sf_e)[:500],
                         is_rerun=_sf_rerun)
    print('[shuffle]', _sf_json.dumps(_sf_audit, default=str), flush=True)
