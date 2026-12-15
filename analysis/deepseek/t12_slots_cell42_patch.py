# PROPOSED SNIPPET ONLY: prepend to kaggle/p531r2w cell 42, before its proof block.
# Do not execute standalone. Kept under analysis/deepseek per BRIEF_1211/1212.
import os as _t12_os
from functools import lru_cache as _t12_cache
import numpy as _t12_np
import pandas as _t12_pd
from rdkit import Chem as _t12_Chem, RDLogger as _t12_RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize as _t12_std

_t12_RDLogger.DisableLog('rdApp.*')
_t12_taut = _t12_std.TautomerEnumerator()

@_t12_cache(maxsize=100000)
def _t12_identity(s):
    """Frozen scorer: parse, strip stereo, canonicalize tautomer; IK14 + heavy atoms."""
    try:
        m = _t12_Chem.MolFromSmiles(str(s))
        if m is None:
            return None
        atoms = {}
        for a in m.GetAtoms():
            if a.GetSymbol() != 'H':
                atoms[a.GetSymbol()] = atoms.get(a.GetSymbol(), 0) + 1
        _t12_Chem.RemoveStereochemistry(m)
        k = _t12_Chem.MolToInchiKey(_t12_taut.Canonicalize(m))[:14]
        return (k, tuple(sorted(atoms.items()))) if k else None
    except (ValueError, RuntimeError, TypeError):
        return None

def _t12_read_lists(path):
    if not path.is_file():
        return {}
    d = _t12_pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [s for s in str(x).split(';') if s]
            for m, x in zip(d.molecule_id, d.smiles)}

_t12_path = ROOT / 'submission.csv'
_t12_sub = _t12_pd.read_csv(_t12_path, dtype=str, keep_default_na=False)
_t12_custom = _t12_read_lists(ROOT / 'variants/submission_CUSTOM.csv')
_t12_v2 = _t12_read_lists(ROOT / 'variants/submission_V2.csv')
_t12_outsiders = {}
_t12_op = ROOT / 'outsider_neural_features.parquet'
if _t12_op.is_file():
    _t12_of = _t12_pd.read_parquet(_t12_op)
    _t12_score = _t12_pd.to_numeric(_t12_of.neural_score, errors='coerce')
    _t12_of = _t12_of[_t12_of.neural_ok.astype(bool) & _t12_np.isfinite(_t12_score)].assign(_s=_t12_score)
    for _m, _g in _t12_of.groupby('molecule_id', sort=False):
        _t12_outsiders[str(_m)] = _g.sort_values('_s', ascending=False, kind='stable').smiles.astype(str).tolist()

_t12_new = []
for _m, _text in zip(_t12_sub.molecule_id, _t12_sub.smiles):
    _m = str(_m)
    _current = [s for s in str(_text).split(';') if s]
    _streams = [_current, _t12_custom.get(_m, []), _t12_v2.get(_m, []), _t12_outsiders.get(_m, [])]
    _out, _seen = [], set()
    for _stream in _streams:
        for _s in _stream:
            _ident = _t12_identity(_s)
            if _ident is None or _ident in _seen:
                continue
            _seen.add(_ident)
            _out.append(_s)
            if len(_out) == 25:
                break
        if len(_out) == 25:
            break
    assert _out, _m
    assert len(_seen) == len(_out) and all(_t12_identity(s) is not None for s in _out)
    _t12_new.append(';'.join(_out))

if _t12_new != _t12_sub.smiles.tolist():
    _t12_tmp = ROOT / 'submission.t12slots.tmp'
    _t12_sub.assign(smiles=_t12_new).to_csv(_t12_tmp, index=False)
    _t12_os.replace(_t12_tmp, _t12_path)
print('[t12-slots] final official-identity compaction/fill changed',
      sum(a != b for a, b in zip(_t12_sub.smiles, _t12_new)), 'lists')
