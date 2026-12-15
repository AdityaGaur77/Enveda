# ── ditygr: final metric-identity dedup (last cell). Drops later entries whose scorer key (stereo strip ->
# canonical tautomer -> InChIKey[:14]) repeats an earlier one; never reorders, rank 1 is never removed. ──
import os
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
_DD_TAUT = rdMolStandardize.TautomerEnumerator()


def _dd_key(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(_DD_TAUT.Canonicalize(m))[:14] or None
    except Exception:
        return None


def _dd_list(smis):
    seen, keep, n = set(), [], 0
    for t in smis:
        k = _dd_key(t)
        if k is not None and k in seen:
            n += 1
            continue
        if k is not None:
            seen.add(k)
        keep.append(t)
    return keep, n


assert _dd_list(['CCO', 'OCC', 'CC(=O)O', 'C[C@H](N)C(=O)O', 'CC(N)C(=O)O']) == (['CCO', 'CC(=O)O', 'C[C@H](N)C(=O)O'], 2)

try:
    _dd_path = Path('/kaggle/working/submission.csv')
    _dd = pd.read_csv(_dd_path, dtype=str, keep_default_na=False)
    _dd_new, _dd_n, _dd_mols = [], 0, 0
    for _s in _dd.smiles.astype(str):
        keep, n = _dd_list([t for t in _s.split(';') if t])
        _dd_new.append(';'.join(keep)); _dd_n += n; _dd_mols += n > 0
    _out = pd.DataFrame({'molecule_id': _dd.molecule_id, 'smiles': _dd_new})
    assert _out.molecule_id.tolist() == _dd.molecule_id.tolist()
    assert _out.smiles.str.split(';').map(len).between(1, 25).all()
    assert (_out.smiles.str.split(';').str[0] == _dd.smiles.str.split(';').str[0]).all()
    _tmp = _dd_path.with_name('submission.dd.tmp')
    _out.to_csv(_tmp, index=False)
    os.replace(_tmp, _dd_path)
    print(f'[dedup] duplicates removed: {_dd_n} in {_dd_mols} molecules', flush=True)
except Exception as _e:  # fail closed: submission.csv untouched
    print(f'[dedup] skipped: {type(_e).__name__}: {_e}', flush=True)
