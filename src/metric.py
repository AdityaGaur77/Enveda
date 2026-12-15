"""Local copy of the official CASMI MRR@25 scorer (RDKit 2026.03.3 tautomer-canonical InChIKey14)."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_taut = rdMolStandardize.TautomerEnumerator()
_cache = {}


def ik14(smiles):
    """Tautomer-canonical InChIKey14, or None if RDKit cannot parse the SMILES."""
    if smiles in _cache:
        return _cache[smiles]
    key = None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            key = Chem.MolToInchiKey(_taut.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        key = None
    _cache[smiles] = key
    return key


def reciprocal_rank(guesses, answer_smiles, max_rank=25):
    """1/rank of the first guess that matches the answer, else 0."""
    target = ik14(answer_smiles)
    for rank, g in enumerate(guesses[:max_rank], 1):
        if ik14(g) == target:
            return 1.0 / rank
    return 0.0


def mrr(pred, truth, max_rank=25):
    """pred: {molecule_id: [smiles,...]}, truth: {molecule_id: answer_smiles}."""
    return float(np.mean([reciprocal_rank(pred.get(m, []), s, max_rank) for m, s in truth.items()]))
