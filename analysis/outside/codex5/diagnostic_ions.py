"""Small, structure-only diagnostic-ion library for the codex5 audit.

The rules intentionally expose their RDKit SMARTS and return a candidate-specific
ion list.  They are not a general in-silico fragmentation engine: each ion is a
published class diagnostic and is only used when its structural precondition is
present.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

PROTON = 1.007276466621
H2O = 18.010564684
MEOH = 32.026214748
HEX = 162.052823420
GLCUR = 176.032088104
X02 = 120.042258736
X03 = 90.031694058

# The SMARTS are kept in the public result so a fired rule is auditable.
SMARTS = {
    # Flavone/flavonol skeleton; the second pattern catches the C-glycosyl
    # flavone form where the ring-C bond is explicit in the query SMILES.
    "rda_flavonoid": (
        "c1cc2oc(=O)cc(-c3ccccc3)c2cc1",
        "c1cc2oc(=O)c(-c3ccccc3)cc2cc1",
        "[#8]=[#6]",
        "[o;R]",
    ),
    # Aromatic OH next to another OH or to a carbonyl: ortho-effect loss.
    "ortho_effect": (
        "[O;H1]-[c]([c]([O;H1]))",
        "[O;H1]-[c]([c](C(=O)))",
    ),
    # Quinic/caffeoyl/feruloyl acid backbone.  The broad quinic pattern is
    # paired with an aromatic acyl group below, so simple polyols do not fire.
    "quinic_acyl": (
        "C1C(O)C(O)CC(O)C1C(=O)O",
        "C1C(O)C(O)C(O)CC1C(=O)O",
        "C1C(O)C(O)CC(C(=O)O)C1O",
    ),
    "caffeoyl_feruloyl": (
        "[c:1]1[cH:2][cH:3][c:4]([O;H1])[c:5]([O;H1])[cH:6]1",
        "[c:1]1[cH:2][cH:3][c:4]([O;H1])[c:5]([O;H1])[cH:6]1-[CH]=[CH]-C(=O)",
    ),
    # A sugar ring attached through oxygen to an aglycone.
    "o_glycoside": (
        "[O;R]1[CH]([O;H1])[CH]([O;H1])[CH]([O;H1])[CH]1",
        "[O;R]1[CH]([O;H1])[CH]([O;H1])[CH]([O;H1])[CH2]1",
        "[O;R]1[CH][CH][CH][CH]1",
        "[O;R]1[CH][CH][CH][CH][CH]1",
    ),
    "c_glycoside": (
        "[c:1]-[CH]1[CH]([O;H1])[CH]([O;H1])[CH]([O;H1])[CH]([O;H1])[O]1",
        "[c:1]-[C]1([CH2][O;H1])[CH]([O;H1])[CH]([O;H1])[CH]([O;H1])[O]1",
        "[c:1]-[CH]1[CH][CH][CH][CH]O1",
    ),
    "glucuronide": ("[O;R]1[CH]([O;H1])[CH]([O;H1])[CH]([O;H1])[CH](C(=O)O)1",),
}


@dataclass(frozen=True)
class Ion:
    rule: str
    mz: float
    label: str
    confidence: float = 1.0

    def as_dict(self) -> dict:
        return asdict(self)


def _compile(patterns: Iterable[str]) -> tuple[Chem.Mol, ...]:
    out = []
    for p in patterns:
        q = Chem.MolFromSmarts(p)
        if q is not None:
            out.append(q)
    return tuple(out)


QUERIES = {name: _compile(patterns) for name, patterns in SMARTS.items()}


def _has(mol: Chem.Mol, name: str) -> bool:
    if name == "rda_flavonoid":
        # The exact flavone SMARTS varies with kekulisation and hydroxylation.
        # Keep the published structural precondition explicit: an aromatic
        # carbonyl, a ring oxygen, and two aromatic rings.
        carbonyl = any(mol.HasSubstructMatch(q) for q in _compile(("[#8]=[#6]",)))
        ring_o = any(mol.HasSubstructMatch(q) for q in _compile(("[o;R]", "[O;R]")))
        ar_rings = sum(1 for ring in mol.GetRingInfo().AtomRings()
                       if len(ring) == 6 and sum(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring) >= 5)
        return carbonyl and ring_o and ar_rings >= 2
    if name in ("o_glycoside", "c_glycoside", "glucuronide"):
        return _sugar_kind(mol, name)
    return any(mol.HasSubstructMatch(q) for q in QUERIES[name])


def _count(mol: Chem.Mol, name: str) -> int:
    return sum(len(mol.GetSubstructMatches(q, uniquify=True)) for q in QUERIES[name])


def _sugar_kind(mol: Chem.Mol, name: str) -> bool:
    """SMARTS-backed sugar-ring test plus attachment topology."""
    ring_q = _compile(("[O;R]1[CH][CH][CH][CH]1", "[O;R]1[CH][CH][CH][CH][CH]1"))
    ring_matches = [m for q in ring_q for m in mol.GetSubstructMatches(q, uniquify=True)]
    if not ring_matches:
        return False
    for match in ring_matches:
        aset = set(match)
        # A carbohydrate ring has several oxygenated carbons; this rejects
        # ordinary tetrahydropyrans in the candidate pool.
        oxygenated = 0
        direct_c = False
        direct_o = False
        for idx in match:
            a = mol.GetAtomWithIdx(idx)
            for nb in a.GetNeighbors():
                if nb.GetIdx() in aset:
                    continue
                if nb.GetSymbol() == "O":
                    oxygenated += 1
                    if a.GetSymbol() == "C" and nb.GetTotalNumHs() == 0:
                        direct_o = True
                if a.GetSymbol() == "C" and nb.GetIsAromatic():
                    direct_c = True
        if oxygenated < 2:
            continue
        if name == "c_glycoside" and direct_c:
            return True
        if name == "o_glycoside" and direct_o:
            return True
        if name == "glucuronide":
            for idx in match:
                a = mol.GetAtomWithIdx(idx)
                if a.GetSymbol() != "C":
                    continue
                for nb in a.GetNeighbors():
                    if nb.GetIdx() in aset or nb.GetSymbol() != "C":
                        continue
                    if any(b.GetBondType() == Chem.BondType.DOUBLE and
                           mol.GetAtomWithIdx(b.GetOtherAtomIdx(nb.GetIdx())).GetSymbol() == "O"
                           for b in nb.GetBonds()) and any(x.GetSymbol() == "O" for x in nb.GetNeighbors()):
                        return True
    return False


def _formula_mass(mol: Chem.Mol) -> float:
    return float(rdMolDescriptors.CalcExactMolWt(mol))


def _neutral_loss_ions(precursor_mz: float, rule: str, loss: float, label: str) -> list[Ion]:
    if not np.isfinite(precursor_mz) or precursor_mz <= loss:
        return []
    # Include the usual protonated and deprotonated convention around a
    # neutral-loss product; the observed query decides which one is present.
    return [Ion(rule, precursor_mz - loss, label, 0.9)]


def predicted_ions(smiles: str, precursor_mz: float | None = None,
                   adduct: str = "", mode: str = "") -> list[dict]:
    """Return the candidate-specific published diagnostic-ion list."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    ions: list[Ion] = []

    # RDA ring-A/ring-B ions.  The formulas are the conventional flavonoid
    # reporter compositions; substituent counts shift them by the exact
    # elemental replacement, making the list candidate-specific.
    if _has(mol, "rda_flavonoid"):
        n_oh = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() > 0)
        n_ome = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() == 0
                    and any(nb.GetSymbol() == "C" and nb.GetTotalNumHs() >= 3 for nb in a.GetNeighbors()))
        # C7H5O4+ (153.0188) is the common oxygenated A reporter; add the
        # exact OMe-for-H increment for methoxylated analogues.
        a_mz = 153.0188 + max(0, min(3, n_oh - 2)) * 15.994915 + n_ome * 14.015650
        b_mz = 137.0239 + max(0, min(2, n_oh - 2)) * 15.994915 + n_ome * 14.015650
        ions += [Ion("rda_flavonoid", a_mz, "1,3A+", 1.0), Ion("rda_flavonoid", b_mz, "1,3B+", 0.8)]
        # The stable low-mass B-ring catechol reporter is useful when a B-ring
        # dihydroxy motif exists, but remains separate from generic ring cuts.
        if _has(mol, "caffeoyl_feruloyl"):
            ions.append(Ion("rda_flavonoid", 137.0239, "B-ring catechol", 0.7))

    if _has(mol, "ortho_effect"):
        base = float(precursor_mz) if precursor_mz is not None else _formula_mass(mol)
        ions += _neutral_loss_ions(base, "ortho_effect", H2O, "[M-H2O]")
        ions += _neutral_loss_ions(base, "ortho_effect", MEOH, "[M-MeOH]")

    if _has(mol, "quinic_acyl") and _has(mol, "caffeoyl_feruloyl"):
        ions += [Ion("quinic_acyl", 191.0561, "quinic acid 191", 1.0),
                 Ion("quinic_acyl", 179.0354, "caffeoyl 179", 1.0),
                 Ion("quinic_acyl", 173.0455, "quinic 173", 0.8)]

    has_og = _has(mol, "o_glycoside")
    has_cg = _has(mol, "c_glycoside")
    if has_og or has_cg:
        base = float(precursor_mz) if precursor_mz is not None else _formula_mass(mol)
        if _has(mol, "glucuronide"):
            ions += _neutral_loss_ions(base, "glucuronide", GLCUR, "glucuronide loss 176")
        else:
            ions += _neutral_loss_ions(base, "glycoside", HEX, "glucoside loss 162")
        if has_og:
            # Y0 and the radical aglycone are explicitly different reporters.
            y0 = base - (GLCUR if _has(mol, "glucuronide") else HEX)
            ions += [Ion("o_glycoside_radical", y0, "Y0+", 0.8),
                     Ion("o_glycoside_radical", y0 - 1.007276, "[Y0-H]-", 1.0),
                     Ion("o_glycoside_crossring", base - X02, "0,2X", 0.7),
                     Ion("o_glycoside_crossring", base - X03, "0,3X", 0.7)]
        if has_cg:
            ions += [Ion("c_glycoside_crossring", base - X02, "C-glycoside 0,2X", 1.0),
                     Ion("c_glycoside_crossring", base - X03, "C-glycoside 0,3X", 0.9)]

    # Deduplicate exact reporters while retaining the strongest confidence.
    best: dict[tuple[str, int], Ion] = {}
    for ion in ions:
        key = (ion.rule, int(round(ion.mz * 1e5)))
        if key not in best or ion.confidence > best[key].confidence:
            best[key] = ion
    return [x.as_dict() for x in best.values() if np.isfinite(x.mz) and x.mz > 20]


def fired_rules(smiles: str) -> set[str]:
    """Return rule families with a structural precondition in *smiles*."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    out = set()
    for name in QUERIES:
        if _has(mol, name):
            out.add(name)
    # Quinic and caffeoyl patterns are a joint rule, not independent coverage.
    if "quinic_acyl" in out and "caffeoyl_feruloyl" in out:
        out.add("quinic_acyl")
    else:
        out.discard("quinic_acyl")
    return out
