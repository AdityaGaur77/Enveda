"""Prove the f47 key copy against the saved official metric notebook and its trap pair."""
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
NOTEBOOK = ROOT / "ref_notebooks/metric_now/casmi-mean-reciprocal-rank.ipynb"
F47 = ROOT / "analysis/formulainj/_frozen/cells/f47.py"
CHEM = ROOT / "ext/ahmedberatozer__casmi26-v3-models/code/casmi/chem.py"
RDLogger.DisableLog("rdApp.*")


def function_node(source, name):
    tree = ast.parse(source)
    hits = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def main():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in nb["cells"] if c.get("cell_type") == "code"]
    metric_cells = [s for s in cells if "def canonicalize_smiles_to_ik14" in s]
    assert len(metric_cells) == 1
    metric_source = metric_cells[0]
    f47_source = F47.read_text(encoding="utf-8")
    official_node = function_node(metric_source, "canonicalize_smiles_to_ik14")
    copy_node = function_node(f47_source, "canonicalize_smiles_to_ik14")
    official_dump = ast.dump(official_node, include_attributes=False)
    copy_dump = ast.dump(copy_node, include_attributes=False)

    scope = dict(Chem=Chem, rdMolStandardize=rdMolStandardize, lru_cache=lru_cache,
                 _tautomer_canonicalizer=rdMolStandardize.TautomerEnumerator())
    exec(compile(ast.Module(body=[official_node], type_ignores=[]), str(NOTEBOOK), "exec"), scope)
    official = scope["canonicalize_smiles_to_ik14"]
    sys.path.insert(0, str(F47.parent))
    from f47 import canonicalize_smiles_to_ik14 as copy
    sys.path.insert(0, str(CHEM.parent.parent))
    from casmi import chem

    # The metric notebook ships this actual stereo x tautomer regression pair in its doctest.
    trap = ["C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"]
    assert all(smi in metric_source for smi in trap), "regression pair not found verbatim in metric source"
    rows = []
    for smi in trap:
        rows.append(dict(smiles=smi, official=official(smi), f47=copy(smi), score_key=chem.score_key(smi)))
    result = dict(
        rdkit=rdkit.__version__, notebook=str(NOTEBOOK.relative_to(ROOT)),
        notebook_sha256=hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        function_ast_identical=official_dump == copy_dump,
        official_function_ast_sha256=hashlib.sha256(official_dump.encode()).hexdigest(),
        f47_function_ast_sha256=hashlib.sha256(copy_dump.encode()).hexdigest(),
        regression=rows,
        official_merges_trap=len({r["official"] for r in rows}) == 1,
        f47_merges_trap=len({r["f47"] for r in rows}) == 1,
        old_score_key_merges_trap=len({r["score_key"] for r in rows}) == 1,
        notebook_expected_version=("2026.03.3" in metric_source),
        official_source=ast.get_source_segment(metric_source, official_node))
    dest = W / "an_key_official_check.json"
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "official_source"}, indent=2))
    print("saved", dest)


if __name__ == "__main__":
    main()
