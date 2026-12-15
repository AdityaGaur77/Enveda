"""Build the cold-hardened analog notebook from the shipped analog test.

Patch (cell 'ANALOG'): a cheap initial gate on the retrieval statistics the cell already computes --
top-1 neighbour modified cosine and the number of distinct structures above tau -- plus cold-run audit
fields.  The gate is opt-in: min_cos=0.0 (default) is the shipped behaviour; the cold study found no
threshold that keeps the gain and removes the high-cosine harms, so the notebook ships ungated.

Validation: JSON valid, every code cell compiles, patched cell defines the gate and passes unit tests,
size < 1,048,576 bytes.
"""
import json
import py_compile
import tempfile
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
SRC = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
OUT = ROOT / "analysis/deepseek/casmi26-p514-analog-cold.ipynb"
LIMIT = 1_048_576

nb = json.loads(SRC.read_text(encoding="utf-8"))
idx = next(i for i, c in enumerate(nb["cells"])
           if c["cell_type"] == "code" and "# ===== ANALOG: library-analogue voting" in "".join(c["source"]))
src = "".join(nb["cells"][idx]["source"])

OLD_SIG = ("def _analog_overlay(work='/kaggle/working', inp='/kaggle/input', enabled=True, kmax=5, ppm=10.0,\n"
           "                    workers=4, nominal_s=5400.0, min_new_frac=0.05):")
NEW_SIG = ("def _analog_overlay(work='/kaggle/working', inp='/kaggle/input', enabled=True, kmax=5, ppm=10.0,\n"
           "                    workers=4, nominal_s=5400.0, min_new_frac=0.05, min_cos=0.0, min_anchors=1):")

OLD_ANCHORS = """            anchors = {}
            for q, items in per.items():
                items.sort(key=lambda x: (-x[0], x[1]))
                anchors[q] = ([(max(0.0, c) ** 4, structures[ik]) for c, ik, _, _ in items[:int(kmax)]],
                              items[0][2], items[0][3])
            audit['with_anchors'] = len(anchors)
            audit['identity_anchors'] = int(sum(1 for q in anchors if anchors[q][0][0][0] >= 0.999))"""

NEW_ANCHORS = """            anchors, gated_out = {}, 0
            for q, items in per.items():
                items.sort(key=lambda x: (-x[0], x[1]))
                if not _analog_pass(items, min_cos, min_anchors):
                    gated_out += 1
                    continue
                anchors[q] = ([(max(0.0, c) ** 4, structures[ik]) for c, ik, _, _ in items[:int(kmax)]],
                              items[0][2], items[0][3])
            audit['with_anchors'] = len(anchors)
            audit['gated_out'] = gated_out
            audit['gate'] = dict(min_cos=float(min_cos), min_anchors=int(min_anchors))
            if per:
                audit['anchor_cos_top1_median'] = round(float(np.median([v[0][0] for v in per.values()])), 3)
            audit['identity_anchors'] = int(sum(1 for q in anchors if anchors[q][0][0][0] >= 0.999))"""

HELPER = '''
def _analog_pass(items, min_cos=0.0, min_anchors=1):
    """Cheap cold-library gate on already-sorted (cosine, ik, adduct, qprec) items.

    items[0] is the best neighbour; all edges already clear the retrieval tau (0.6).  Returns True when
    the query has at least min_anchors distinct structures and a top-1 cosine >= min_cos.  No tier row is
    scored for a rejected query and its list is left byte-identical.  Bench (analysis/deepseek/an_cold.md):
    no threshold separates the rare high-cosine harms from the gains (min_cos=0.65 trims one of two cold
    harms but loses 11-27% of the cold gain), so the shipped default is off (min_cos=0.0).
    """
    if not items or len(items) < int(min_anchors):
        return False
    return float(items[0][0]) >= float(min_cos)

'''

OLD_HEADER = """# Bench (100 held-out timsTOF class-3 truths, leak-free, truth's own key excluded):
#   deployed choices (consensus library, [M+H]+/[M-H]- only, cos**4 weights) -> see analog.md
# Every failure path leaves submission.csv byte-identical."""

NEW_HEADER = """# Bench (100 held-out timsTOF class-3 truths, leak-free, truth's own key excluded):
#   deployed choices (consensus library, [M+H]+/[M-H]- only, cos**4 weights) -> see analog.md
#   cold library (no enveda-180 rows): +0.034 mrr5-convention gain, +0.083 net, 95% [+0.050,+0.120]
#   (analysis/deepseek/an_cold.md).  Gate below is opt-in; it did not beat ungated on the cold bench.
# Every failure path leaves submission.csv byte-identical."""

OLD_VERSION = "audit = dict(version='analog-1.0.0', status='started', kmax=int(kmax), ppm=float(ppm),"

NEW_VERSION = "audit = dict(version='analog-1.1.0-cold', status='started', kmax=int(kmax), ppm=float(ppm),"

for old, new in ((OLD_SIG, NEW_SIG), (OLD_ANCHORS, NEW_ANCHORS), (OLD_HEADER, NEW_HEADER),
                 (OLD_VERSION, NEW_VERSION)):
    if src.count(old) != 1:
        raise SystemExit("anchor not unique: %r count=%d" % (old[:60], src.count(old)))
    src = src.replace(old, new)
src = src.replace("\n\ndef _analog_merge(", HELPER + "\ndef _analog_merge(", 1)
if "_analog_pass(items, min_cos, min_anchors)" not in src or "def _analog_pass(" not in src:
    raise SystemExit("gate patch failed")

nb["cells"][idx]["source"] = src.splitlines(keepends=True)
text = json.dumps(nb, ensure_ascii=False, indent=1)
OUT.write_text(text, encoding="utf-8")
print("wrote", OUT, "bytes", OUT.stat().st_size, "limit", LIMIT)

# ---- validation
nb2 = json.loads(OUT.read_text(encoding="utf-8"))
assert len(nb2["cells"]) == len(nb["cells"])
code = [c for c in nb2["cells"] if c["cell_type"] == "code"]
bad = []
for i, c in enumerate(code):
    s = "".join(c["source"])
    if any(line.lstrip().startswith(("%", "!")) for line in s.splitlines()):
        print("skip magic cell", i)
        continue
    try:
        compile(s, "<cell%d>" % i, "exec")
    except SyntaxError as e:
        bad.append((i, e))
print("code cells", len(code), "compile errors", bad)

# exec the patched analog cell: definitions only, the bottom call is guarded by PIPELINE_DONE
cell_src = "".join(nb2["cells"][idx]["source"])
ns = {"__name__": "analog_cold"}
exec(compile(cell_src, "<analog-cold>", "exec"), ns)
items = [(0.604, "A", "[M+H]+", 100.0), (0.61, "B", "[M+H]+", 100.0)]
tests = [((items, 0.65, 1), False), ((items, 0.60, 1), True), ((items, 0.0, 3), False),
         ((items, 0.0, 2), True), (([], 0.0, 0), False), (([(0.9, "A", "", 1.0)], 0.65, 1), True)]
for args, want in tests:
    got = ns["_analog_pass"](*args)
    assert got is want, (args, got, want)
print("gate unit tests ok; merge smoke", ns["_analog_merge"](["a", "b", "c", "d"], ["x", "y"])[:6])
print("size ok", OUT.stat().st_size < LIMIT)
