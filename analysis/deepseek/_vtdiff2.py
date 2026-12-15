"""Functional diff of two embedded modules: comments, blank lines and docstrings-ish noise removed."""
import difflib, io, os, re, sys, tokenize

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")
a_tag, b_tag = sys.argv[1], sys.argv[2]
name = sys.argv[3] if len(sys.argv) > 3 else "vt_core.py"


def norm(path):
    src = open(path, encoding="utf-8").read()
    out, prev = [], None
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except Exception:
        toks = []
    for t in toks:
        if t.type in (tokenize.COMMENT, tokenize.NL):
            continue
        if t.type == tokenize.STRING and prev in (None, "INDENT", "NEWLINE", "DEDENT"):
            continue  # docstring / standalone string
        if t.type == tokenize.NEWLINE:
            continue
        out.append((t.string, t.start[0]))
        if t.type not in (tokenize.INDENT, tokenize.DEDENT):
            prev = tokenize.tok_name[t.type]
    lines = {}
    for s, ln in out:
        lines.setdefault(ln, []).append(s)
    return [" ".join(v) for k, v in sorted(lines.items())]


a = norm(os.path.join(W, "vt_" + a_tag, name))
b = norm(os.path.join(W, "vt_" + b_tag, name))
d = list(difflib.unified_diff(a, b, a_tag, b_tag, lineterm="", n=2))
print("code-diff lines:", len(d), " (tokens %d vs %d)" % (len(a), len(b)))
for ln in d[:300]:
    print(ln[:300])
