import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\audits1130.md'
t = open(p, encoding='utf-8', newline='').read()
print("CRLF count:", t.count('\r\n'), "| LF count:", t.count('\n'))

old = "canonical key. UNIQ/E180X/NPX use"
new = "canonical key. E180X/NPX/APRIOR use"
assert t.count(old) == 1, t.count(old)
t = t.replace(old, new)

old2 = "so they are internally consistent; they feed retrieval/prior tables, not scoring."
new2 = ("so they are internally consistent; they feed retrieval/prior tables, not scoring.\n"
        "  UNIQ mixes raw keys and `casmi.chem.score_key` (finding 4).")
assert t.count(old2) == 1, t.count(old2)
t = t.replace(old2, new2)

old3 = "**What:** add `Chem.RemoveStereochemistry(mol)` inside `_apex_extlib_overlay`'s `_to_k14` (cell 27, L171-176)."
new3 = "**What:** add `Chem.RemoveStereochemistry(mol)` inside `_apex_extlib_overlay`'s `_to_k14` (cell 27, L172-176)."
assert t.count(old3) == 1, t.count(old3)
t = t.replace(old3, new3)

open(p, 'w', encoding='utf-8', newline='').write(t)
print("patched OK")
