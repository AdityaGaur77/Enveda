import re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'C:\Users\adity\Downloads\Enveda\ref_notebooks\dec_vt_core.py', encoding='utf-8', errors='replace').read()
print("total chars:", len(t))
for pat in ('inchikey', 'InChIKey', 'dedup', 'seen', 'canonical', 'Tautomer', 'RemoveStereo', 'merge', 'fill'):
    print(f"\n===== pattern: {pat} =====")
    for m in re.finditer(re.escape(pat), t):
        ln = t[:m.start()].count('\n') + 1
        a = t.rfind('\n', 0, m.start()) + 1
        b = t.find('\n', m.start())
        print(f"  L{ln}: {t[a:b].strip()[:160]}")
