import re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'C:\Users\adity\Downloads\Enveda\HANDOFF.md', encoding='utf-8', errors='replace').read()
seen = set()
for m in re.finditer(r'(?i)(dedup|tautomer|k14[\s_-]|inchikey[\s_-]14)[^\n]{0,240}', t):
    s = m.group(0).strip()
    if s[:80] in seen:
        continue
    seen.add(s[:80])
    print(s[:280])
    print('---')
