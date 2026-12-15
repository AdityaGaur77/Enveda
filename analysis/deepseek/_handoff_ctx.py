import re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'C:\Users\adity\Downloads\Enveda\HANDOFF.md', encoding='utf-8', errors='replace').read()
lines = t.split('\n')
keys = re.compile(r'(?i)(dedup|tautomer|k14[\s_-]|inchikey[\s_-]14|metric identity|metric_key|stereo duplicate)')
for i, ln in enumerate(lines):
    if keys.search(ln):
        a, b = max(0, i - 3), min(len(lines), i + 4)
        print(f"---- L{a+1}-{b} ----")
        for j in range(a, b):
            print(f"{j+1:5d}: {lines[j][:220]}")
        print()
