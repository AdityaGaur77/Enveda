import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'C:\Users\adity\Downloads\Enveda\ref_notebooks\dec_vt_core.py', encoding='utf-8', errors='replace').read()
lines = t.split('\n')
for a, b in ((185, 215), (260, 330)):
    print(f"===== L{a}-{b} =====")
    for j in range(a - 1, min(b, len(lines))):
        print(f"{j+1:4d}: {lines[j][:170]}")
    print()
