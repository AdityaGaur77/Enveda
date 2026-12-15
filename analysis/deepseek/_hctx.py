import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
d = open(r'C:\Users\adity\Downloads\Enveda\HANDOFF.md', encoding='utf-8', errors='replace').read().splitlines()
a, b = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2330, 2400)
for i, l in enumerate(d[a-1:b], start=a):
    print(i, l)
