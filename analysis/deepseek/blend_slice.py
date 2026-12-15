import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
path = sys.argv[1]
a = int(sys.argv[2]); b = int(sys.argv[3])
L = open(path, encoding='utf-8', errors='replace').read().splitlines()
for i in range(max(0, a - 1), min(len(L), b)):
    print(f'{i+1}: {L[i]}')
