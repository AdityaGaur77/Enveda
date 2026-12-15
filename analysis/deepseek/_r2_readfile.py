import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lines = open(p, encoding='utf-8').read().split('\n')
for i in range(a - 1, min(b, len(lines))):
    print(f'{i+1:4d}: {lines[i][:200]}')
