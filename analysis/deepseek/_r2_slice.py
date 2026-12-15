import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\_r2_cells.txt'
lines = open(p, encoding='utf-8').read().split('\n')
# args: start end (1-based inclusive)
a, b = int(sys.argv[1]), int(sys.argv[2])
for i in range(a - 1, min(b, len(lines))):
    print(lines[i])
