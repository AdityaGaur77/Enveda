import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\HANDOFF.md'
lines = open(p, encoding='utf-8').read().split('\n')
print('TOTAL LINES', len(lines))
if len(sys.argv) > 1:
    for spec in sys.argv[1:]:
        a, b = spec.split('-')
        a, b = int(a), int(b)
        print(f'===== L{a}-{b} =====')
        for i in range(a - 1, min(b, len(lines))):
            print(f'{i+1}: {lines[i]}')
else:
    # print last 60 lines
    print('===== TAIL =====')
    for i in range(max(0, len(lines) - 60), len(lines)):
        print(f'{i+1}: {lines[i]}')
