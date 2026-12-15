import io, sys
sys.stdout.reconfigure(encoding='utf-8')
t = io.open(r'analysis/deepseek/work/ext2_stage7_cell27.py', encoding='utf-8').read()
lines = t.split('\n')
ranges = [(166, 182), (219, 236), (283, 297), (317, 331), (363, 379)]
for a, b in ranges:
    print('...')
    for n in range(a - 1, min(b, len(lines))):
        print(f'{n+1}: {lines[n]}')
