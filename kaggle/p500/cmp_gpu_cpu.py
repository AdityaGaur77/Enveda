import hashlib, io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
OUT = r'C:\Users\adity\AppData\Local\Temp\opencode\kout'


def h(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] if os.path.isfile(p) else None


for n in ('vcat', 'vcat3'):
    g = os.path.join(OUT, n)
    c = os.path.join(OUT, n + '-cpu')
    for f in ('submission.csv', 'submission_pre_vcat.csv', 'submission_before_rr8.csv'):
        a, b = h(os.path.join(g, f)), h(os.path.join(c, f))
        print(f'{n:8} {f:26} gpu={a} cpu={b} same={a == b}')

# is the pre-vcat file the placeholder? check the first row
import csv
p = os.path.join(OUT, 'vcat', 'submission_pre_vcat.csv')
rows = list(csv.reader(open(p, encoding='utf8')))
print('\npre-vcat first data row:', rows[1][0], '|', rows[1][1][:110])
print('pre-vcat row count', len(rows) - 1, '| lens', sorted({len(r[1].split(';')) for r in rows[1:]}))
q = os.path.join(OUT, 'vcat', 'submission.csv')
rows2 = list(csv.reader(open(q, encoding='utf8')))
print('post-vcat first data row:', rows2[1][0], '|', rows2[1][1][:110])
print('post-vcat lens', sorted({len(r[1].split(';')) for r in rows2[1:]}))
print('changed rows', sum(1 for a, b in zip(rows[1:], rows2[1:]) if a[1] != b[1]), 'of', len(rows) - 1)
