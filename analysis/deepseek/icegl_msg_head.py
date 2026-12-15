import io

p = r'ext\massspecgym\MassSpecGym.tsv'
with io.open(p, 'r', encoding='utf-8', errors='replace') as fh:
    header = fh.readline()
    rows = [fh.readline() for _ in range(3)]
print('HEADER:', header.strip())
for r in rows:
    print('ROW:', r[:400].strip())
