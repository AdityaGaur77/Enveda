"""End-to-end cell check: run pl_run() on a synthetic submission whose 'SMILES' are already InChIKey14
(we inject an identity keyer). Verifies the real fire path, the audit, the multiset guard and the
byte-identical no-op path on a list that must not fire."""
import importlib.util, os, sys, tempfile, csv, json
CELL = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r14_plant_cell.py'
WORK = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'

spec = importlib.util.spec_from_file_location('cell2', CELL)
cell = importlib.util.module_from_spec(spec); sys.modules['cell2'] = cell; spec.loader.exec_module(cell)
cell.ex_keyer = lambda: (lambda s: s)          # 'SMILES' are already keys

rows = [
    # must fire: weak non-plant leader, plant NP at rank 2
    ('M1', ['PWXAIDADKSQDLI', 'ACNHBCIZLNNLRS', 'ZZZZZZZZZZZZZ1', 'ZZZZZZZZZZZZZ2']),
    # must fire: plant at rank 4
    ('M2', ['HFSXHZZDNDGLQN', 'ZZZZZZZZZZZZZ3', 'ZZZZZZZZZZZZZ4', 'JYGXADMDTFJGBT', 'ZZZZZZZZZZZZZ5']),
    # must not fire: plant leader already
    ('M3', ['ACNHBCIZLNNLRS', 'PWXAIDADKSQDLI', 'ZZZZZZZZZZZZZ6']),
    # must not fire: no plant in top-5
    ('M4', ['PWXAIDADKSQDLI', 'ZZZZZZZZZZZZZ7', 'ZZZZZZZZZZZZZ8']),
    # must not fire: leader not in the table
    ('M5', ['QQQQQQQQQQQQQ9', 'ACNHBCIZLNNLRS', 'ZZZZZZZZZZZZZ9']),
]
d = tempfile.mkdtemp()
p = os.path.join(d, 'submission.csv')
with open(p, 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['molecule_id', 'smiles'])
    for mid, ks in rows:
        w.writerow([mid, ';'.join(ks)])
before = open(p, 'rb').read()

audit = cell.pl_run(d, WORK, True, enabled=True)
print(json.dumps(audit, indent=1))
after = open(p, 'rb').read()
print('bytes changed:', before != after, '| pre-image saved:',
      os.path.exists(os.path.join(d, 'submission_pre_r14plant.csv')))

got = {r[0]: r[1].split(';') for r in csv.reader(open(p, newline=''))}
got.pop('molecule_id', None)
for mid, ks in rows:
    ok = sorted(got[mid]) == sorted(ks)
    print(f'  {mid}: {got[mid]}  multiset_ok={ok}  top1_changed={got[mid][0] != ks[0]}')
assert got['M1'][0] == 'ACNHBCIZLNNLRS' and got['M1'][1] == 'PWXAIDADKSQDLI'
assert got['M2'][0] == 'JYGXADMDTFJGBT' and got['M2'][3] == 'HFSXHZZDNDGLQN'
assert got['M2'][1] == 'ZZZZZZZZZZZZZ3' and got['M2'][2] == 'ZZZZZZZZZZZZZ4'
assert got['M3'] == rows[2][1] and got['M4'] == rows[3][1] and got['M5'] == rows[4][1]
assert sorted(got['M1']) == sorted(rows[0][1])
print('\nend-to-end cell check PASSED')

# no-op path: nothing should fire -> bytes untouched, no pre-image written
d2 = tempfile.mkdtemp(); p2 = os.path.join(d2, 'submission.csv')
with open(p2, 'w', newline='') as f:
    f.write('molecule_id,smiles\nM9,ZZZZZZZZZZZZZ1;ZZZZZZZZZZZZZ2\n')
b2 = open(p2, 'rb').read()
a2 = cell.pl_run(d2, WORK, True, enabled=True)
print('no-fire run:', a2['status'], '| fires', a2['fires'], '| bytes kept', open(p2, 'rb').read() == b2,
      '| pre-image', os.path.exists(os.path.join(d2, 'submission_pre_r14plant.csv')))
assert a2['status'] == 'applied' and a2['fires'] == 0 and open(p2, 'rb').read() == b2
print('no-op path PASSED')

# disabled path
a3 = cell.pl_run(d2, WORK, True, enabled=False)
print('disabled run:', a3['status'])
assert a3['status'] == 'disabled'
print('disabled path PASSED')
