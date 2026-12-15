"""End-to-end test of shuffle_cell.sf_run on a real 400x25 submission file."""
import shutil, sys, os, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shuffle_cell as S

work = os.path.join(os.environ.get('TEMP', '.'), 'shuftest')
os.makedirs(work, exist_ok=True)
src = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_cpu_out\vcat\submission_pre_vcat.csv'
shutil.copyfile(src, os.path.join(work, 'submission.csv'))

a = S.sf_run(work=work, enabled=True, dedupe=True)
print(json.dumps(a, indent=1, default=str))
print('audit file exists', os.path.exists(os.path.join(work, 'shuffle_audit.json')))

# verify the result is a valid submission and a permutation of a deduped input
import csv
pre = list(csv.reader(open(os.path.join(work, 'submission_pre_shuffle.csv'), encoding='utf8')))
post = list(csv.reader(open(os.path.join(work, 'submission.csv'), encoding='utf8')))
print('rows', len(pre) - 1, '->', len(post) - 1, '| header', post[0])
print('lens pre', sorted({len(r[1].split(';')) for r in pre[1:]}), '-> post', sorted({len(r[1].split(';')) for r in post[1:]}))
same_mols = [r[0] for r in pre[1:]] == [r[0] for r in post[1:]]
print('molecule order preserved', same_mols)
print('rank1 changed in', sum(1 for a_, b_ in zip(pre[1:], post[1:]) if a_[1].split(';')[0] != b_[1].split(';')[0]), 'of', len(pre) - 1)
print('row1 pre ', pre[1][1][:90])
print('row1 post', post[1][1][:90])
