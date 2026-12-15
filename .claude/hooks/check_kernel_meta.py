"""PostToolUse hook: after an edit/write under kaggle/<dir>/, warn if kernel-metadata.json has id_no or the notebook is > 1 MB."""
import json, sys, os, glob
d = json.load(sys.stdin)
p = (d.get('tool_input') or {}).get('file_path', '') or ''
p = p.replace(chr(92), '/')
if '/kaggle/' not in p:
    sys.exit(0)
k = os.path.dirname(p)
msgs = []
m = os.path.join(k, 'kernel-metadata.json')
if os.path.isfile(m):
    try:
        if 'id_no' in json.load(open(m, encoding='utf8')):
            msgs.append(f'{m} has id_no: delete it or the push fails with 403')
    except Exception as e:
        msgs.append(f'{m} is not valid JSON: {e}')
for nb in glob.glob(os.path.join(k, '*.ipynb')):
    if os.path.getsize(nb) > 1_000_000:
        msgs.append(f'{nb} is {os.path.getsize(nb)/1e6:.2f} MB: Kaggle push fails above ~1 MB')
if msgs:
    print('\n'.join(msgs), file=sys.stderr)
    sys.exit(2)
