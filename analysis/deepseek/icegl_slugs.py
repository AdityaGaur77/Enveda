import glob, json, os, re

dirs = sorted(glob.glob('kaggle/*'))
rows = []
for d in dirs:
    meta = os.path.join(d, 'kernel-metadata.json')
    if not os.path.exists(meta):
        continue
    try:
        m = json.load(open(meta, encoding='utf-8'))
    except Exception as e:
        rows.append(f'{d}: META ERROR {e!r}')
        continue
    src = m.get('dataset_sources') or []
    hits = [s for s in src if re.search(r'(v4g|iceberg|glacier)', s, re.I)]
    rows.append(f'{d}\t{m.get("id","?")}\t{hits}')

out = ['# dataset_sources mentioning v4g / iceberg / glacier, per kernel', '']
out += rows
open('analysis/deepseek/work/icegl_slugs.txt', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print(len(rows), 'kernels with metadata')
