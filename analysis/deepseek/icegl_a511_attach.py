import glob, json, os

rows = []
for p in sorted(glob.glob('kaggle/a511-nist*/kernel-metadata.json')):
    try:
        m = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        rows.append(f'ERR {p}: {e}')
        continue
    src = m.get('dataset_sources', [])
    v4g = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets' in src
    ice = [s for s in src if 'casmi26-iceberg' in s or 'casmi26-glacier' in s]
    rows.append(f'{"V4G" if v4g else "---"}  {m.get("id","?"):40s} n={len(src):2d} ice/gl={ice}  {os.path.dirname(p)}')

print('\n'.join(rows))
open('analysis/deepseek/work/icegl_a511_attach.txt', 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
