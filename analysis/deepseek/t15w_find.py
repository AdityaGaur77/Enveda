import glob, json, os
for pat in ('**/ice_out.json.meta.json', '**/gl_out.json.meta.json', '**/ice_work/**', '**/gl_work/**'):
    hits = glob.glob(os.path.join('work', 'runlogs', pat), recursive=True)
    print(pat, len(hits))
    for h in hits[:40]:
        print('   ', h)
