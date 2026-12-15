import glob, os, re
for f in sorted(glob.glob('analysis/deepseek/*.md')):
    try:
        lines = open(f, encoding='utf-8', errors='replace').read().splitlines()
    except Exception as e:
        print('###', os.path.basename(f), 'ERR', e); continue
    hits = []
    for i, l in enumerate(lines):
        s = l.strip()
        if re.match(r'^## (Verdict|Bottom line|TL;DR|Result)', s, re.I):
            # grab first non-empty following lines up to 3
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            blk = ' '.join(x.strip() for x in lines[j:j+3] if x.strip())
            hits.append(blk[:400])
    print('###', os.path.basename(f))
    for h in hits[:2]:
        print('   ', h)
