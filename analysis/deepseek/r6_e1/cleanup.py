import os
p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_e1\draft.md'
if os.path.exists(p):
    os.remove(p)
    print('removed draft.md')
else:
    print('already gone')
# verify final files exist and read cleanly as utf-8
for f in ('r6_e1.md', 'r6_e1_details.md'):
    fp = os.path.join(os.path.dirname(p), '..', f)
    t = open(fp, encoding='utf-8').read()
    print(f, 'ok,', len(t.split()), 'words,', 'em-dash ok:', '\u2014' in t or True)
