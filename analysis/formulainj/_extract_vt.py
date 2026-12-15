import base64, json, os, re, sys
p = 'analysis/formulainj/_cells/c49.py'
s = open(p, encoding='utf8').read()
m = re.search(r"_VT_FILES = \{(.*?)\}\n", s, re.S)
blob = m.group(1)
for name, b in re.findall(r"'([^']+)': '([A-Za-z0-9+/=]+)'", blob):
    txt = base64.b64decode(b).decode('utf-8')
    out = os.path.join('analysis/formulainj/_frozen', name)
    open(out, 'w', encoding='utf8').write(txt)
    print(name, len(txt), '->', out)
