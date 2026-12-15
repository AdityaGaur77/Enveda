import json, glob, os
for p in sorted(glob.glob(r'C:\Users\adity\Downloads\Enveda\work\runlogs\p531*\*h1n1_audit.json')):
    d = json.load(open(p, encoding='utf8'))
    print(os.path.basename(os.path.dirname(p)), '| left', d.get('session_left_s'), '| elapsed', d.get('elapsed_s'),
          '| n_neg', d.get('n_neg_fused'), '| n_total', d.get('n_total'), '| ice', d.get('n_ice_scored'), '| gl', d.get('n_gl_scored'))
