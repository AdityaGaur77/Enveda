import re
for f, names in [
    (r'ext\jnliang__casmi26-scorer-v10-fwdfrag\v10_fwdfrag_kit.py', ['build_frag_tensors_v10']),
    (r'ext\jnliang__casmi26-scorer-v9-fwdfrag\v9_fwdfrag_kit.py', ['build_frag_tensors_from_finfo']),
    (r'ext\jnliang__casmi26-scorer-v11-isomercross\v11_isomer_crossphys_kit.py', ['build_v11_frag_arrays']),
    (r'ext\jnliang__casmi26-scorer-v10-fwdfrag\magma_v2_kit.py', ['enumerate_cleavage_v2', 'score_spectrum_magma_v2', 'build_peak_atom_cleavage_features']),
]:
    src = open(f, encoding='utf-8').read()
    print('=====', f)
    for nm in names:
        m = re.search(r'def ' + nm + r'\(.*?(?=\ndef |\nclass |\Z)', src, re.S)
        if m:
            body = m.group(0)
            print(nm, '| None-guards:', [l.strip()[:90] for l in body.splitlines() if 'None' in l][:6])
        else:
            print(nm, 'NOT FOUND')
