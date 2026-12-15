import json, re
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.load(open(p, encoding='utf-8'))
pat = re.compile(r'neural_scores|score_final_lists|PUB_BUNDLE|OURS_BUNDLE|SpectrumCandidateModel|max_peaks|fp_score_weight|temperature')
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    hits = [m.start() for m in pat.finditer(src)]
    if hits:
        print('cell', i, c['cell_type'], 'len', len(src), 'hits', len(hits))
        for m in pat.finditer(src):
            ln = src[:m.start()].count('\n')
            line = src.splitlines()[ln]
            print('   ', ln, line[:160])
