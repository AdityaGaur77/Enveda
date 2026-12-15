"""AN_TC_SHIFT: same v69 lists, CV ckpts (unseen) vs deployed final ckpts (seen). Per scorer: top-1 of the truth among
same-formula list members; and the arm-a null margin (lists with leader right). Output work/an_tc_shift.json"""
import json, numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location('tc', 'analysis/deepseek/an_tc.py')
src = open('analysis/deepseek/an_tc.py', encoding='utf8').read().split('\nout = {}')[0]   # reuse loaders, skip the sim
g = {'__name__': 'tc'}; exec(src, g)
L, cv, fin, SC, form, z, swap_stat = g['L'], g['cv'], g['fin'], g['SC'], g['form'], g['z'], g['swap_stat']
out = {}
for name, S in (('cv_unseen', cv), ('final_seen', fin)):
    top = {s: [] for s in SC}; top['e160'] = []
    for q, d in L.items():
        t = d['truth']; sc = S.get(q)
        if t is None or sc is None: continue
        ft = form(d['smi'][t]); idx = [i for i in range(len(d['keys'])) if form(d['smi'][i]) == ft]
        if len(idx) < 2: continue
        Zm = {s: z([sc.get(d['keys'][i], {}).get(s, np.nan) for i in idx]) for s in SC}
        for s in SC: top[s].append(float(idx[int(np.argmax(Zm[s]))] == t))
        f = sum(g['LAMS'][s] * Zm[s] for s in SC); top['e160'].append(float(idx[int(np.argmax(f))] == t))
    right = [q for q in L if L[q]['truth'] == 0]
    null = [s[0] for s in (swap_stat(q, S) for q in right) if s is not None]
    out[name] = dict(n=len(top['v10']), top1={k: round(float(np.mean(v)), 3) for k, v in top.items()},
                     null_fires_on_right_leaders=f'{len(null)}/{len(right)}', null_margin_q=[round(float(x), 3) for x in np.quantile(null, [.5, .9, 1])] if null else None)
json.dump(out, open('analysis/deepseek/work/an_tc_shift.json', 'w'), indent=1); print(json.dumps(out, indent=1))
