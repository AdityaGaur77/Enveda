"""Score FRIGID generations with the competition key. fiora_venv python -I -X utf8 analysis/frigid/evaluate.py gen1.jsonl [...]
Out: work/frigid/eval_<name>.json (+ printed table)."""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/work/frigid'
sys.path.insert(0, f'{ROOT}/analysis/extlib')
from keys import _key  # noqa: E402

M = pd.read_parquet(f'{W}/mols_all.parquet').drop_duplicates('mid').set_index('mid')
graft = pd.read_parquet(f'{ROOT}/work/graft/panel_products_union.parquet', columns=['mid', 'is_truth'])
graft_hit = set('p:' + graft[graft.is_truth].mid)


def hb_bin(h):
    return '<=20' if h <= 20 else '21-30' if h <= 30 else '31-40' if h <= 40 else '>40'


def summarize(D):
    n = len(D)
    if n == 0:
        return dict(n=0)
    r = D['rank']
    out = dict(n=n, top1=round(float((r == 1).mean()), 3), top3=round(float((r <= 3).mean()), 3),
               top10=round(float((r <= 10).mean()), 3), top25=round(float((r <= 25).mean()), 3),
               mrr25=round(float(np.where(r <= 25, 1 / r, 0).mean()), 3))
    g = D[D.gate]
    out.update(gate_fire=int(len(g)), gate_rate=round(len(g) / n, 3), gate_right=int((g['rank'] == 1).sum()),
               gate_prec=round(float((g['rank'] == 1).mean()), 3) if len(g) else None)
    return out


def main():
    for path in sys.argv[1:]:
        rows = []
        for l in open(path, encoding='utf8'):
            d = json.loads(l)
            m = M.loc[d['mid']]
            keys = [_key(p[0]) for p in d.get('preds', [])]
            rank = keys.index(m.key) + 1 if m.key in keys else 99
            s1 = float(d['preds'][0][1]) if d.get('preds') else 0.0
            rows.append(dict(mid=d['mid'], set=m.set, heavy=m.heavy, hbin=hb_bin(m.heavy), msg_train='train' in m.msg_folds,
                             dlm_excl=bool(m.dlm_excluded), rank=rank, n_uniq=len(keys), sim1=s1,
                             gate=bool(d.get('preds')) and s1 >= 0.7 and m.heavy <= 30, sec=d.get('sec', np.nan),
                             fp_vs_truth=d.get('fp_vs_truth', np.nan), graft=d['mid'] in graft_hit))
        D = pd.DataFrame(rows)
        rep = {'all': summarize(D), 'sec_per_mol_median': float(D.sec.median()), 'fp_vs_truth_mean': float(D.fp_vs_truth.mean())}
        for s, g in D.groupby('set'):
            rep[s] = summarize(g)
            rep[s + '_by_heavy'] = {b: summarize(gg) for b, gg in g.groupby('hbin')}
            rep[s + '_by_msgtrain'] = {str(b): summarize(gg) for b, gg in g.groupby('msg_train')}
            rep[s + '_by_dlm_excluded'] = {str(b): summarize(gg) for b, gg in g.groupby('dlm_excl')}
        P = D[D.set == 'panel']
        if len(P):
            fr = P['rank'] <= 25
            rep['panel_vs_graft'] = dict(n=len(P), frigid_top25=int(fr.sum()), graft_reach=int(P.graft.sum()),
                                         both=int((fr & P.graft).sum()), frigid_only=int((fr & ~P.graft).sum()),
                                         frigid1_only=int(((P['rank'] == 1) & ~P.graft).sum()))
        name = os.path.splitext(os.path.basename(path))[0]
        D.to_parquet(f'{W}/eval_{name}.parquet', index=False)
        json.dump(rep, open(f'{W}/eval_{name}.json', 'w'), indent=1)
        keep = ['n', 'top1', 'top3', 'top10', 'top25', 'gate_fire', 'gate_right', 'gate_prec']
        f = lambda d: {k: d.get(k) for k in keep}  # noqa: E731
        print(name, 'all', f(rep['all']), 'sec_median', rep['sec_per_mol_median'], 'fp~truth', round(rep['fp_vs_truth_mean'], 2))
        for s in D.set.unique():
            print(' ', s, f(rep[s]))
            for k in ('_by_heavy', '_by_msgtrain', '_by_dlm_excluded'):
                for b, d in rep[s + k].items():
                    print('    ', k, b, f(d))
        print(' ', rep.get('panel_vs_graft'))


if __name__ == '__main__':
    main()
