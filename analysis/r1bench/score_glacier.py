"""Score the rank-1 bench with STOCK GLACIER (CPU; ft2 trained on 14,283 holdout structures, so never ft2 here).
Same scoring as analysis/isobench/glacier_bench2.py --mode each (stock, [M+H]+, merged CE).

work/fiora_venv/Scripts/python.exe analysis/r1bench/score_glacier.py [--bench bench_mix] [--ckpt X.pt --instr Unknown --tag T]
   -> work/r1bench/scores_glacier_<tag>_<bench>.json   {mid: {smiles: score}}
"""
import argparse
import importlib.util
import json

ROOT = r'C:/Users/adity/Downloads/Enveda'
spec = importlib.util.spec_from_file_location('glacier_bench2', f'{ROOT}/analysis/isobench/glacier_bench2.py')
G2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(G2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='bench_mix')
    ap.add_argument('--threads', type=int, default=7)
    ap.add_argument('--ckpt', default='', help='fine-tuned GLACIER .pt (holdout-free only); default = stock')
    ap.add_argument('--instr', default='Unknown', help='instrument slot for --ckpt')
    ap.add_argument('--tag', default='stock')
    a = ap.parse_args()
    G2.torch.set_num_threads(a.threads)
    bench = json.load(open(f'{ROOT}/work/r1bench/{a.bench}.json'))
    ck, instr = (a.ckpt, a.instr) if a.ckpt else G2.PG.CKPTS['stock']
    out = G2.score(G2.PG.load(ck), instr, bench, G2.plan_each)
    G2.PG.log(f'{a.tag} molecules scored', sum(bool(v) for v in out.values()))
    json.dump(out, open(f'{ROOT}/work/r1bench/scores_glacier_{a.tag}_{a.bench}.json', 'w'))


if __name__ == '__main__':
    main()
