# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE (recording hooks + families)
import numpy as np, pandas as pd, torch, lightgbm as lgb
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi import fpnet, chem
import v1engine
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = Library('work'); P = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m
_BANK = [_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')]
if CFG['ENG1_BANK'] == 'full1np':                        # v45: NP fine-tuned full1 (kernel output casmi26-ft-full1np)
    _BANK = [find('fpnet_full1np.pt')]
elif CFG['ENG1_BANK'] == 'full1np+full1':
    _BANK = [find('fpnet_full1np.pt'), _FULL[0]]
if CFG['ENG1_BANK'] in ('full1+A', 'full1+A+B'):        # v45: average more FPNet checkpoints in the engine bank
    _BANK.append(os.path.join(V4MOD, 'fpnet_0.pt'))
if CFG['ENG1_BANK'] == 'full1+A+B':
    _BANK.append(os.path.join(V3MOD, 'fpnet_1.pt'))
bank = fpnet.ModelBank(_BANK, device=dev)
print('engine FP bank:', _BANK if _FULL else 'fpnet_0 (A) FALLBACK', flush=True)
E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
if CFG['GEN_N_ANALOG']:                 # v73: Kino Lutor (discussion 750241): more analog parents for the generator
    E.cfg.gen_n_analog = int(CFG['GEN_N_ANALOG'])
    print('v73 GEN_N_ANALOG', E.cfg.gen_n_analog, '| max_total', E.cfg.gen_max_total, flush=True)
V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)
if 'derivation' in MAN['families']:
    n_bad = V.mods['derivation'].self_test()
    print('derivation prior self-test mismatches:', n_bad)
    assert n_bad == 0, 'RDKit build differs from the one the derivation priors were built with'
RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))
RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
def rank_score(X, names):
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in RK_FEATS if f not in pos]
    assert not miss, f'ranker features not produced (would be zero-filled): {miss}'
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)
print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')