"""FRIGID-base de novo generation for the offline test (true formula given = upper bound on formula).
Runs with the isolated venv; FRIGID source is imported from work/frigid/dl/FRIGID/src (read before use).
Weights: DLM.ckpt and MIST ckpts are loaded through safe_load() below (torch weights_only unpickler; non-tensor
objects in the pickle are replaced by inert stubs, never imported).

work/frigid/venv/Scripts/python.exe -I -X utf8 analysis/frigid/run_frigid.py --fp mist --out work/frigid/gen_mist.jsonl
fp modes: mist (MIST msg_aug on our spectra, mean over positive spectra, like heliosli's E1 mean) | oracle (true Morgan)
"""
import argparse, itertools, json, os, re, sys, time, random
import numpy as np
import pandas as pd
import torch

ROOT = 'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/work/frigid'
DL = f'{W}/dl'
os.environ.setdefault('HF_HUB_CACHE', f'{DL}/hf')
sys.path.insert(0, f'{DL}/FRIGID/src')

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, rdMolDescriptors  # noqa: E402
RDLogger.DisableLog('rdApp.*')

ADDUCT = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+', '[M+NH4]+': '[M+H3N+H]+',
          '[M-H2O+H]+': '[M-H2O+H]+', '[M]+': '[M]+'}


# ---------------------------------------------------------------- safe checkpoint loading
class _Stub:
    """Inert stand-in for any non-torch global in a checkpoint pickle (e.g. omegaconf DictConfig)."""
    def __init__(self, *a, **k): self.args, self.state = a, None
    def __setstate__(self, s): self.state = s
    def __call__(self, *a, **k): return _Stub(*a)


def safe_load(path):
    import pickle, zipfile
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception as e:
        print('[safe_load] weights_only refused:', str(e).splitlines()[0][:200], '-> stubbing non-torch globals', flush=True)
    # weights_only unpickler rejects unknown GLOBALs; register each one as an inert stub class
    import pickletools
    with zipfile.ZipFile(path) as z:
        pk = next(n for n in z.namelist() if n.endswith('data.pkl'))
        data = z.read(pk)
    strs, names = [], set()
    for op, arg, _ in pickletools.genops(data):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
            strs.append(arg)
        elif op.name == 'STACK_GLOBAL':
            names.add((strs[-2], strs[-1]))
        elif op.name == 'GLOBAL':
            names.add(tuple(arg.split(' ', 1)))
    stubs = []
    for mod, name in names:
        if mod.startswith('torch') or (mod, name) in (('collections', 'OrderedDict'), ('__builtin__', 'dict'), ('builtins', 'dict'), ('collections', 'defaultdict')):
            continue
        if mod not in ('omegaconf.dictconfig', 'omegaconf.base', 'omegaconf.nodes', 'omegaconf.listconfig', 'typing', 'collections'):
            raise RuntimeError(f'unexpected global {mod}.{name} in {path}: STOP')
        stubs.append((type(name, (_Stub,), {'__module__': mod}), f'{mod}.{name}'))
    with torch.serialization.safe_globals(stubs + [dict, __import__('collections').defaultdict]):
        return torch.load(path, map_location='cpu', weights_only=True)


def unstub(o):
    """Turn stubbed omegaconf containers back into plain dict/list."""
    if isinstance(o, _Stub):
        st = o.state
        if isinstance(st, dict) and '_content' in st:
            return unstub(st['_content'])
        if isinstance(st, dict) and '_val' in st:
            return unstub(st['_val'])
        if o.args:
            return unstub(o.args[0]) if len(o.args) == 1 else [unstub(a) for a in o.args]
        return unstub(st)
    if isinstance(o, dict):
        return {unstub(k): unstub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [unstub(v) for v in o]
    return o


# ---------------------------------------------------------------- models
def load_dlm(path):
    from omegaconf import OmegaConf
    from dlm.model import DLM
    ck = safe_load(path)
    hp = unstub(ck['hyper_parameters'])
    cfg = OmegaConf.create(hp['config'])
    model = DLM(cfg)
    missing, unexpected = model.load_state_dict(ck['state_dict'], strict=False)
    print('[dlm] missing', len(missing), missing[:5], 'unexpected', len(unexpected), unexpected[:5], flush=True)
    if 'ema' in ck and model.ema is not None:
        model.ema.load_state_dict(unstub(ck['ema']) if not isinstance(ck['ema'], dict) else ck['ema'])
        model.ema.copy_to(itertools.chain(model.backbone.parameters()))
        print('[dlm] EMA weights applied', flush=True)
    return model.eval()


def make_sampler(model):
    from dlm.sampler import Sampler, ROOT_DIR  # noqa: F401
    s = Sampler.__new__(Sampler)
    s.model = model
    from dlm.utils.utils_chem import Slicer
    s.slicer = Slicer()
    s.dot_index = model.tokenizer('.')['input_ids'][1]
    s.pad_index = model.tokenizer.pad_token_id
    s.mdlm = model.mdlm; s.mdlm.to_device(model.device)
    s.fingerprint_bits = model.config.model.get('fingerprint_bits', 4096)
    s.max_position_embeddings = model.config.model.get('max_position_embeddings', 256)
    s.seq_len_list = list(range(20, 100)); s.token_count_model = None; s.token_count_features = None
    return s


def load_mist(path):
    from mist.models.scaled import ScaledMIST
    ck = safe_load(path)
    cfg = unstub(ck['config'])
    model = ScaledMIST(**cfg['model'])
    model.load_state_dict(ck['ema_model'], strict=True)
    print('[mist] trained on', cfg.get('data', {}).get('dataset_name'), flush=True)
    return model.eval()


# ---------------------------------------------------------------- MIST featurization (own subformula assignment)
EL_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(f):
    d = {}
    for e, c in EL_RE.findall(f):
        d[e] = d.get(e, 0) + (int(c) if c else 1)
    return d


def assign_subformulae(formula, adduct, mz, it, ppm=20.0, topk=10):
    """Neutral sub-formula of the precursor for each peak (closest within ppm). Returns (forms, intens)."""
    from mist.utils import chem_utils as CU
    full = parse_formula(formula)
    els = [e for e in full if e != 'H']
    mono = {e: float(CU.ELEMENT_TO_MASS[e]) for e in full}
    shift = float(CU.ion_to_mass[ADDUCT[adduct]])
    grids = np.array(list(itertools.product(*[range(full[e] + 1) for e in els])), dtype=np.int32).reshape(-1, len(els))
    gmass = grids @ np.array([mono[e] for e in els]) if els else np.zeros(1)
    hmax, mh = full.get('H', 0), mono.get('H', 1.007825)
    out = []
    for m, w in zip(mz, it):
        target = m - shift
        h = np.rint((target - gmass) / mh)
        okh = (h >= 0) & (h <= hmax)
        err = np.abs(gmass + h * mh - target) / max(m, 1) * 1e6
        err[~okh] = np.inf
        j = int(np.argmin(err))
        if err[j] <= ppm:
            sub = dict(zip(els, grids[j].tolist())); sub['H'] = int(h[j])
            out.append((''.join(f'{e}{n}' for e, n in sub.items() if n > 0), float(w)))
    out.sort(key=lambda t: -t[1]); out = out[:topk]
    mx = max([w for _, w in out], default=1.0) or 1.0
    return [f for f, _ in out], [w / mx for _, w in out]


def mist_feature(formula, adduct, mz, it):
    from mist.utils import chem_utils as CU
    from mist.data.featurizers import PeakFormula
    frags, intens = assign_subformulae(formula, adduct, mz, it)
    ion = CU.get_ion_idx(ADDUCT[adduct])
    forms = [CU.formula_to_dense(f) for f in frags] + [CU.formula_to_dense(formula)]
    return dict(peak_type=np.array([0] * len(frags) + [PeakFormula.cat_types['cls']]),
                form_vec=np.array(forms), ion_vec=[ion] * (len(frags) + 1),
                frag_intens=np.array(intens + [1.0]), name='q', instrument=CU.get_instr_idx('Bruker Q-ToF (LCMS)')), len(frags)


@torch.no_grad()
def mist_fp(mist, formula, specs):
    from mist.data.featurizers import PeakFormula
    feats = []
    for s in specs:
        f, n = mist_feature(formula, s['adduct'], s['mz'], s['it'])
        if n >= 1:
            feats.append(f)
    if not feats:
        return None, 0
    probs = mist(PeakFormula.collate_fn(feats))[0].numpy()
    return probs.mean(0), len(feats)


def morgan(smi_or_mol, nb=4096):
    m = Chem.MolFromSmiles(smi_or_mol) if isinstance(smi_or_mol, str) else smi_or_mol
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=nb)


# ---------------------------------------------------------------- token length model (linear, fitted on MSG molecules)
def fit_length_model(tokenizer, exclude_ik14, n=4000):
    import safe as sf
    from sklearn.linear_model import LinearRegression
    msg = pd.read_csv(f'{ROOT}/ext/massspecgym/MassSpecGym.tsv', sep='\t', usecols=['inchikey', 'smiles'])
    msg = msg.drop_duplicates('inchikey'); msg = msg[~msg.inchikey.str[:14].isin(exclude_ik14)]
    msg = msg.sample(n=min(n, len(msg)), random_state=0)
    X, y, ELS = [], [], ['C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
    for smi in msg.smiles:
        try:
            s = sf.encode(Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False))
        except Exception:
            continue
        d = parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi)))
        X.append([d.get(e, 0) for e in ELS]); y.append(len(tokenizer(s)['input_ids']))
    lr = LinearRegression().fit(X, y)
    res = np.abs(lr.predict(X) - np.array(y))
    print(f'[len] fitted on {len(y)} MSG molecules, MAE {res.mean():.1f} tokens', flush=True)
    return lambda f: int(round(lr.predict([[parse_formula(f).get(e, 0) for e in ELS]])[0]))


# ---------------------------------------------------------------- generation
def generate(sampler, fp_bin, formula, plen, n_samples, batch, temp, rand):
    """Formula-filtered unique structures, ranked by Tanimoto to the conditioning fingerprint."""
    target = Chem.MolFromSmiles  # noqa
    from dlm.utils.benchmark_utils import normalize_formula
    nf = normalize_formula(formula)
    pv = DataStructs.ExplicitBitVect(len(fp_bin)); [pv.SetBit(int(i)) for i in np.where(fp_bin > 0.5)[0]]
    seen, gen, nvalid = {}, 0, 0
    while gen < n_samples:
        b = min(batch, n_samples - gen)
        lens = [max(4, plen + random.randint(-3, 3)) for _ in range(b)]
        smis = sampler.unified_conditioned_generation(formula=nf, fingerprint=fp_bin, num_samples=b, softmax_temp=temp,
                                                      randomness=rand, target_lengths=lens, min_add_len=2)
        gen += b
        for s in smis:
            m = Chem.MolFromSmiles(s) if s else None
            if m is None:
                continue
            nvalid += 1
            if normalize_formula(rdMolDescriptors.CalcMolFormula(m)) != nf:
                continue
            ik = Chem.MolToInchiKey(m)[:14]
            if ik in seen:
                seen[ik][2] += 1
            else:
                seen[ik] = [Chem.MolToSmiles(m), DataStructs.TanimotoSimilarity(pv, morgan(m)), 1]
    preds = sorted(seen.values(), key=lambda r: -r[1])
    return preds, gen, nvalid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fp', choices=['mist', 'oracle'], default='mist')
    ap.add_argument('--mist-ckpt', default=f'{DL}/mist_msg_aug.ckpt')
    ap.add_argument('--dlm-ckpt', default=f'{DL}/frigid_pretrained_checkpoints/DLM.ckpt')
    ap.add_argument('--mols', default=f'{W}/mols.parquet'); ap.add_argument('--spectra', default=f'{W}/spectra.parquet')
    ap.add_argument('--out', required=True); ap.add_argument('--order', default=None, help='comma list of mids to run first')
    ap.add_argument('--n-samples', type=int, default=64); ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--temp', type=float, default=1.0); ap.add_argument('--randomness', type=float, default=10.0)
    ap.add_argument('--threshold', type=float, default=0.187); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); random.seed(0); np.random.seed(0); torch.manual_seed(0)
    M = pd.read_parquet(a.mols); S = pd.read_parquet(a.spectra)
    if a.order:
        rank = {m: i for i, m in enumerate(open(a.order).read().split())}
        M = M.assign(_o=M.mid.map(rank).fillna(1e9)).sort_values('_o')
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['mid'] for l in open(a.out, encoding='utf8')}
    t0 = time.time()
    model = load_dlm(a.dlm_ckpt); sampler = make_sampler(model)
    print('[dlm] loaded in %.0fs; bracket_safe=%s' % (time.time() - t0, model.config.training.get('use_bracket_safe')), flush=True)
    mist = load_mist(a.mist_ckpt) if a.fp == 'mist' else None
    plen_of = fit_length_model(model.tokenizer, set(pd.read_parquet(f'{W}/mols_all.parquet').ik14))
    n = 0
    with open(a.out, 'a', encoding='utf8') as fo:
        for r in M.itertuples():
            if r.mid in done:
                continue
            if a.limit and n >= a.limit:
                break
            t1 = time.time()
            if a.fp == 'oracle':
                probs, nspec = np.array(list(morgan(r.smiles)), dtype=np.float32), 0
            else:
                specs = S[S.mid == r.mid].head(8).to_dict('records')
                probs, nspec = mist_fp(mist, r.formula, specs)
                if probs is None:
                    fo.write(json.dumps(dict(mid=r.mid, preds=[], err='no annotated peaks')) + '\n'); continue
            fp_bin = (probs >= (0.5 if a.fp == 'oracle' else a.threshold)).astype(np.float32)
            true_fp = morgan(r.smiles); pv = DataStructs.ExplicitBitVect(4096); [pv.SetBit(int(i)) for i in np.where(fp_bin > 0)[0]]
            plen = plen_of(r.formula)
            preds, gen, nvalid = generate(sampler, fp_bin, r.formula, plen, a.n_samples, a.batch, a.temp, a.randomness)
            rec = dict(mid=r.mid, set=r.set, formula=r.formula, n_spec=nspec, fp_bits=int(fp_bin.sum()),
                       fp_vs_truth=DataStructs.TanimotoSimilarity(pv, true_fp), plen=plen, gen=gen, valid=nvalid,
                       sec=round(time.time() - t1, 1), preds=preds[:50])
            fo.write(json.dumps(rec) + '\n'); fo.flush(); n += 1
            print(f'{n} {r.mid} ha={r.heavy} uniq={len(preds)} valid={nvalid}/{gen} fp~truth={rec["fp_vs_truth"]:.2f} {rec["sec"]}s', flush=True)


if __name__ == '__main__':
    main()
