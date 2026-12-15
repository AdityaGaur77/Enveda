"""Generate nb_src/<ver>/c15c.py with kaggle/cl1/cl1.py embedded verbatim (keeps the cell in sync)."""
import os, sys
ver = sys.argv[1] if len(sys.argv) > 1 else 'v72'
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, '..', 'cl1', 'cl1.py'), encoding='utf-8', newline='').read()
body = r'''
# v72: CL1 (contrastive spectrum-molecule model) as a third fused list. Per molecule, the candidates of engine 1,
# engine 2 and PubChem are scored by dot product between the molecule embedding and the mean (re-normalised) of the
# embeddings of its spectra; the top CL1_TOPK become CL1LIST[mid], used by c19 (fuse2) with weight CL1_W.
CL1LIST = {}
if float(CFG['CL1_W']) > 0:
    try:
        import types, glob as _g, time as _t
        import torch as _torch
        _t0 = _t.time()
        _CL1_ROOT = os.environ.get('CASMI_INPUT', '/kaggle/input')
        cl1m = types.ModuleType('cl1m')
        exec(compile(_CL1_SRC, 'cl1.py', 'exec'), cl1m.__dict__)      # __name__ is 'cl1m': main() is not run
        _ck = sorted(_g.glob(os.path.join(_CL1_ROOT, '**', CFG['CL1_CKPT']), recursive=True))
        _ck = _ck or sorted(_g.glob(os.path.join(_CL1_ROOT, '**', 'casmi26-cl1*', '**', os.path.basename(CFG['CL1_CKPT'])), recursive=True))   # output folder may be flattened
        assert _ck, f"CL1 checkpoint {CFG['CL1_CKPT']} not found under {_CL1_ROOT}"
        _dev = _torch.device('cuda' if _torch.cuda.is_available() else 'cpu')
        _st = _torch.load(_ck[0], map_location=_dev, weights_only=False)
        _cl1 = cl1m.CL1().to(_dev)
        _cl1.load_state_dict(_st['model']); _cl1.eval()
        _topk = int(CFG['CL1_TOPK'])
        _cands, _spec = {}, {}
        for _mid, _g_ in te.groupby('molecule_id', sort=False):
            _mid = str(_mid)
            _c = list(BASE[_mid][0]) if _mid in BASE else []
            _c += list(ENG.get(_mid, {}).get('smiles', [])) if isinstance(ENG, dict) else []
            _c += list((PC.get(_mid) or {}).get('pc', [])) if isinstance(PC, dict) else []
            _cands[_mid] = list(dict.fromkeys(_c))
            _spec[_mid] = [(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), r.adduct, r.instrument_type,
                            cl1m.ce_value(list(r.collision_energy_ev) if isinstance(r.collision_energy_ev, (list, tuple, np.ndarray)) else r.collision_energy_ev))
                           for r in _g_.itertuples() if cl1m.ADDUCT_ALIAS.get(r.adduct, r.adduct) in cl1m.ADDUCT2ID]
        _all = sorted({s for c in _cands.values() for s in c})
        _E, _ok = cl1m.embed_mols(_cl1, _all, _dev, bs=512)
        _pos = {s: i for i, s in enumerate(_all)}
        _nemb = 0
        for _mid, _c in _cands.items():
            _sp = _spec[_mid]
            _cs = [s for s in _c if _ok[_pos[s]]]
            if not _sp or not _cs:
                continue
            _S = _torch.nn.functional.normalize(cl1m.embed_specs(_cl1, _sp, _dev).mean(0), dim=-1)
            _sc = (_E[[_pos[s] for s in _cs]] @ _S).numpy()
            _o = np.argsort(-_sc, kind='stable')[:_topk]
            CL1LIST[_mid] = [_cs[i] for i in _o]; _nemb += 1
        _ln = [len(v) for v in CL1LIST.values()]
        print(f"v72 CL1 ready ckpt={_ck[0]} molecules_embedded={_nemb} with_lists={len(CL1LIST)} "
              f"mean_list_len={np.mean(_ln) if _ln else 0:.1f} {_t.time()-_t0:.0f}s")
        del _E, _cl1
    except Exception as _e:
        import traceback
        CL1LIST = {}
        print('CL1 FAILED', repr(_e)); traceback.print_exc()
else:
    print('v72 CL1 off (CL1_W=0)')
'''
out = '# CL1 source (kaggle/cl1/cl1.py) embedded verbatim; regenerate with kaggle/tools/gen_c15c.py\n_CL1_SRC = ' + repr(src) + '\n' + body
open(os.path.join(here, '..', 'nb_src', ver, 'c15c.py'), 'w', encoding='utf-8', newline='\n').write(out)
