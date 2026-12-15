# v62 SIM: score the final submission against the hidden truths (MRR@25 on the tautomer key, like the metric) and
# label the DUMP_ROWS file: is_truth, src, cls1, sub_rank (position in the final submission.csv, 99 = not in it).
if CFG['SIM'] and SIM_TRUTH and os.path.exists('/kaggle/working/eng1_rows.parquet'):
    # v65: label the engine-1 dump (is_truth via the tautomer key) and attach the GLACIER scores of each candidate
    _e1 = pd.read_parquet('/kaggle/working/eng1_rows.parquet')
    _tk = {m_: v_['key'] for m_, v_ in SIM_TRUTH.items()}
    _e1['is_truth'] = [int(k_ == _tk.get(m_) or (chem.score_key(s_) == _tk.get(m_))) for m_, k_, s_ in zip(_e1.mid, _e1.key, _e1.smiles)]
    _e1['src'] = _e1.mid.map(lambda m_: SIM_TRUTH.get(m_, {}).get('src'))
    _e1['cls1'] = _e1.mid.map(lambda m_: SIM_TRUTH.get(m_, {}).get('cls1'))
    _e1['gl'] = [(gl_of(m_) or {}).get(s_) for m_, s_ in zip(_e1.mid, _e1.smiles)]
    for _n, _d in (GL_PARTS.items() if isinstance(GL_PARTS, dict) else []):
        _e1[f'gl_{_n}'] = [(_d.get(str(m_)) or {}).get(s_) for m_, s_ in zip(_e1.mid, _e1.smiles)]
    _e1['shard'] = CFG['SIM_SHARD']
    _e1.to_parquet('/kaggle/working/eng1_rows.parquet', index=False)
    _g1 = _e1.groupby('mid').is_truth.max()
    print('v65 ENG1_DUMP labelled', len(_e1), '| molecules', len(_g1), '| truth among dumped candidates', round(float(_g1.mean()), 3),
          '| with a GLACIER score', int(_e1.gl.notna().sum()))
if CFG['SIM'] and SIM_TRUTH:
    _kc = {}
    def _key(s_):
        if s_ not in _kc:
            _kc[s_] = chem.score_key(s_)
        return _kc[s_]
    _fsub = pd.read_csv('submission.csv'); _rr = []; _subrank = {}
    for _mid, _sm in zip(_fsub.molecule_id, _fsub.smiles):
        _t = SIM_TRUTH.get(_mid)
        if _t is None:
            continue
        _r = 0
        for _i, _x in enumerate(str(_sm).split(';')[:25]):
            _subrank.setdefault((_mid, _x), _i + 1)
            if not _r and _key(_x) == _t['key']:
                _r = _i + 1
        _rr.append(dict(mid=_mid, src=_t['src'], cls1=_t['cls1'], rank=_r, rr=1.0 / _r if _r else 0.0))
    _rr = pd.DataFrame(_rr); _rr.to_csv('/kaggle/working/sim_ranks.csv', index=False)
    _by = {f'{s_}/{"c1" if c_ else "c2"}': (len(g_), round(float(g_.rr.mean()), 4)) for (s_, c_), g_ in _rr.groupby(['src', 'cls1'])}
    print('v62 SIM MRR@25', round(_rr.rr.mean(), 4), '| n', len(_rr), '| top1', round((_rr['rank'] == 1).mean(), 3),
          '| in list', round((_rr['rank'] > 0).mean(), 3), '| by src/class', _by)
    if os.path.exists('/kaggle/working/rank_rows.parquet'):
        _d = pd.read_parquet('/kaggle/working/rank_rows.parquet')
        _d['is_truth'] = [int(_key(s_) == SIM_TRUTH.get(m_, {}).get('key')) for m_, s_ in zip(_d.mid, _d.smiles)]
        _d['src'] = _d.mid.map(lambda m_: SIM_TRUTH.get(m_, {}).get('src'))
        _d['cls1'] = _d.mid.map(lambda m_: SIM_TRUTH.get(m_, {}).get('cls1'))
        _d['sub_rank'] = [_subrank.get((m_, s_), 99) for m_, s_ in zip(_d.mid, _d.smiles)]
        _d['shard'] = CFG['SIM_SHARD']
        _d.to_parquet('/kaggle/working/rank_rows.parquet', index=False)
        _g = _d.groupby('mid').is_truth.max()
        print('v62 SIM rank_rows', len(_d), '| molecules', len(_g), '| truth in fused list', round(_g.mean(), 3))
# v30: keep the notebook output small (the output listing API is rate limited); keep submission.csv + run_manifest.json
import shutil
for _d in ['ice_site', 'ice_work', 'gl_work', 'eng', 'work', 'smoke_comp', 'sim_comp', 'numba_cache', '__pycache__']:
    shutil.rmtree(os.path.join('/kaggle/working', _d), ignore_errors=True)
for _f in ['probe_core2.py', 'pc_runner.py', 'pc_lists.json', 'eng_lists.json', 'pool_runner.py', 'pool_lists.json']:
    try:
        os.remove(os.path.join('/kaggle/working', _f))
    except OSError:
        pass
print('working dir after cleanup:', sorted(os.listdir('/kaggle/working')))
